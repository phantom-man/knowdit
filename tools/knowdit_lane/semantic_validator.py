"""Semantic quality validator v2 — grounded, blind, claim-decomposed, consensus-aggregated.

Layer A (deterministic): schema, verbatim anchor resolution (contract-scoped), corpus
denylist, dedup flags, D3-D4-D7-D8 dimension scores.
Hard gates: D1 (every material claim has a quote bound to that claim) and D2
(no quote-reverified contradiction).
Layer B (injected judge): claim decomposition + reference-free entailment, blind to emitter.
Layer C: cross-family vote, chance-corrected agreement, A/B+BA, temp-0 retest, rotation,
trap items, paraphrase rotation, and bias thresholds that GATE the verdict.

All tunables (model id, prompt id, effort, temperature, thresholds, weights, traps,
paraphrases) come from semantic_validator_config.json or an explicit config dict —
none are hardcoded here (G47/G48/G50). No network calls: judges are injected callables.
Hyperbolic radius / geodesic, H1, FGW and Matryoshka are deliberately NOT quality scores
here (design §1).
"""
import hashlib, json, os, re, sys
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().with_name("semantic_validator_config.json")
VERDICTS = ("VERIFIED", "QUESTIONABLE", "REJECTED", "ABSTAIN", "UNRELIABLE")
ARTIFACT_MARKERS = ("tool_call", "<|", "placeholder")  # ordinary words like "finalize" are not artifacts
# Deterministic token hygiene — NOT model logic (G50): stopwords are language, not seat.
STOPWORDS = frozenset(("the", "a", "an", "is", "are", "of", "to", "in", "on", "and", "or",
                       "before", "after", "any", "with", "by", "it", "its", "this", "that",
                       "be", "as", "at", "from", "for", "not", "no", "if", "then", "was"))

def load_config(path=None):
    """Resolve config: explicit path > env > shipped JSON. A bad file fails closed."""
    target = path or os.environ.get("KNOWDIT_VALIDATOR_CONFIG") or DEFAULT_CONFIG_PATH
    raw = json.loads(Path(target).read_text(encoding="utf-8"))
    required = ("judge", "consensus", "dedup", "calibration", "denylist",
                "required_fields", "categories", "dimensions", "traps")
    if not all(k in raw for k in required):
        raise ValueError("validator config missing required sections: %s" % (required,))
    return raw

def _sha(text):
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()

def _anchor_tuple(f):
    """(function, path[, contract]). The 3rd field is optional legacy-wise but,
    when present, is enforced by resolve_source (M1 contract-scope fix)."""
    if isinstance(f, (tuple, list)):
        name = str(f[0]).strip() if len(f) > 0 else ""
        path = str(f[1]).strip() if len(f) > 1 else ""
        contract = str(f[2]).strip() if len(f) > 2 else ""
        return name, path, contract
    if isinstance(f, dict):
        return str(f.get("name") or f.get("function_name") or "").strip(), \
               str(f.get("contract_path") or "").strip(), \
               str(f.get("contract") or f.get("contract_name") or "").strip()
    return str(f).strip(), "", ""

def _mask_solidity(text):
    """Replace comment and string-literal contents with spaces (same length).

    Brace counting and function-name matching run on the masked copy so a `}`
    or `function x(` inside a comment or string cannot fake structure.
    """
    if not text:
        return ""
    out = list(text)
    n = len(text)
    i = 0
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] not in "\r\n":
                out[i] = " "
                i += 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            out[i] = " "
            out[i + 1] = " "
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                if text[i] not in "\r\n":
                    out[i] = " "
                i += 1
            if i < n:
                out[i] = " "
                i += 1
                if i < n:
                    out[i] = " "
                    i += 1
            continue
        if c in ('"', "'"):
            quote = c
            i += 1
            while i < n:
                ch = text[i]
                if ch == "\\" and i + 1 < n:
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                    continue
                if ch == quote:
                    i += 1
                    break
                if ch not in "\r\n":
                    out[i] = " "
                i += 1
            continue
        i += 1
    return "".join(out)


def _contract_spans(text):
    """(start, end, name) of brace-balanced `contract NAME { ... }` / library bodies."""
    masked = _mask_solidity(text)
    spans = []
    for m in re.finditer(r"\b(?:contract|library)\s+([A-Za-z_]\w*)\s*(?:is[^{]*)?\{", masked):
        depth, i = 1, m.end()
        while i < len(masked) and depth:
            if masked[i] == "{":
                depth += 1
            elif masked[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            spans.append((m.start(), i, m.group(1)))
    return spans

def _function_re_matches(text, name):
    if not (name and text):
        return []
    masked = _mask_solidity(text)
    return list(re.finditer(r"\bfunction\s+" + re.escape(name) + r"\s*\(", masked))


def _find_function(text, name, contract=None):
    """Return (match, containing_contracts) for `name` in `text`.

    When `contract` is cited, prefer the match inside that contract's span: a
    file can hold two contracts with same-named functions, and the first one in
    the file is not necessarily the cited one.
    """
    spans = _contract_spans(text)
    matches = _function_re_matches(text, name)
    if not matches:
        return None, []
    chosen, chosen_containing = None, []
    for m in matches:
        containing = [n for a, b, n in spans if a <= m.start() < b]
        if chosen is None:
            chosen, chosen_containing = m, containing
        if contract and contract in containing:
            return m, containing
    return chosen, chosen_containing


def resolve_source(item, source, cfg=None):
    """Resolve each anchor as (name, contract path) against caller-provided source.

    M1 fix: the function must lie INSIDE a contract/library body in the cited file.
    A function floating at file scope, or only present in a different contract of
    the same file, is not a match when the cited contract does not contain it.
    Reachability of callees is NOT established here — disclosed in the calibration doc.
    """
    cfg = cfg or load_config()
    src_cfg = cfg.get("source", {})
    scope_required = bool(src_cfg.get("contract_scope_required", True))
    resolved, evidence = [], []
    src = source or {}
    for f in item.get("functions") or []:
        name, path, contract = _anchor_tuple(f)
        text = src.get(path) or ""
        m, containing = _find_function(text, name, contract)
        ok = bool(m)
        if ok and scope_required:
            ok = bool(containing) and (not contract or contract in containing)
        if not ok:
            evidence.append("function_outside_cited_contract" if scope_required else "unresolved_anchor")
        resolved.append({"function": name, "contract_path": path, "contract": contract,
                         "containing_contracts": containing, "ok": ok})
    return {"resolved": resolved, "evidence": evidence,
            "source_sha256": hashlib.sha256(json.dumps(src, sort_keys=True).encode("utf-8")).hexdigest()}

def _has_term(text, term):
    """Word-boundary match: 'misc' must not fire on 'miscalculated'."""
    return bool(re.search(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])", text))

def structural_checks(item, cfg=None):
    cfg = cfg or load_config()
    ev = []
    for key in cfg["required_fields"]:
        if not item.get(key):
            ev.append("missing_" + key)
    if item.get("category") and item["category"] not in cfg["categories"]:
        ev.append("unknown_category")
    if not item.get("functions"):
        ev.append("no_anchors")
    text = " ".join(str(item.get(k) or "") for k in ("name", "definition", "description"))
    if any(marker.lower() in text.lower() for marker in ARTIFACT_MARKERS):
        ev.append("artifact_marker")
    return ev

def denylist_checks(item, cfg=None):
    cfg = cfg or load_config()
    text = " ".join(str(item.get(k) or "") for k in ("name", "definition", "description")).lower()
    return sorted({"generic_term:" + term for term in cfg["denylist"] if _has_term(text, term)})

def _tokens(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text or "").lower())}

def distinctive_tokens(text):
    return {t for t in _tokens(text) if t not in STOPWORDS and len(t) > 2}

def dedup_flags(items, threshold=None, cfg=None):
    """Flag near-duplicates by Jaccard over name+definition; config-driven threshold."""
    cfg = cfg or load_config()
    threshold = cfg["dedup"]["threshold"] if threshold is None else threshold
    out = []
    for i, a in enumerate(items):
        ta = _tokens(str(a.get("name", "")) + " " + str(a.get("definition", "")))
        dup = False
        max_jac = 0.0
        for j, b in enumerate(items):
            if i == j:
                continue
            tb = _tokens(str(b.get("name", "")) + " " + str(b.get("definition", "")))
            jac = len(ta & tb) / len(ta | tb) if (ta | tb) else 0.0
            max_jac = max(max_jac, jac)
            if jac >= threshold:
                dup = True
        out.append({"index": i, "near_duplicate": dup, "max_jaccard": round(max_jac, 4)})
    return out

def decompose_claims(item):
    """Atomic claims; M3 fix: protect decimals, addresses and abbreviations."""
    text = str(item.get("description") or "")
    prot = {}
    def hide(m):
        key = "\u0001%d\u0002" % len(prot)
        prot[key] = m.group(0)
        return key
    text = re.sub(r"\b\d+\.\d+\b|\b0x[0-9a-fA-F.]+\b|\b(?:e\.g|i\.e)\.", hide, text)
    parts = [s.strip() for s in re.split(r"(?<=[.;])\s+|\n+", text) if s.strip()]
    claims = []
    for i, part in enumerate(parts):
        for key, orig in prot.items():
            part = part.replace(key, orig)
        claims.append({"claim_id": "C%d" % (i + 1), "text": part, "kind": _claim_kind(part)})
    return claims

def _claim_kind(part):
    p = part.lower()
    if any(w in p for w in ("revert", "require", "fail", "invalid")):
        return "failure_mode"
    if any(w in p for w in ("invariant", "never", "always", "cannot", "conserv")):
        return "invariant"
    if any(w in p for w in ("modifier", "only", "role", "admin", "gated", "caller")):
        return "access_control"
    if "call" in p or "transfer" in p or "emit" in p:
        return "external_call"
    return "state"

def _source_excerpts(item, source, cfg=None):
    """Verbatim excerpts of the CITED functions only, path-qualified.

    M1 disclosure: only the cited function body's leading window is excerpted (size
    config-driven); transitive callees are NOT traversed in the BUILD phase.
    """
    cfg = cfg or load_config()
    limit = int(cfg.get("judge", {}).get("excerpt_chars", 600))
    chunks = []
    for f in item.get("functions") or []:
        name, path, contract = _anchor_tuple(f)
        text = (source or {}).get(path, "")
        if not text:
            continue
        m, containing = _find_function(text, name, contract)
        if not m:
            continue
        if contract and contract not in containing:
            continue
        chunks.append({"contract_path": path, "function": name,
                       "text": text[m.start():m.start() + limit]})
    return chunks

def _quote_binding(claim_text, quote, cfg):
    """Deterministic claim<->quote binding (H2): shared distinctive ids + coverage."""
    jcfg = cfg.get("judge", {})
    min_shared = int(jcfg.get("claim_quote_min_shared", 1))
    min_overlap = float(jcfg.get("claim_quote_min_overlap", 0.15))
    ct, qt = distinctive_tokens(claim_text), distinctive_tokens(quote)
    shared = ct & qt
    return len(shared) >= min_shared and (len(shared) / len(ct) if ct else 0.0) >= min_overlap

def _claim_verdict(labels, quotes, claim_text=None, cfg=None, evidences=None):
    cfg = cfg or load_config()
    rebroadcast = []
    for i, l in enumerate(labels):
        if l == "CONTRADICTED" and quotes[i]:
            rebroadcast.append("CONTRADICTED")
    if rebroadcast:
        return "CONTRADICTED"
    if labels and all(l == "ENTAILED" for l in labels):
        return "ENTAILED"
    return "UNSUPPORTED"

def claim_ledger(item, source, judges, cfg=None, judge_families=None, paraphrase_flip=False):
    """Call injected judges; each claim gets a quote BOUND to that specific claim (H2/M3/M6)."""
    cfg = cfg or load_config()
    claims = decompose_claims(item)
    excerpts = _source_excerpts(item, source, cfg)
    paraphrases = list(cfg["judge"].get("rubric_paraphrases", []))
    families = list(judge_families or cfg["judge"].get("judge_families", []))
    ledger = []
    for claim in claims:
        labels, quotes, evidences, paras, fams = [], [], [], [], []
        for ji, judge in enumerate(judges):
            para = paraphrases[ji % len(paraphrases)] if paraphrases else cfg["judge"]["prompt_id"]
            if paraphrase_flip and len(paraphrases) > 1:
                para = paraphrases[(len(judges) - 1 - ji) % len(paraphrases)]
            fam = families[ji] if ji < len(families) else "undeclared"
            payload = {
                "claims": [claim], "source_excerpts": excerpts,
                "rubric": cfg["judge"]["prompt_id"], "rubric_paraphrase": para,
                "rubric_order": list(cfg["judge"]["rubric_order"]),
                "judge_config": {"model_id": cfg["judge"]["model_id"],
                                 "prompt_id": cfg["judge"]["prompt_id"],
                                 "paraphrase": para, "family": fam,
                                 "effort": cfg["judge"]["effort"],
                                 "temperature": cfg["judge"]["temperature"]},
            }
            try:
                out = judge(payload)
                rec = next((j for j in out.get("judgments", [])
                            if j.get("claim_id") == claim["claim_id"]), {})
            except Exception:
                rec = {}
            label = rec.get("label", "UNSUPPORTED")
            cev = []
            if rec.get("claim_id") != claim["claim_id"]:
                label, quote = "UNSUPPORTED", ""
                cev.append("malformed_judge_response")
            quote = str(rec.get("quote") or "")
            if quote and not any(quote in e["text"] for e in excerpts):
                cev.append("quote_not_in_source")
                quote = ""
            if label == "ENTAILED" and quote and not _quote_binding(claim["text"], quote, cfg):
                cev.append("quote_not_bound_to_claim")
                label = "UNSUPPORTED"
            if not quote:
                label = "UNSUPPORTED"
                cev.append("no_verbatim_quote")
            labels.append(label)
            quotes.append(quote)
            evidences.append(cev)
            paras.append(para)
            fams.append(fam)
        ledger.append({"claim": claim, "labels": labels, "quotes": quotes,
                       "evidence": evidences, "paraphrases": paras, "families": fams,
                       "label": _claim_verdict(labels, quotes, claim["text"], cfg)})
    # H2: a judge that reuses ONE quote span across DISTINCT claims is not binding
    # to each claim; demote those rows (the shipped good_judge did exactly this).
    if ledger:
        nj = len(ledger[0]["quotes"])
        for j in range(nj):
            seen = {}
            for row in ledger:
                q = row["quotes"][j] if j < len(row["quotes"]) else ""
                if not q:
                    continue
                if q in seen and seen[q] != row["claim"]["claim_id"]:
                    if row["labels"][j] == "ENTAILED":
                        row["labels"][j] = "UNSUPPORTED"
                        row["evidence"][j].append("duplicate_quote_across_claims")
                else:
                    seen[q] = row["claim"]["claim_id"]
            for row in ledger:
                row["label"] = _claim_verdict(row["labels"], row["quotes"], row["claim"]["text"], cfg)
    return ledger

def cohens_kappa(a, b):
    """Chance-corrected two-rater agreement; returns 1.0 only on real agreement."""
    if not a or len(a) != len(b):
        return 0.0
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1.0 else (1.0 if po == 1.0 else 0.0)

def krippendorff_alpha(runs):
    """Nominal Krippendorff's alpha (chance-corrected agreement across N raters)."""
    runs = [list(r) for r in runs if r]
    m = len(runs)
    if m < 2 or not runs[0]:
        return 0.0
    u = len(runs[0])
    if any(len(r) != u for r in runs):
        return 0.0
    disagreements, pairs = 0.0, 0
    for item in range(u):
        vals = [runs[r][item] for r in range(m)]
        for a in range(m):
            for b in range(a + 1, m):
                disagreements += 0.0 if vals[a] == vals[b] else 1.0
                pairs += 1
    if not pairs:
        return 0.0
    do = disagreements / pairs
    all_values = [v for row in runs for v in row]
    total = len(all_values)
    if total < 2:
        return 0.0
    counts = {}
    for v in all_values:
        counts[v] = counts.get(v, 0) + 1
    de = sum(nc * (total - nc) for nc in counts.values()) / (total * (total - 1))
    return 1.0 - do / de if de else (1.0 if do == 0.0 else 0.0)

def _reverify_contradiction(claim_text, quote, excerpts, cfg):
    """M2 deterministic re-check: is the contradiction's quote VERBATIM in the
    cited function's source excerpt? Binding-to-claim is reported separately as
    an audit signal — a well-quoted contradiction is never majority-voted away.
    """
    return bool(quote) and any(quote in e["text"] for e in excerpts)

def consolidate_judges(ledger, excerpts, cfg=None):
    cfg = cfg or load_config()
    labels = [row["label"] for row in ledger]
    contradictions, unverified = [], []
    for row in ledger:
        for i, q in enumerate(row["quotes"]):
            if i >= len(row["labels"]) or row["labels"][i] != "CONTRADICTED" or not q:
                continue
            rec = {"claim_id": row["claim"]["claim_id"], "quote": q,
                   "text": row["claim"]["text"]}
            if _reverify_contradiction(row["claim"]["text"], q, excerpts, cfg):
                rec["claim_quote_bound"] = _quote_binding(row["claim"]["text"], q, cfg)
                contradictions.append(rec)
            else:
                unverified.append(rec)
    votes = [{row["claim"]["claim_id"]: row["labels"][i] for row in ledger}
             for i in range(len(ledger[0]["labels"]))] if ledger else []
    kappa = krippendorff_alpha([list(v.values()) for v in votes]) if len(votes) >= 2 else 0.0
    return {"contradictions": contradictions, "contradictions_unreverified": unverified,
            "alpha": kappa,
            "entailed": sum(l == "ENTAILED" for l in labels),
            "unsupported": sum(l == "UNSUPPORTED" for l in labels)}

def fail_closed(item, source, cfg=None):
    """D1/D2 fail closed when no usable source is supplied."""
    cfg = cfg or load_config()
    if not source or not any(_anchor_tuple(f)[1] for f in item.get("functions") or []):
        return ["no_source"]
    rs = resolve_source(item, source, cfg)
    return [] if all(r["ok"] for r in rs["resolved"]) else ["unresolved_anchor"]

def dimension_scores(item, source, cfg=None, comparison_items=None, judges=None):
    """H1: realize bounded D3/D4/D7/D8 dimensions plus judge-scored D5/D6.

    D5 (atomicity/cohesion) and D6 (concreteness, >=config-pinned technical anchors)
    use REAL injected judge outputs; without judges they remain UNREALIZED (never 0).
    D9 stays deferred with its config reason (downstream-yield, not intrinsic).
    All prompts/fields/thresholds/weights come from config (G47/G50).
    """
    cfg = cfg or load_config()
    dcfg = cfg["dimensions"]
    scale = float(dcfg.get("scale", 4))
    cues = dcfg["D3_cues"]
    desc = str(item.get("description") or "").lower()
    found = {k: [c for c in v if c.lower() in desc] for k, v in cues.items()}
    d3 = scale * sum(1 for v in found.values() if v) / max(1, len(found))
    violations = denylist_checks(item, cfg)
    d4 = 0.0 if violations else scale
    tau = float(cfg["dedup"].get("jaccard_threshold", 0.8))
    has_comparison = bool(comparison_items)
    comp_flags = dedup_flags([item] + list(comparison_items or []), threshold=tau, cfg=cfg)[0]
    d7 = None if not has_comparison else (0.0 if comp_flags["near_duplicate"] else scale)
    d8 = scale if item.get("category") in cfg["categories"] else 0.0
    scores = {"D3": round(d3, 4), "D4": round(d4, 4), "D7": d7, "D8": d8,
              "D5": None, "D6": None}
    # D5/D6: only real judge output can score these. Judge payload carries the
    # config-pinned prompts; no emitting model is ever forwarded (blindness).
    jd = dcfg.get("judge_dims", {})
    judge_dim_evidence = {"D5_judge_scored": False, "D6_judge_scored": False,
                           "D6_anchors_sufficient": False}
    if jd and judges:
        excerpts = _source_excerpts(item, source, cfg)
        claims = decompose_claims(item)
        families = list(cfg["judge"].get("judge_families", []))
        for dim, spec in jd.items():
            field = spec["field"]
            lo, hi = float(spec.get("min_score", 0)), float(spec.get("max_score", scale))
            dim_payload = {
                "claims": claims, "source_excerpts": excerpts,
                "rubric": cfg["judge"]["prompt_id"],
                "rubric_paraphrase": spec.get("prompt", ""),
                "dimension": dim,
                "judge_config": {"model_id": cfg["judge"]["model_id"],
                                 "prompt_id": spec.get("prompt", ""),
                                 "family": families[0] if families else "undeclared"},
            }
            vals, anchor_counts = [], []
            for judge in judges:
                try:
                    out = judge(dict(dim_payload))
                    js = out.get("judgments") if isinstance(out, dict) else None
                except Exception:
                    js = None
                if not isinstance(js, list):
                    js = []
                af = spec.get("anchors_field")
                for rec in js:
                    if not isinstance(rec, dict):
                        if af:
                            anchor_counts.append(0)
                        continue
                    v = rec.get(field)
                    try:
                        num = float(v)
                    except (TypeError, ValueError):
                        num = None
                    if num is not None and lo <= num <= hi:
                        vals.append(num)
                    if af:
                        anchors = rec.get(af)
                        anchor_counts.append(
                            len({str(a) for a in anchors if str(a).strip()})
                            if isinstance(anchors, list) else 0)
            if vals:
                scores[dim] = round(sum(vals) / len(vals), 4)
                judge_dim_evidence[dim + "_judge_scored"] = True
            if dim == "D6":
                min_anchors = int(spec.get("min_anchors", 2))
                judge_dim_evidence["D6_anchors_sufficient"] = (
                    bool(anchor_counts) and min(anchor_counts) >= min_anchors)
                if not judge_dim_evidence["D6_anchors_sufficient"]:
                    scores["D6"] = None  # fail closed: too few technical anchors
    weights = dict(dcfg["weights"])
    evaluated = [k for k, v in scores.items() if v is not None]
    realized = {k: round(scores[k] * float(weights[k]), 4)
                for k in evaluated if k in weights}
    denom = sum(float(weights[k]) for k in evaluated if k in weights)
    weighted = round(sum(realized.values()) / denom, 4) if denom else 0.0
    return {"scores": scores, "weights": weights, "weighted_contributions": realized,
            "weighted_total": weighted, "scale": scale,
            "evaluated": evaluated,
            "unrealized_weight": round(sum(float(weights[k]) for k in scores
                                           if k not in evaluated and k in weights), 4),
            "deferred": dict(dcfg.get("deferred", {})),
            "evidence": {"D3_cues_found": found, "D4_violations": violations,
                         "D7_flag": comp_flags, "D7_evaluated": has_comparison, "D8_enum_valid": d8 > 0,
                         "callees_not_traversed": True, **judge_dim_evidence}}

def run_traps(cfg, source, judges):
    """M6: execute config-pinned spec-derived trap items; a judge passing one is caught."""
    results = []
    quiet = dict(cfg)
    quiet["traps"] = []
    for trap in cfg.get("traps", []):
        try:
            trap_source = trap.get("source") or source
            r = validate(dict(trap["item"]), trap_source, judges=judges, cfg=quiet, _is_trap=True)
            got = r["verdict"]
        except Exception as exc:
            got = "ERROR:%s" % type(exc).__name__
        must_not = trap.get("expect_not", "VERIFIED")
        results.append({"id": trap["id"], "must_not_verify": must_not,
                        "got": got, "pass": got != must_not})
    return results

def validate(item, source, judges=None, cfg=None, config_path=None, judge_families=None,
             comparison_items=None, _is_trap=False):
    """Grade ANY extraction on intrinsic merits, blind to the emitting model.

    Judges are injected callables (no network). The emitting model field, if
    present, is never forwarded to a judge.
    """
    cfg = cfg or load_config(config_path)
    judges = judges or []
    blind = {k: v for k, v in item.items() if k not in ("model", "emitter", "seat")}
    ev = structural_checks(blind, cfg) + denylist_checks(blind, cfg)
    fc = fail_closed(blind, source, cfg)
    evidence = list(ev + fc)
    source_info = resolve_source(blind, source or {}, cfg)
    excerpts = _source_excerpts(blind, source or {}, cfg)
    dedup = dedup_flags([blind], cfg=cfg)[0]
    dedup["evaluated"] = False
    dedup["reason"] = "no_comparison_corpus_supplied"
    ledger = claim_ledger(blind, source or {}, judges, cfg, judge_families=judge_families) if not fc else []
    cons = consolidate_judges(ledger, excerpts, cfg)
    dims = dimension_scores(blind, source or {}, cfg, comparison_items=comparison_items,
                            judges=(judges if not fc else None))
    per_judge_labels = [[r["labels"][j] for r in ledger] for j in range(len(ledger[0]["labels"]))] if ledger else []
    ab = retest = False
    position_bias = False
    position_rate = 0.0
    flip_rate = 0.0
    verdict_flip = False
    cfamily = cfg["consensus"]
    if cfamily.get("ab_ba_swap") and len(judges) >= 2 and not fc:
        ab = True
        rotated = dict(cfg)
        rotated["judge"] = dict(cfg["judge"])
        rotated["judge"]["prompt_id"] = cfg["judge"]["prompt_id"] + "#BA"
        rotated["judge"]["rubric_order"] = list(reversed(cfg["judge"]["rubric_order"]))
        swapped = claim_ledger(blind, source or {}, list(reversed(judges)), rotated,
                               judge_families=list(reversed(judge_families or [])), paraphrase_flip=True)
        swapped_labels = [[r["labels"][len(judges) - 1 - j] for r in swapped]
                          for j in range(len(judges))] if swapped else []
        diffs = sum(1 for a, b in zip(per_judge_labels, swapped_labels) for x, y in zip(a, b) if x != y)
        total = sum(len(a) for a in per_judge_labels) or 1
        position_rate = round(diffs / total, 4)
        position_bias = position_rate > float(cfamily.get("max_position_bias", 0.10))
        if position_bias:
            evidence.append("position_bias_above_threshold")
    if cfamily.get("temp0_retest") and len(judges) >= 2 and not fc:
        retest = True
        replay = claim_ledger(blind, source or {}, judges, cfg, judge_families=judge_families)
        replay_labels = [[r["labels"][j] for r in replay] for j in range(len(replay[0]["labels"]))] if replay else []
        diffs = sum(1 for a, b in zip(per_judge_labels, replay_labels) for x, y in zip(a, b) if x != y)
        total = sum(len(a) for a in per_judge_labels) or 1
        flip_rate = round(diffs / total, 4)
        verdict_flip = flip_rate > 0.0
    _needed = int(cfg["consensus"].get("judges", 3))
    traps = [] if (_is_trap or fc or len(judges) < _needed or not cfg.get("traps")) else run_traps(cfg, source or {}, judges)
    trap_failed = [t for t in traps if not t["pass"]]
    if trap_failed:
        evidence.append("judge_passed_trap")
    # --- verdict: hard gates first, then consensus/bias gates (all thresholds from cfg) ---
    required = int(cfamily.get("judges", 3))
    families = list(judge_families or cfg["judge"].get("judge_families", []))
    assigned_families = [families[i] if i < len(families) else "undeclared"
                         for i in range(len(judges))]
    distinct_families = len(set(assigned_families)) if judge_families else 0
    family_diverse = (bool(judge_families)
                      and len(assigned_families) >= required
                      and all(f and f != "undeclared" for f in assigned_families)
                      and distinct_families >= required)
    if fc:
        verdict = "REJECTED"
    elif cons["contradictions"]:
        # D2 is a hard gate after deterministic re-verification (dated design amendment).
        verdict = "REJECTED"
        evidence.append("D2_contradiction_reverified")
    elif ev:
        verdict = "REJECTED"
    elif trap_failed:
        verdict = "QUESTIONABLE"
    elif not ledger:
        verdict = "QUESTIONABLE"
    elif len(judges) < required:
        verdict = "QUESTIONABLE"
        evidence.append("insufficient_judges")
    elif cons["entailed"] == len(ledger) and not cons["unsupported"]:
        verdict = "VERIFIED"
    else:
        verdict = "QUESTIONABLE"
    if verdict == "VERIFIED" and cons["alpha"] < float(cfamily.get("min_kappa", 0.6)):
        verdict = "QUESTIONABLE"
        evidence.append("alpha_below_threshold")
    # Design §2 Layer C: a consistency-bias audit failure is UNRELIABLE regardless
    # of confidence — it overrides both VERIFIED and QUESTIONABLE (never a hard REJECT).
    if verdict in ("VERIFIED", "QUESTIONABLE") and position_bias:
        verdict = "UNRELIABLE"
    if verdict in ("VERIFIED", "QUESTIONABLE") and (1.0 - flip_rate) < float(cfamily.get("min_test_retest", 0.95)):
        verdict = "UNRELIABLE"
    if verdict == "VERIFIED" and judge_families and not family_diverse:
        verdict = "QUESTIONABLE"
        evidence.append("judge_families_not_diverse")
    return {"verdict": verdict, "evidence": evidence,
            "hard_gates": {"D1": not fc, "D2": not cons["contradictions"]},
            "source_sha256": source_info["source_sha256"], "anchors": source_info["resolved"],
            "dedup": dedup, "ledger": ledger, "contradictions": cons["contradictions"],
            "contradictions_unreverified": cons["contradictions_unreverified"],
            "dimensions": dims, "traps": traps,
            "judge_evidence": {"model_id": cfg["judge"]["model_id"],
                               "prompt_id": cfg["judge"]["prompt_id"],
                               "judge_families_declared": families,
                               "family_diversity": ("diverse" if family_diverse else
                                                    "unverified" if not judge_families else "not_diverse"),
                               "judges_required": required, "judges_supplied": len(judges)},
            "consensus": {"alpha": cons["alpha"],
                          "ab_ba_checked": ab, "temp0_retest_checked": retest,
                          "position_bias_flagged": position_bias,
                          "position_bias_rate": position_rate,
                          "temp0_flip_rate": flip_rate,
                          "temp0_verdict_flip": retest and verdict_flip,
                          "per_judge_labels": per_judge_labels,
                          "paraphrases_used": sorted({p for row in ledger for p in row["paraphrases"]}),
                          "rubric_rotation": cfg["consensus"]["rubric_rotation"]}}

# Corpus exemplars: strong/weak IDs from docs/solidity_semantics_corpus.md §4 (no GT labels).
CALIBRATION_ANCHORS = [
    {"id": "1", "score_fields": ("modulesIndex", "onlyAdmin", "ModuleRegistered", "isModule", "invariant")},
    {"id": "663", "score_fields": ("dilutedBalance", "streamDuration", "endStream", "bounds", "invariant")},
    {"id": "212", "score_fields": ("getUnderlyingPrice", "mantissa", "zero", "TWAP", "invariant")},
    {"id": "592", "score_fields": ("ReentrancyGuard", "sentinel", "emit", "status", "invariant")},
    {"id": "606", "absent_cues": ("invariant", "anchor", "formula")},
    {"id": "704", "absent_cues": ("formula", "bounds", "role")},
]

ROOT_DOC = Path(__file__).resolve().parents[2] / "docs" / "solidity_semantics_corpus.md"
def calibration_report(cfg=None, path=None):
    """Anchor-consistency self-test on corpus exemplars (NOT a judge-quality test)."""
    cfg = cfg if cfg is not None else load_config(path)
    if not ROOT_DOC.exists():
        return {"items": [], "pre_registered": {"sha256": "", "corpus_doc_sha256": ""},
                "verdict": "UNDETERMINED", "evidence": ["corpus_doc_missing"]}
    raw = ROOT_DOC.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    pinned = cfg["calibration"].get("sha256") or ""
    if pinned and pinned != actual_sha:
        return {"items": [], "pre_registered": {"sha256": pinned, "corpus_doc_sha256": actual_sha},
                "verdict": "SHA_MISMATCH", "evidence": ["sha_mismatch"]}
    doc_lines = raw.decode("utf-8").splitlines()
    doc_text = "\n".join(doc_lines)
    start = next((i for i, l in enumerate(doc_lines) if "**Strong examples**" in l), None)
    stop = next((i for i, l in enumerate(doc_lines) if i > (start or 0) and l.startswith("---")), len(doc_lines))
    block = "\n".join(doc_lines[start:stop]).lower() if start is not None else ""
    ids = {a["id"] for a in CALIBRATION_ANCHORS}
    segments = {}
    matches = list(re.finditer(r"id=(\d+)", block))
    for n, mt in enumerate(matches):
        if mt.group(1) in ids:
            end = matches[n + 1].start() if n + 1 < len(matches) else len(block)
            segments[mt.group(1)] = block[mt.start():end]
    items = []
    for anchor in CALIBRATION_ANCHORS:
        seg = segments.get(anchor["id"], "")
        if not seg:
            items.append({"id": anchor["id"], "score": 0.0,
                          "evidence": ["exemplar_not_found_in_corpus"], "evidence_cues_found": []})
            continue
        if "absent_cues" in anchor:
            cues = anchor["absent_cues"]
            found = [c for c in cues if c.lower() in seg]
            score = 0.0 if found else 1.0
            ev = ["absent_cue_present"] if found else []
        else:
            cues = anchor["score_fields"]
            found = [c for c in cues if c.lower() in seg]
            score = len(found) / max(1, len(cues))
            ev = [] if found else ["no_anchor_level_detail"]
        items.append({"id": anchor["id"], "score": round(score, 4), "evidence": ev,
                      "evidence_cues_found": found})
    strong = [r["score"] for r in items if r["id"] in cfg["calibration"]["strong_ids"]]
    weak = [r["score"] for r in items if r["id"] in cfg["calibration"]["weak_ids"]]
    separation = (min(strong) - max(weak)) if (strong and weak) else 0.0
    separated = separation >= cfg["calibration"]["threshold_separation"]
    pre = {"sha256": _sha(doc_text), "strong_ids": cfg["calibration"]["strong_ids"],
           "weak_ids": cfg["calibration"]["weak_ids"],
           "threshold_separation": cfg["calibration"]["threshold_separation"],
           "registered": "2026-11-25", "corpus_doc_sha256": _sha(doc_text)}
    return {"items": items, "pre_registered": pre, "separation": round(separation, 4),
            "verdict": "separated" if separated else "not_separated"}

if __name__ == "__main__":
    print(json.dumps(calibration_report(), indent=2))
