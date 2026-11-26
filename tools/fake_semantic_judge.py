"""Deterministic fake judge for the semantic validator tool test (no network, no model).

Reads the validator payload from stdin and returns one ENTAILED judgment per claim
with a verbatim quote from the supplied source excerpt, bound to the claim text.
"""
import json
import sys

payload = json.load(sys.stdin)
claims = payload["claims"]
excerpts = payload["source_excerpts"]
quote = excerpts[0]["text"][:120] if excerpts else ""
judgments = [{"claim_id": c["claim_id"], "label": "ENTAILED", "quote": quote} for c in claims]
json.dump({"judgments": judgments}, sys.stdout)
