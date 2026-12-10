"""ed25519 notarization signing core (option A, owner approved 2026-11-23).

Asymmetric replacement for the symmetric HMAC note MAC: the gate signs each
notarization note with a local ed25519 private key; verifiers (any clone, CI) check
the signature against PUBLIC keys pinned in a committed trust anchor - no shared
secret, so foreign-legit notes verify and forgeries cannot. Pure functions over the
cryptography library; the gate/auditor integration wires these in (see
docs/design/ED25519_NOTE_SIGNING.md). Private keys never leave the machine.
"""
import base64
import hashlib
import json
import os

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)

# Fields excluded from the signed canonical body (the signature itself, and the
# legacy HMAC fields kept only for the transition period).
_UNSIGNED = ("sig", "sig_alg", "sig_key_id", "mac", "mac_key_created", "_prior_mac")


def _key_id(pub_raw):
    return hashlib.sha256(pub_raw).hexdigest()[:16]


def keygen():
    """Generate a fresh ed25519 keypair. Returns private_pem (store 0600, never
    commit), pubkey_b64 (raw 32 bytes, for the trust anchor), key_id."""
    priv = Ed25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    priv_pem = priv.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption())
    return {"private_pem": priv_pem.decode(),
            "pubkey_b64": base64.b64encode(pub_raw).decode(),
            "key_id": _key_id(pub_raw)}


def canonical_body(note):
    """Deterministic signed bytes: note minus signature/legacy-mac fields, sorted
    keys, compact separators. Field-order independent.

    surrogatepass (external review 2026-12-09, propagation arc): the notary embeds
    artifact bodies via decode('utf-8','surrogateescape'), so a note CAN carry lone
    surrogates; the strict encode raised UnicodeEncodeError - signing such a note
    crashed before producing a signature and verify() turned the same crash into a
    permanent refusal. surrogatepass is BYTE-IDENTICAL to strict utf-8 for notes
    without surrogates (every existing signature stays valid) and encodes lone
    surrogates deterministically instead of raising."""
    body = {k: v for k, v in note.items() if k not in _UNSIGNED}
    return json.dumps(body, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8", "surrogatepass")


def sign(note, private_pem):
    """Return a copy of note with sig_alg/sig_key_id/sig over canonical_body."""
    priv = serialization.load_pem_private_key(private_pem.encode(), password=None)
    pub_raw = priv.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    sig = priv.sign(canonical_body(note))
    out = dict(note)
    out["sig_alg"] = "ed25519"
    out["sig_key_id"] = _key_id(pub_raw)
    out["sig"] = base64.b64encode(sig).decode()
    return out


def load_trust_anchor_data(data):
    """Build {key_id: pubkey_b64} from a parsed anchor document: {keys:[{id,pubkey_b64,...}]}
    (or a bare list). The auditor feeds it HEAD's tree blob, never the working tree."""
    keys = data.get("keys", []) if isinstance(data, dict) else data
    return {k["id"]: k["pubkey_b64"] for k in keys}


def load_trust_anchor(path):
    """Load pinned public keys from a committed anchor file. Returns {key_id: pubkey_b64}."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    return load_trust_anchor_data(data)


def verify(note, trust):
    """Verify a note's ed25519 signature against pinned keys. Returns (ok, reason):
    valid | no_sig | unknown_key | bad_sig | error:<...>. A missing signature is
    'no_sig' (the caller decides legacy fallback vs strict refusal); an unknown
    key_id is 'unknown_key' (strict refuses; transition may warn-degrade)."""
    if note.get("sig_alg") != "ed25519" or not note.get("sig"):
        return False, "no_sig"
    pub_b64 = trust.get(note.get("sig_key_id"))
    if not pub_b64:
        return False, "unknown_key"
    try:
        pub = Ed25519PublicKey.from_public_bytes(base64.b64decode(pub_b64))
        pub.verify(base64.b64decode(note["sig"]), canonical_body(note))
        return True, "valid"
    except InvalidSignature:
        return False, "bad_sig"
    except Exception as exc:  # malformed key/sig bytes
        return False, "error:" + str(exc)[:60]


def _cli():
    import argparse
    ap = argparse.ArgumentParser(description="ed25519 notarization key management (option A)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("keygen", help="generate the machine signing key (~/.adversary-gate/signing_key.pem)")
    pk = sub.add_parser("pin-key", help="pin a public key into .gate-trust/keys.json (run in the repo)")
    pk.add_argument("pubkey_b64")
    pk.add_argument("--owner", default="owner")
    args = ap.parse_args()
    if args.cmd == "keygen":
        k = keygen()
        d = os.path.join(os.path.expanduser("~"), ".adversary-gate")
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "signing_key.pem")
        if os.path.exists(p):
            raise SystemExit("signing key already exists at %s - refusing to overwrite" % p)
        # CREATE the key 0600 (gate_20261209-121850 LOW): the old open() + chmod
        # pair left a window where another local user could read the private key.
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(k["private_pem"])
        try:
            os.chmod(p, 0o600)   # explicit; Windows emulates read-only only
        except OSError:
            pass
        print("private key:", p)
        print("key_id:", k["key_id"])
        print("pubkey_b64:", k["pubkey_b64"])
        print("pin it in each repo:  python note_signing.py pin-key %s --owner <name>" % k["pubkey_b64"])
    elif args.cmd == "pin-key":
        raw = base64.b64decode(args.pubkey_b64)
        kid = _key_id(raw)
        anchor = os.path.join(os.getcwd(), ".gate-trust", "keys.json")
        os.makedirs(os.path.dirname(anchor), exist_ok=True)
        data = {"keys": []}
        if os.path.isfile(anchor):
            data = json.load(open(anchor, encoding="utf-8"))
        if any(x.get("id") == kid for x in data.get("keys", [])):
            print("already pinned:", kid)
            return
        data.setdefault("keys", []).append(
            {"id": kid, "pubkey_b64": args.pubkey_b64, "owner": args.owner})
        with open(anchor, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, indent=2)
            fh.write("\n")
        print("pinned", kid, "->", anchor)


if __name__ == "__main__":
    _cli()
