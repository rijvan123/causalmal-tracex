# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Hash-chained, append-only provenance ledger (equation (2); Fig. 5b; Supplementary Equations (S1)-(S2)).

entry(i) = canonical JSON of the fixed S2 fields (evidence_id, sha256, action, model_hash, seed,
           intervention_hash, actor, timestamp_token), keys sorted, no whitespace variation;
h(i)     = SHA-256(entry(i) || h(i-1)), h(0) = 32 zero bytes;
R        = Merkle root of h(1..n) with the RFC 6962 split (largest power of two below n);
the run is closed by an Ed25519 signature over R || n (8 bytes, big-endian) || timestamp, signed locally
(no RFC 3161 time-stamping service is used; stated in the captions and text).
Actions are restricted to: acquire, intervene, attribute, verify, report, dispose.
"""
import hashlib
import hmac
import json
import os
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

ACTIONS = ("acquire", "intervene", "attribute", "verify", "report", "dispose")  # S2 ledger actions
FIELDS = ("evidence_id", "sha256", "action", "model_hash", "seed", "intervention_hash", "actor", "timestamp_token")
ZERO = b"\x00" * 32                                                             # h(0) = 0^256


def H(b):
    """SHA-256 digest (bytes)."""
    return hashlib.sha256(b).digest()


def canonical(entry):
    """Canonical byte encoding of an entry: only the fixed fields, sorted keys, compact separators."""
    return json.dumps({k: entry[k] for k in FIELDS}, sort_keys=True, separators=(",", ":")).encode()


def merkle_root(leaves):
    """RFC 6962-style Merkle root over a list of 32-byte leaves (n - 1 internal hashes)."""
    if not leaves:
        return ZERO
    if len(leaves) == 1:
        return leaves[0]
    k = 1
    while k * 2 < len(leaves):                                                  # largest power of two < n
        k *= 2
    return H(merkle_root(leaves[:k]) + merkle_root(leaves[k:]))


def utc_now():
    """Local timestamp token (ISO 8601, UTC); signed with the run signature, not by an external TSA."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Pseudonymiser:
    """psi(v) = HMAC-SHA-256(kappa, v) (equation (4)); kappa is a 256-bit key kept outside every package."""

    def __init__(self, key_path):
        if not os.path.exists(key_path):                                       # generate once, never derived from data
            os.makedirs(os.path.dirname(key_path), exist_ok=True)
            with open(key_path, "wb") as fh:
                fh.write(os.urandom(32))
            os.chmod(key_path, 0o400)
        with open(key_path, "rb") as fh:
            self.key = fh.read()
        self.fingerprint = hashlib.sha256(b"kappa-fingerprint:" + self.key).hexdigest()  # safe to publish

    def __call__(self, value, n_hex=16):
        """Pseudonym of a user, host or address string (lower-cased, stripped); '' stays ''."""
        v = (value or "").strip().lower()
        if not v or v in ("-", "null", "n/a"):
            return ""
        return hmac.new(self.key, v.encode("utf-8", "replace"), hashlib.sha256).hexdigest()[:n_hex]


class Ledger:
    """Append-only JSONL ledger with hash chain, Merkle root and local Ed25519 signature."""

    def __init__(self, path, sign_key_path, actor="pipeline"):
        self.path, self.sign_key_path = path, sign_key_path
        self.entries, self.chain = [], []
        self.actor = actor
        if os.path.exists(path):                                               # resume an existing ledger
            for line in open(path):
                rec = json.loads(line)
                self.entries.append({k: rec[k] for k in FIELDS})
                self.chain.append(bytes.fromhex(rec["h"]))
        if not os.path.exists(sign_key_path):                                  # local signing key (never shipped)
            sk = Ed25519PrivateKey.generate()
            with open(sign_key_path, "wb") as fh:
                fh.write(sk.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))
            os.chmod(sign_key_path, 0o400)
        with open(sign_key_path, "rb") as fh:
            self.sk = serialization.load_pem_private_key(fh.read(), password=None)

    def append(self, evidence_id, sha256, action, model_hash="", seed=-1, intervention_hash="", ts=None):
        """Add one entry; returns h(i) as hex."""
        assert action in ACTIONS, action
        e = {"evidence_id": evidence_id, "sha256": sha256, "action": action, "model_hash": model_hash,
             "seed": int(seed), "intervention_hash": intervention_hash, "actor": self.actor,
             "timestamp_token": ts or utc_now()}
        h_prev = self.chain[-1] if self.chain else ZERO
        h_i = H(canonical(e) + h_prev)                                         # h(i) = H(entry(i) || h(i-1))
        self.entries.append(e)
        self.chain.append(h_i)
        with open(self.path, "a") as fh:                                       # append-only file
            fh.write(json.dumps({**e, "h_prev": h_prev.hex(), "h": h_i.hex()}, sort_keys=True) + "\n")
        return h_i.hex()

    def close_run(self, out_json):
        """Merkle root over the whole chain and a signed statement (R, n, timestamp)."""
        root, n, ts = merkle_root(self.chain), len(self.chain), utc_now()
        stmt = root + n.to_bytes(8, "big") + ts.encode()
        sig = self.sk.sign(stmt)
        pub = self.sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
        rec = {"merkle_root": root.hex(), "n_entries": n, "timestamp": ts, "signature_ed25519": sig.hex(),
               "public_key_ed25519": pub.hex(), "signing": "local Ed25519 key; no RFC 3161 service"}
        with open(out_json, "w") as fh:
            json.dump(rec, fh, indent=1)
        return rec


def verify_ledger(ledger_path, close_json, item_lookup=None):
    """Verification walk: recompute the chain from the entries, the Merkle root and the signature;
    optionally re-hash acquired items (item_lookup(evidence_id) -> bytes digest hex or None)."""
    rec = json.load(open(close_json))
    entries = [json.loads(l) for l in open(ledger_path)]
    h_prev, chain, problems = ZERO, [], []
    for i, e in enumerate(entries):
        h_i = H(canonical(e) + h_prev)
        if e.get("h_prev") != h_prev.hex() or e.get("h") != h_i.hex():
            problems.append(f"chain break at entry {i}")
        if e["action"] not in ACTIONS:
            problems.append(f"unknown action at entry {i}")
        if item_lookup is not None and e["action"] == "acquire":
            got = item_lookup(e["evidence_id"])
            if got is not None and got != e["sha256"]:
                problems.append(f"item digest mismatch at entry {i} ({e['evidence_id']})")
        chain.append(h_i)
        h_prev = h_i
    n = rec["n_entries"]
    root = merkle_root(chain[:n])
    if len(chain) != n:
        problems.append(f"entry count {len(chain)} != signed n {n}")
    if root.hex() != rec["merkle_root"]:
        problems.append("Merkle root mismatch")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(rec["public_key_ed25519"])).verify(
            bytes.fromhex(rec["signature_ed25519"]), root + n.to_bytes(8, "big") + rec["timestamp"].encode())
    except InvalidSignature:
        problems.append("signature invalid")
    return problems
