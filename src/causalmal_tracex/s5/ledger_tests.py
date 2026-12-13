# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Ledger overhead and tamper tests (Fig. 10b; equations (2), (3), (24)).

Overhead: wall-clock time to append n entries and close the run (Merkle root + Ed25519 signature) and to verify the
ledger, for n = 1,000 ... 100,000, 5 repetitions; storage in bytes per entry. Tamper tests (200 trials per attack on
ledgers of 1,000 entries that mix acquire, intervene, attribute, verify and report entries): field edit, digest
swap, entry deletion, reordering, insertion of a forged entry, truncation, forged signature, and relabelling a
counterfactual ('intervene') entry as observed ('acquire'), with and without recomputing the chain, and a full
rewrite re-signed with a new key (detected only when the verifier pins the published public key). The signing key
is generated in the S5 workspace and is never packed into any archive."""
import hashlib
import json
import os
import random
import tempfile
import time

import numpy as np

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization

from causalmal_tracex.ledger import H, Ledger, ZERO, canonical, merkle_root, verify_ledger
from causalmal_tracex.s5.common import KEYS, RES, jdump, say


def build(path, key, n, rng):
    led = Ledger(path, key, actor="CausalMal-TraceX S5 ledger test")
    acts = ["acquire"] * 3 + ["intervene", "attribute", "verify", "report"]
    for i in range(n):
        a = acts[i % len(acts)]
        led.append(f"item-{i:06d}", hashlib.sha256(f"{i}".encode()).hexdigest(), a,
                   model_hash=hashlib.sha256(b"model").hexdigest() if a != "acquire" else "", seed=20261208,
                   intervention_hash=hashlib.sha256(f"cf{i}".encode()).hexdigest() if a == "intervene" else "",
                   ts="2026-12-09T00:00:00Z")
    return led


def overhead(sizes=(1000, 10000, 100000), reps=5):
    out = []
    key = os.path.join(KEYS, "s5_ledger_test_ed25519.pem")
    for n in sizes:
        for r in range(reps):
            with tempfile.TemporaryDirectory() as td:
                p = os.path.join(td, "l.jsonl")
                t = time.perf_counter()
                led = build(p, key, n, random.Random(r))
                t_app = time.perf_counter() - t
                t = time.perf_counter()
                led.close_run(os.path.join(td, "c.json"))
                t_close = time.perf_counter() - t
                t = time.perf_counter()
                prob = verify_ledger(p, os.path.join(td, "c.json"))
                t_ver = time.perf_counter() - t
                out.append({"n_entries": n, "rep": r, "append_s": t_app, "close_s": t_close, "verify_s": t_ver,
                            "bytes": os.path.getsize(p), "bytes_per_entry": os.path.getsize(p) / n,
                            "append_ms_per_1000": 1000 * t_app / n * 1000, "verify_ms_per_1000": 1000 * t_ver / n * 1000,
                            "problems_on_clean": len(prob)})
    return out


def _rewrite(path, entries, recompute):
    """Write entries back; recompute=True rebuilds h_prev/h so the chain is internally consistent (attacker who
    can rewrite the file but not sign)."""
    with open(path, "w") as fh:
        h_prev = ZERO
        for e in entries:
            if recompute:
                h = H(canonical(e) + h_prev)
                e = {**e, "h_prev": h_prev.hex(), "h": h.hex()}
                h_prev = h
            fh.write(json.dumps(e, sort_keys=True) + "\n")


def tamper(trials=200, n=1000, seed=20261208):
    key = os.path.join(KEYS, "s5_ledger_test_ed25519.pem")
    rng = random.Random(seed)
    attacks = ["edit_field", "swap_digest", "delete_entry", "reorder", "insert_forged", "truncate", "forge_signature",
               "relabel_cf_as_observed", "relabel_cf_as_observed_recomputed_chain", "edit_recomputed_chain",
               "rewrite_resign_new_key"]
    res = {a: [] for a in attacks}
    res_pin = {a: [] for a in attacks}
    with tempfile.TemporaryDirectory() as td:
        p0 = os.path.join(td, "base.jsonl")
        c0 = os.path.join(td, "base.json")
        build(p0, key, n, rng).close_run(c0)
        base = [json.loads(l) for l in open(p0)]
        close = json.load(open(c0))
        assert verify_ledger(p0, c0) == []
        pinned = close["public_key_ed25519"]
        for a in attacks:
            for t in range(trials):
                E = [dict(e) for e in base]
                cj = dict(close)
                i = rng.randrange(n)
                recompute = "recomputed" in a or a == "rewrite_resign_new_key"
                if a in ("edit_field", "edit_recomputed_chain"):
                    E[i]["evidence_id"] = E[i]["evidence_id"] + "x"
                elif a == "swap_digest":
                    E[i]["sha256"] = hashlib.sha256(os.urandom(8)).hexdigest()
                elif a == "delete_entry":
                    del E[i]
                elif a == "reorder":
                    j = (i + 1 + rng.randrange(n - 1)) % n
                    E[i], E[j] = E[j], E[i]
                elif a == "insert_forged":
                    f = dict(E[i])
                    f["evidence_id"] = "forged"
                    E.insert(i, f)
                elif a == "truncate":
                    E = E[:max(1, i)]
                elif a == "forge_signature":
                    sig = bytearray(bytes.fromhex(cj["signature_ed25519"]))
                    sig[rng.randrange(len(sig))] ^= 1 << rng.randrange(8)
                    cj["signature_ed25519"] = sig.hex()
                elif a == "rewrite_resign_new_key":
                    cand = [k for k, e in enumerate(E) if e["action"] == "intervene"]
                    k = rng.choice(cand)
                    E[k]["action"] = "acquire"
                    E[k]["intervention_hash"] = ""
                elif a.startswith("relabel_cf"):
                    cand = [k for k, e in enumerate(E) if e["action"] == "intervene"]
                    k = rng.choice(cand)
                    E[k]["action"] = "acquire"
                    E[k]["intervention_hash"] = ""
                p = os.path.join(td, "t.jsonl")
                c = os.path.join(td, "t.json")
                _rewrite(p, E, recompute)
                if a == "rewrite_resign_new_key":                                   # attacker signs a new root
                    chain = [bytes.fromhex(json.loads(l)["h"]) for l in open(p)]
                    root, n_, ts = merkle_root(chain), len(chain), cj["timestamp"]
                    sk = Ed25519PrivateKey.generate()
                    cj["signature_ed25519"] = sk.sign(root + n_.to_bytes(8, "big") + ts.encode()).hex()
                    cj["public_key_ed25519"] = sk.public_key().public_bytes(serialization.Encoding.Raw,
                                                                            serialization.PublicFormat.Raw).hex()
                    cj["merkle_root"] = root.hex()
                json.dump(cj, open(c, "w"))
                det = len(verify_ledger(p, c)) > 0
                res[a].append(det)
                res_pin[a].append(det or cj["public_key_ed25519"] != pinned)
    return [{"attack": a, "trials": len(v), "detected": int(sum(v)), "detection_rate": float(np.mean(v)),
             "detection_rate_pinned_key": float(np.mean(res_pin[a]))} for a, v in res.items()]


def job_ledger(log=say):
    os.makedirs(KEYS, exist_ok=True)
    t0 = time.time()
    ov = overhead()
    tp = tamper()
    out = os.path.join(RES, "ledger")
    os.makedirs(out, exist_ok=True)
    import pandas as pd
    pd.DataFrame(ov).to_csv(os.path.join(out, "ledger_overhead.csv"), index=False)
    pd.DataFrame(tp).to_csv(os.path.join(out, "ledger_tamper_tests.csv"), index=False)
    log(f"ledger tests done {time.time() - t0:.0f}s: " + "; ".join(f"{r['attack']} {r['detection_rate']:.2f}" for r in tp))
    return {"seconds": time.time() - t0}


def jobs():
    return [{"id": "ledger_tests", "module": "causalmal_tracex.s5.ledger_tests", "fn": "job_ledger", "est": 400}]
