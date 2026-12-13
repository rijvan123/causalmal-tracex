# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from causalmal_tracex import ledger as L  # noqa: E402


def test_hash_chain_and_merkle(tmp_path):
    lg = L.Ledger(str(tmp_path / "ledger.jsonl"), str(tmp_path / "sign.pem"), actor="test")
    for i in range(5):
        lg.append(f"ev{i}", hashlib.sha256(str(i).encode()).hexdigest(), "acquire", seed=1, ts="2026-12-13T00:00:00Z")
    recs = [json.loads(x) for x in open(tmp_path / "ledger.jsonl")]
    prev = L.ZERO
    for r in recs:
        e = {k: r[k] for k in L.FIELDS}
        assert r["h"] == L.H(L.canonical(e) + prev).hex()
        prev = bytes.fromhex(r["h"])
    close = lg.close_run(str(tmp_path / "close.json"))
    assert close["n_entries"] == 5
    assert close["merkle_root"] == L.merkle_root([bytes.fromhex(r["h"]) for r in recs]).hex()


def test_tamper_changes_chain(tmp_path):
    lg = L.Ledger(str(tmp_path / "l.jsonl"), str(tmp_path / "k.pem"))
    h1 = lg.append("a", "0" * 64, "acquire", ts="t")
    e = dict(lg.entries[0]); e["sha256"] = "1" * 64
    assert L.H(L.canonical(e) + L.ZERO).hex() != h1
