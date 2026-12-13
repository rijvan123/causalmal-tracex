# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Shared paths, seeds and helpers for the S5 runs. Every number written by S5 is 'measured' unless a field says
'reported'."""
import hashlib
import json
import os
import time

import numpy as np

ROOT = os.environ.get("CMT_S5_ROOT", "/home/user/s5")
DERIVED = os.path.join(ROOT, "derived")            # s4_derived_data.zip/derived
S4RES = os.path.join(ROOT, "s4res")                 # s4_data_harness.zip/results
WORK = os.path.join(ROOT, "work", "v2")             # run outputs (v2: epoch chosen on validation score; not shipped)
WORK_SETS = os.path.join(ROOT, "work")              # intervened E1 sets (shared by all runs)
RES = os.path.join(ROOT, "results")                 # S5 results (shipped)
KEYS = os.path.join(ROOT, "keys")                   # S5 ledger signing key (never shipped)
SEED0 = 20261208
SEEDS = [SEED0 + k for k in range(5)]               # at least 5 seeds (prompt S5)
RATES = (0.1, 0.3, 0.5, 0.7, 0.9)
E1_AF = [("clear", "keep_event"), ("clear", "remove_event"), ("disable", "channel:silent"),
         ("disable", "channel:visible"), ("disable", "provider:silent"), ("disable", "event_types:silent"),
         ("file_delete", "unlogged"), ("file_delete", "logged"), ("timestomp", "-")]
E1_MISS = [(u, m) for u in ("cells", "event_types", "windows", "channels") for m in ("MCAR", "MAR", "MNAR")]
E2_SETTINGS = [("missing", u, m) for u in ("features", "groups") for m in ("MCAR", "MAR", "MNAR")] + \
              [("hiding", "tamper", ""), ("hiding", "drop", "")]
E3_SETTINGS = [("missing", u, m) for u in ("features", "groups") for m in ("MCAR", "MAR", "MNAR")] + \
              [("packing", "replace", ""), ("packing", "mask", ""), ("header", "tamper", "")]
ATTACK_OF = {"clear": "T1685.005", "disable": "T1685.001/T1685/T1690", "file_delete": "T1070.004",
             "timestomp": "T1070.006", "hiding": "T1014/T1055/T1055.012/T1564", "packing": "T1027.002/T1027",
             "header": "T1027", "missing": "nuisance"}


def sid(*parts):
    """Deterministic 32-bit seed from any parts (setting, rate, record ...)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))


def setting_name(s):
    return ":".join(str(x) for x in s if x != "")
