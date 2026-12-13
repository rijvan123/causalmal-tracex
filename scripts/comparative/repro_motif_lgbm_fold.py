# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 MOTIF LightGBM version check, one fold per process: runs the unchanged MOTIF benchmarks/lgbm.py (runpy) in the
environment of the calling interpreter, with StratifiedKFold wrapped so that split() yields only fold <k> of the
authors' own split (same random_state 42 and shuffle, so the indices equal those of a full run), and
sklearn.metrics.accuracy_score wrapped only to keep the fold's labels and predictions (macro-F1 beside accuracy).
After the fold, the largest absolute raw score of the fold's model on its test files is recorded (a check for
diverging leaf values). Usage: <python with LightGBM X>/bin/python -I repro_motif_lgbm_fold.py <k 1-5> <out.json>"""
import hashlib
import json
import os
import runpy
import sys
import time
import types

import numpy as np
import sklearn.metrics
import sklearn.model_selection
from sklearn.metrics import f1_score

PUB = "/home/user/s6/pubcode"
DATA = "/home/user/s6/pubdata/motif"
SCRIPT = os.path.join(PUB, "boozallen_MOTIF", "benchmarks", "lgbm.py")
SCRIPT_SHA = "006e6b185046bf6b0ca9ea1508ee4a8e5a2b954b86aabca241900f21b69aaeed"
K, OUT = int(sys.argv[1]), sys.argv[2]
assert hashlib.sha256(open(SCRIPT, "rb").read()).hexdigest() == SCRIPT_SHA, "MOTIF script changed"
lief = types.ModuleType("lief")
lief.__version__ = "0.9.0"                       # EMBER imports LIEF for PE parsing; stored vectors only are read here
sys.modules["lief"] = lief
sys.path.insert(0, os.path.join(PUB, "elastic_ember"))

_SKF = sklearn.model_selection.StratifiedKFold


class OneFold(_SKF):
    def split(self, X, y=None, groups=None):
        for i, (tr, te) in enumerate(super().split(X, y, groups)):
            if i + 1 == K:
                yield tr, te


sklearn.model_selection.StratifiedKFold = OneFold
rec = {}
_acc = sklearn.metrics.accuracy_score


def observed(y_true, y_pred, *a, **kw):
    acc = _acc(y_true, y_pred, *a, **kw)
    rec.update(accuracy=float(acc), macro_f1=float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
               n_test=int(len(y_true)))
    return acc


sklearn.metrics.accuracy_score = observed
t0 = time.time()
sys.argv = [SCRIPT, DATA + os.sep]
g = runpy.run_path(SCRIPT, run_name="__main__")
import lightgbm  # noqa: E402

raw = g["clf"].predict(g["X_test"], raw_score=True)
rec.update(fold=K, lightgbm=lightgbm.__version__, numpy=np.__version__, seconds=round(time.time() - t0, 1),
           num_trees=int(g["clf"].num_trees()), raw_score_absmax=float(np.abs(raw).max()),
           num_threads=os.environ.get("OMP_NUM_THREADS", "default"), script_sha256=SCRIPT_SHA, source="measured")
json.dump(rec, open(OUT, "w"), indent=1)
print(json.dumps(rec), flush=True)
