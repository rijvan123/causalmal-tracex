# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 version check of the MOTIF LightGBM benchmark: the same unchanged benchmarks/lgbm.py and feature files, run in
a separate environment with LightGBM 2.3.1 (the minimum the MOTIF requirements name), to test whether the LightGBM
version explains the gap between the measured and the reported accuracy. Same observer wrapper as
repro_motif_lgbm.py (accuracy_score wrapped to keep each fold's labels and predictions).
Usage: <venv with lightgbm 2.3.1>/bin/python -I repro_motif_lgbm_oldlgb.py <out.json>"""
import json, os, runpy, sys, time, types
import numpy as np
import sklearn.metrics
from sklearn.metrics import f1_score
PUB = "/home/user/s6/pubcode"
DATA = "/home/user/s6/pubdata/motif"
lief = types.ModuleType("lief"); lief.__version__ = "0.9.0"; sys.modules["lief"] = lief
sys.path.insert(0, os.path.join(PUB, "elastic_ember"))
folds = []
orig = sklearn.metrics.accuracy_score
def observed(y_true, y_pred, *a, **kw):
    acc = orig(y_true, y_pred, *a, **kw)
    folds.append({"fold": len(folds) + 1, "accuracy": float(acc), "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))})
    print(time.strftime("%H:%M:%S"), folds[-1], flush=True)
    return acc
sklearn.metrics.accuracy_score = observed
script = os.path.join(PUB, "boozallen_MOTIF", "benchmarks", "lgbm.py")
t0 = time.time()
sys.argv = [script, DATA + os.sep]
runpy.run_path(script, run_name="__main__")
import lightgbm
acc = np.array([f["accuracy"] for f in folds]); mf = np.array([f["macro_f1"] for f in folds])
json.dump({"lightgbm": lightgbm.__version__, "numpy": np.__version__, "folds": folds, "accuracy_mean": float(acc.mean()),
           "accuracy_sd": float(acc.std(ddof=1)), "macro_f1_mean": float(mf.mean()), "macro_f1_sd": float(mf.std(ddof=1)),
           "seconds": time.time() - t0, "source": "measured"}, open(sys.argv[0] if False else os.environ["OUT_JSON"], "w"), indent=1)
