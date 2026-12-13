# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Combine the one-fold LightGBM 2.3.1 runs of the MOTIF script (repro_motif_lgbm_fold.py) into the same summary
format as the LightGBM 4.7.0 run (mean and SD over the folds that finished; the number of folds is recorded).
Usage: python -I motif_lgbm_combine.py <folds_dir> <out.json>"""
import glob
import json
import os
import sys

import numpy as np

fd, out = sys.argv[1:3]
folds = sorted((json.load(open(f)) for f in glob.glob(os.path.join(fd, "fold*.json"))), key=lambda r: r["fold"])
if not folds:
    sys.exit("no finished fold")
acc = np.array([f["accuracy"] for f in folds])
mf = np.array([f["macro_f1"] for f in folds])
res = {"protocol": "MOTIF benchmarks/lgbm.py unchanged: families with > 1 sample, 5-fold stratified CV (random_state 42); "
                   "one process per fold (StratifiedKFold wrapped to yield only that fold, same indices)",
       "lightgbm": folds[0]["lightgbm"], "numpy": folds[0]["numpy"], "folds": folds, "n_folds_finished": len(folds),
       "accuracy_mean": float(acc.mean()), "accuracy_sd": float(acc.std(ddof=1)) if len(acc) > 1 else None,
       "macro_f1_mean": float(mf.mean()), "macro_f1_sd": float(mf.std(ddof=1)) if len(mf) > 1 else None,
       "raw_score_absmax_max": float(max(f["raw_score_absmax"] for f in folds)),
       "seconds_max_fold": float(max(f["seconds"] for f in folds)), "script_sha256": folds[0]["script_sha256"],
       "source": "measured"}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k != "folds"}, indent=1))
