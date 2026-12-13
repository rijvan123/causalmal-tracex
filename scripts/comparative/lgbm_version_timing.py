# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 diagnostic for the MOTIF LightGBM version check: fold 1 of the authors' protocol (families with > 1 sample,
StratifiedKFold(shuffle=True, random_state=42)), the authors' parameters, a given number of boosting rounds, one
thread; prints seconds per round and fold-1 accuracy after those rounds. Usage: python -I lgbm_version_timing.py <rounds>"""
import json, os, sys, time, types
from collections import Counter
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
DATA = "/home/user/s6/pubdata/motif"
X = np.memmap(os.path.join(DATA, "X_train.dat"), dtype=np.float32, mode="r").reshape(-1, 2381)
y = np.memmap(os.path.join(DATA, "y_train.dat"), dtype=np.float32, mode="r")
cnt = Counter(y)
keep = sorted(l for l, c in cnt.items() if c > 1)
idx = [i for i, l in enumerate(y) if l in set(keep)]
Xk, yk = np.asarray(X[idx]), np.asarray(y[idx])
lm = dict(zip(keep, np.arange(len(keep), dtype=np.float32)))
yk = np.array([lm[l] for l in yk])
tr, te = next(StratifiedKFold(random_state=42, shuffle=True).split(Xk, yk))
rounds = int(sys.argv[1])
params = {"application": "multiclass", "num_class": len(keep), "verbose": 0, "num_threads": 1}
t0 = time.time()
clf = lgb.train(params, lgb.Dataset(Xk[tr], yk[tr]), num_boost_round=rounds)
sec = time.time() - t0
acc = float((np.argmax(clf.predict(Xk[te]), axis=1) == yk[te]).mean())
raw = clf.predict(Xk[te], raw_score=True)
print(json.dumps({"lightgbm": lgb.__version__, "rounds": rounds, "seconds": round(sec, 1), "s_per_round": round(sec / rounds, 2),
                  "fold1_acc": round(acc, 4), "n_train": int(len(tr)), "n_test": int(len(te)), "classes": len(keep),
                  "raw_score_absmax": float(np.abs(raw).max())}), flush=True)
