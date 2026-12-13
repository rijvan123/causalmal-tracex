# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Intervention-leakage check (prediction P6): an artefact-only LightGBM classifier, group-aware 5-fold
cross-validation, out-of-fold ROC-AUC with a DeLong 95% interval. Supported if the interval lies in [0.45, 0.55];
otherwise the generator is revised and the check re-run."""
import lightgbm as lgb
import numpy as np
from scipy.stats import norm
from sklearn.model_selection import StratifiedGroupKFold

LGB_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4)


def _midrank(x):
    order = np.argsort(x, kind="mergesort")
    z = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong_auc_ci(y, s, level=0.95):
    """AUC and its DeLong confidence interval (Sun and Xu fast algorithm, one model)."""
    y = np.asarray(y).astype(bool)
    pos, neg = s[y], s[~y]
    m, n = len(pos), len(neg)
    if m < 2 or n < 2:
        return float("nan"), float("nan"), float("nan")
    tx, ty, tz = _midrank(pos), _midrank(neg), _midrank(np.concatenate([pos, neg]))
    auc = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    var = np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n
    h = norm.ppf(0.5 + level / 2) * np.sqrt(var)
    return float(auc), float(auc - h), float(auc + h)


def artefact_only_auc(F, y, groups, seed=0, folds=5):
    """Out-of-fold scores of the artefact-only model and the AUC with DeLong CI."""
    y = np.asarray(y).astype(int)
    oof = np.zeros(len(y))
    k = min(folds, int(np.bincount(y).min())) if len(np.unique(y)) > 1 else 0
    if k < 2:
        return {"auc": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": len(y), "pos": int(y.sum())}
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    for tr, te in cv.split(F, y, groups):
        clf = lgb.LGBMClassifier(random_state=seed, **LGB_PARAMS)
        clf.fit(F[tr], y[tr])
        p = np.clip(clf.predict_proba(F[te])[:, 1], 1e-6, 1 - 1e-6)
        pi = np.clip(y[tr].mean(), 1e-6, 1 - 1e-6)
        oof[te] = np.log(p / (1 - p)) - np.log(pi / (1 - pi))               # remove the fold's training prior so
                                                                             # base-rate shifts between group folds
                                                                             # cannot rank folds (pooled-CV bias)
    auc, lo, hi = delong_auc_ci(y, oof)
    return {"auc": auc, "lo": lo, "hi": hi, "n": int(len(y)), "pos": int(y.sum()),
            "supported": bool(lo >= 0.45 and hi <= 0.55)}
