# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6: the published MOTIF LightGBM baseline (boozallen/MOTIF, benchmarks/lgbm.py) from its public code.

official : runs benchmarks/lgbm.py unchanged on MOTIF's own EMBER v2 vectors (dataset/X_train.dat and y_train.dat
           at commit 68525d48, SHA-256 equal to the S4 provenance log): families with more than one sample, 5-fold
           stratified cross-validation (random_state 42), LightGBM defaults with objective multiclass. The wrapper
           only observes: sklearn.metrics.accuracy_score is wrapped so that each fold's labels and predictions are
           kept and macro-F1 can be computed beside the script's accuracy.
temporal : the same LightGBM configuration (lgb.train with {'application': 'multiclass', 'num_class', 'verbose': 0},
           labels re-mapped to the classes present in training, as in the script) trained on the E3 fit split
           and evaluated on the S5 E3 temporal protocol (raw EMBER vectors, 73 classes, keys fit/val/cal/test and
           the rate-0.5 intervened sets). LightGBM with these settings is deterministic (one run).
Never touches MOTIF.7z (the disarmed binaries); only the feature files are read.
Usage: python -I repro_motif_lgbm.py official|temporal"""
import os
import runpy
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

import numpy as np  # noqa: E402

MOTIF_DATA = os.path.join(K.PUBDATA, "motif")
EXPECTED = {"X_train.dat": "6a59fa94efed41876a64ced86441f4d328cff2f1e32a409199c570d81376b12d",
            "y_train.dat": "cf75cd772c7acef1be8413295619f345e74fd7ef8d775f2975938916e236496c"}
OUT = os.path.join(K.RES, "reproductions", "motif_lightgbm")


def check_files():
    got = {f: K.sha256(os.path.join(MOTIF_DATA, f)) for f in EXPECTED}
    assert got == EXPECTED, got
    return got


def official():
    import sklearn.metrics
    from sklearn.metrics import f1_score
    check_files()
    K.use_ember()
    folds = []
    orig = sklearn.metrics.accuracy_score

    def observed_accuracy(y_true, y_pred, *a, **kw):
        acc = orig(y_true, y_pred, *a, **kw)
        folds.append({"fold": len(folds) + 1, "n_test": int(len(y_true)), "accuracy": float(acc),
                      "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                      "macro_f1_present": float(f1_score(y_true, y_pred, labels=np.unique(y_true), average="macro",
                                                         zero_division=0))})
        K.say(f"fold {len(folds)}: accuracy {acc:.4f}, macro-F1 {folds[-1]['macro_f1']:.4f}")
        return acc
    sklearn.metrics.accuracy_score = observed_accuracy
    script = os.path.join(K.repo_dir("MOTIF"), "benchmarks", "lgbm.py")
    t0 = time.time()
    argv = sys.argv
    sys.argv = [script, MOTIF_DATA + os.sep]
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = argv
        sklearn.metrics.accuracy_score = orig
    acc = np.array([f["accuracy"] for f in folds])
    mf1 = np.array([f["macro_f1"] for f in folds])
    res = {"protocol": "MOTIF benchmarks/lgbm.py: families with > 1 sample, 5-fold stratified CV (random_state 42)",
           "script_sha256": K.sha256(script), "folds": folds, "accuracy_mean": float(acc.mean()),
           "accuracy_sd": float(acc.std(ddof=1)), "macro_f1_mean": float(mf1.mean()), "macro_f1_sd": float(mf1.std(ddof=1)),
           "seconds": time.time() - t0, "lightgbm": __import__("lightgbm").__version__, "source": "measured"}
    K.jdump(res, os.path.join(OUT, "motif_lgbm_official_protocol.json"))
    K.say(f"official protocol: accuracy {res['accuracy_mean']:.4f} (SD {res['accuracy_sd']:.4f}), macro-F1 "
          f"{res['macro_f1_mean']:.4f}, {res['seconds']:.0f}s")


def temporal():
    import lightgbm as lgb
    from causalmal_tracex.s5.datasets import load, splits
    import repro_vrex as RV
    t0 = time.time()
    d = load("E3")
    S = splits(d)
    fit = S["fit"]
    y = d.Y[fit]
    present = np.unique(y)
    remap = {c: k for k, c in enumerate(present)}
    params = {"application": "multiclass", "num_class": len(present), "verbose": 0}       # as in benchmarks/lgbm.py
    clf = lgb.train(params, lgb.Dataset(np.asarray(d.X[fit], np.float32), np.array([remap[c] for c in y], np.float32)))
    fit_s = time.time() - t0
    out = {}
    for key, dv, idx in RV.eval_keys(d, S, "E3"):
        P = np.zeros((len(idx), len(d.classes)), np.float32)
        P[:, present] = clf.predict(np.asarray(dv.X[idx], np.float32))
        out[key] = P
    out["timing"] = np.array([fit_s, np.nan, fit_s, time.time() - t0])
    pdir = os.path.join(K.WORK, "preds", "E3")
    os.makedirs(pdir, exist_ok=True)
    np.savez_compressed(os.path.join(pdir, f"LightGBM-MOTIF_s{K.SEED0}.npz"), **out)
    K.say(f"E3 LightGBM (MOTIF configuration) on the temporal protocol: {len(present)} training classes, fit {fit_s:.0f}s")


if __name__ == "__main__":
    {"official": official, "temporal": temporal}[sys.argv[1]]()
