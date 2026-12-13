# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 reproduction of linear NOTEARS (Zheng et al.) from the authors' public code (xunzheng/notears,
notears/linear.py, function notears_linear, unchanged and without a time budget), inside the S5 Markov-blanket
classifier: nodes = evidence-group summaries (mean absolute value per group) and one node per class present at
least twice in the fit split, standardised; NOTEARS on the fit split (least-squares loss, lambda1 = 0.1 as in the
authors' example, weight threshold 0.3, max_iter 100, h_tol 1e-8, rho_max 1e16 = package defaults); then one
logistic regression per class on the raw features of the groups in that class's Markov blanket (class prior if the
blanket is empty), exactly as the S5 NOTEARS-MB baseline (whose discovery step was the S5 re-implementation with
lambda1 = 0.05, 10 dual steps and a 240-s budget). The procedure is deterministic (one run per setting).
Usage: python -I repro_notears.py <mod> [lambda1]"""
import os
import pickle
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

import numpy as np  # noqa: E402


def notears_mb_authors(d, S, lambda1=0.1, w_threshold=0.3):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from causalmal_tracex.models import baselines as B
    linear = K.use_notears()
    fit = S["fit"]
    V = np.nan_to_num(B.tabular(d, fit))
    gc = B.group_columns_tabular(d)
    G = np.column_stack([np.abs(V[:, c]).mean(1) for c in gc.values()])
    Yoh = d.Y[fit].astype(float) if d.multilabel else np.eye(len(d.classes))[d.Y[fit]]
    present = np.flatnonzero(Yoh.sum(0) >= 2)
    Z = StandardScaler().fit_transform(np.column_stack([G, Yoh[:, present]]))
    t = time.time()
    W = linear.notears_linear(Z, lambda1=lambda1, loss_type="l2", w_threshold=w_threshold)
    secs = time.time() - t
    ng = G.shape[1]
    gnames = list(gc)
    clfs, mbs = {}, {}
    for j, a in enumerate(present):
        mb = [i for i in B.markov_blanket(W, ng + j) if i < ng]
        mbs[int(a)] = [gnames[i] for i in mb]
        if not mb:
            continue
        cols = sorted(c for i in mb for c in gc[gnames[i]])
        sc = StandardScaler().fit(V[:, cols])
        y = Yoh[:, a].astype(int)
        clfs[int(a)] = (cols, sc, LogisticRegression(max_iter=500, C=1.0).fit(sc.transform(V[:, cols]), y))
    return {"W": W, "mb": mbs, "clfs": clfs, "prior": Yoh.mean(0), "seconds": secs, "present": present,
            "nodes": Z.shape[1], "n": Z.shape[0], "edges": int((W != 0).sum()), "is_dag": _is_dag(W)}


def _is_dag(W):
    """Kahn's algorithm on the thresholded graph (the package's utils.is_dag needs python-igraph)."""
    A = (np.abs(W) > 0).astype(int)
    indeg = A.sum(0)
    stack, seen = [i for i in range(len(A)) if indeg[i] == 0], 0
    while stack:
        i = stack.pop()
        seen += 1
        for j in np.flatnonzero(A[i]):
            indeg[j] -= 1
            if indeg[j] == 0:
                stack.append(j)
    return bool(seen == len(A))


def job(mod, lambda1=0.1):
    from causalmal_tracex.s5 import train as T5
    from causalmal_tracex.s5.datasets import load, splits
    import repro_vrex as RV
    t0 = time.time()
    d = load(mod)
    S = splits(d)
    nt = notears_mb_authors(d, S, lambda1=lambda1)
    name = "NOTEARS-authors-MB" if abs(lambda1 - 0.1) < 1e-12 else f"NOTEARS-authors-MB-l{lambda1:g}"
    out = {}
    for key, dv, idx in RV.eval_keys(d, S, mod):
        out[key] = T5.notears_proba(nt, d, dv, idx).astype(np.float32)
    out["timing"] = np.array([nt["seconds"], nt["seconds"], nt["seconds"], time.time() - t0])
    pdir = os.path.join(K.WORK, "preds", mod)
    os.makedirs(pdir, exist_ok=True)
    np.savez_compressed(os.path.join(pdir, f"{name}_s{K.SEED0}.npz"), **out)
    gpath = os.path.join(K.WORK, "graphs", f"{mod}_{name}.pkl")
    os.makedirs(os.path.dirname(gpath), exist_ok=True)
    with open(gpath, "wb") as fh:
        pickle.dump({k: nt[k] for k in ("W", "mb", "seconds", "present", "nodes", "n", "edges")}, fh)
    nmb = sum(1 for v in nt["mb"].values() if v)
    K.say(f"{mod} {name}: nodes {nt['nodes']}, n {nt['n']}, edges {nt['edges']}, classes with non-empty blanket "
          f"{nmb}/{len(nt['mb'])}, NOTEARS {nt['seconds']:.1f}s, total {time.time() - t0:.1f}s")
    K.jdump({"mod": mod, "model": name, "lambda1": lambda1, "nodes": nt["nodes"], "n": nt["n"], "edges": nt["edges"],
             "is_dag": nt["is_dag"],
             "nonempty_blankets": nmb, "classes": len(nt["mb"]), "notears_seconds": nt["seconds"],
             "total_seconds": time.time() - t0, "blankets": nt["mb"]},
            os.path.join(K.WORK, "graphs", f"{mod}_{name}.json"))


if __name__ == "__main__":
    import torch
    torch.set_num_threads(1)
    job(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.1)
