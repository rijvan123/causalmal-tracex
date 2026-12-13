# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 reproductions on the semi-synthetic causal-attribution protocol (P3, 403 eligible test records with injected
causes), from public code:

* DiCE (interpretml/DiCE, tag v0.12, imported from the git clone): same settings as S5 (random method, 4
  counterfactuals, sample size 300, desired class 'opposite', 30-s limit per record, only original features vary,
  cited groups = groups changed most often) on the same R0 MLP; S5 ran 100 records x 2 seeds (CPU trim, S5 D5),
  S6 runs all 403 eligible records for every seed listed.
* TARNet (AliciaCurth/CATENets, PyTorch TARNet with the package defaults: 3 x 200 representation layers, 2 x 100
  outcome layers, ELU, batch norm, Adam lr 1e-4, weight decay 1e-4, batch 100, 30% validation split, early stopping
  with patience 10 and at least 200 iterations, binary outcome): treatment = activity of one evidence group above
  its training median, covariates = the other columns standardised on the fit split (the S5 TARNet protocol);
  groups ranked by the estimated individual effect on the record's label.

Rank metrics (hit@1, precision@3, hit@3) are computed exactly as in S5 (causalmal_tracex.s5.p3.rank_metrics).
Usage: python -I repro_p3.py dice|tarnet [workers] [seeds...]"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

N_DICE = 24          # parts per seed (about 17 records each)
N_TAR = 6            # label parts per seed
OUT = os.path.join(K.WORK, "p3")


def _p3():
    from causalmal_tracex.s5 import p3 as P
    return P


def _mlp(d, fit, seed):
    """The S5 R0 MLP (one against the rest, sklearn) refitted on the semi-synthetic fit split and cached in S6."""
    import pickle
    from causalmal_tracex.models import baselines as B
    f = os.path.join(OUT, f"mlp_s{seed}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    V = B.with_indicators(B.tabular(d, fit))
    mlp = B.OneVsRest(B.r0_models(seed)["MLP"]).fit(V, d.Y[fit])
    mlp.make = None
    os.makedirs(OUT, exist_ok=True)
    pickle.dump(mlp, open(f + ".tmp", "wb"))
    os.replace(f + ".tmp", f)
    return mlp


def _save(rows, part, seed, t0, extra=None):
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"p3_{part}_s{seed}.csv.gz"), index=False)
    info = {"part": part, "seed": seed, "rows": len(rows), "seconds": time.time() - t0, **(extra or {})}
    K.jdump(info, os.path.join(OUT, f"p3_{part}_s{seed}.json"))
    K.say(f"P3 {part} s{seed}: {len(rows)} rows, {time.time() - t0:.0f}s")
    return info


def job_dice(seed, k):
    dice_ml = K.use_dice()                                    # the clone's dice_ml (asserted by path)
    from causalmal_tracex.models import baselines as B
    P = _p3()
    t0 = time.time()
    d = P.ss_data()
    fit, _, _ = P._splits(d)
    gt = d.meta
    elig = P.eligible(d)
    part = np.array_split(elig, N_DICE)[k]
    mlp = _mlp(d, fit, seed)
    rows = []
    for a in sorted(set(d.classes.index(gt.parent[i]) for i in part)):
        ia = np.array([i for i in part if d.classes.index(gt.parent[i]) == a])
        cg = B.dice_groups(d, mlp, fit, ia, a, k=12, seed=seed, time_limit=30)
        for i, rk in zip(ia, cg):
            none = [g for g in rk if g.startswith("none")]
            rk = [g for g in rk if not g.startswith("none")]
            rows.append(P._row(seed, gt, i, "DiCE (public code)", rk, gt.true_cause_groups[i].split(";"),
                               dice_found=bool(rk), dice_status=none[0] if none else "found"))
    return _save(rows, f"dicegit{k}", seed, t0, {"records": int(len(part)), "dice_ml": dice_ml.__file__})


def tarnet_ite_catenets(d, fit, ia, g, a, gc, Vfit, seed):
    import torch
    from sklearn.preprocessing import StandardScaler
    from causalmal_tracex.models import baselines as B
    from causalmal_tracex.s5.common import sid
    TARNet = K.use_catenets()
    s = sid("S6-TARNet", seed, a, g) % (2 ** 31)
    np.random.seed(s)
    torch.manual_seed(s)
    cols = gc[g]
    act = np.abs(Vfit[:, cols]).mean(1)
    T = (act > np.median(act)).astype(np.float32)
    sc = StandardScaler().fit(np.delete(Vfit, cols, axis=1))
    X = sc.transform(np.delete(Vfit, cols, axis=1)).astype(np.float32)
    y = d.Y[fit, a].astype(np.float32)
    if T.min() == T.max():
        return np.zeros(len(ia)), {"skipped": "constant treatment"}
    net = TARNet(X.shape[1], binary_y=True, seed=s)
    t0 = time.time()
    net.fit(X, y, T)
    Vq = np.nan_to_num(B.tabular(d, ia))
    with torch.no_grad():
        ite = net.predict(sc.transform(np.delete(Vq, cols, axis=1)).astype(np.float32)).cpu().numpy().reshape(-1)
    return ite, {"fit_s": time.time() - t0}


def job_tarnet(seed, k):
    import torch
    torch.set_num_threads(1)
    from causalmal_tracex.models import baselines as B
    P = _p3()
    t0 = time.time()
    d = P.ss_data()
    fit, _, _ = P._splits(d)
    gt = d.meta
    elig = P.eligible(d)
    G = list(d.node_groups.keys())
    labels = sorted(set(d.classes.index(gt.parent[i]) for i in elig))
    labels = list(np.array_split(np.array(labels), N_TAR)[k])
    Vfit = np.nan_to_num(B.tabular(d, fit))
    gc = B.group_columns_tabular(d)
    rows, fits = [], []
    for a in labels:
        ia = np.array([i for i in elig if d.classes.index(gt.parent[i]) == a])
        if d.Y[fit, a].sum() < 2:
            continue
        eff = {}
        for g in G:
            eff[g], info = tarnet_ite_catenets(d, fit, ia, g, int(a), gc, Vfit, seed)
            fits.append({"label": int(a), "group": g, **info})
        for r, i in enumerate(ia):
            rk = sorted(G, key=lambda g: -eff[g][r])
            rows.append(P._row(seed, gt, i, "TARNet (public code)", rk, gt.true_cause_groups[i].split(";")))
    return _save(rows, f"tarnetgit{k}", seed, t0, {"labels": [int(x) for x in labels], "fits": fits})


def _done(part, seed):
    return os.path.exists(os.path.join(OUT, f"p3_{part}_s{seed}.json"))


def _run(args):
    kind, seed, k = args
    try:
        if kind == "dice":
            return job_dice(seed, k)
        return job_tarnet(seed, k)
    except Exception as exc:                                         # noqa: BLE001 - logged, job left undone
        import traceback
        K.say(f"FAILED {kind} s{seed} part {k}: {exc!r}\n{traceback.format_exc()}")
        return None


if __name__ == "__main__":
    import multiprocessing as mp
    kind = sys.argv[1]
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    seeds = [int(s) for s in sys.argv[3:]] or K.SEEDS
    n = N_DICE if kind == "dice" else N_TAR
    tag = "dicegit" if kind == "dice" else "tarnetgit"
    jobs = [(kind, s, k) for s in seeds for k in range(n) if not _done(f"{tag}{k}", s)]
    K.say(f"{kind}: {len(jobs)} jobs, {workers} workers")
    if kind == "dice":
        _mlp_d = None
        P = _p3()
        d = P.ss_data()
        fit, _, _ = P._splits(d)
        for s in seeds:                                               # fit the MLPs once, before the pool
            _mlp(d, fit, s)
        K.say("MLPs ready")
    with mp.get_context("fork").Pool(workers, maxtasksperchild=4) as pool:
        for r in pool.imap_unordered(_run, jobs):
            pass
    K.say(f"{kind}: finished")
