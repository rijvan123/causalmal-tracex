# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5 analysis of attribution results: metrics with 95% CIs (group-aware cluster bootstrap, 2,000 resamples for the
primary macro-F1 comparisons, seed-averaged over 5 seeds), per period (AUT), cross-source, every intervened set,
base-rate streams, and the paired tests of P1 and P2. Every value written here is 'measured'."""
import json
import os

import numpy as np
import pandas as pd

from causalmal_tracex.models.cmt import tune_thresholds
from causalmal_tracex.s5 import metrics as MT
from causalmal_tracex.s5.common import RES, S4RES, SEEDS, WORK, jdump, say
from causalmal_tracex.s5.datasets import PERIODS, d3, family_of, load, periods, set_index, set_names, splits

R0 = ["LightGBM", "XGBoost", "LogReg", "MLP", "deep0"]
R2 = ["VREx", "NOTEARS-MB"]
CMT = ["cmt", "cmt_noinv", "cmt_nocf"]
ALL = CMT + R0 + R2 + ["TorchMLP"]
LABEL = {"cmt": "CausalMal-TraceX", "cmt_noinv": "CausalMal-TraceX, lambda_inv = 0", "cmt_nocf": "CausalMal-TraceX, lambda_cf = 0",
         "LightGBM": "LightGBM (R0)", "XGBoost": "XGBoost (R0)", "LogReg": "Logistic regression (R0)", "MLP": "MLP (R0)",
         "deep0": {"E1": "Transformer (R0)", "E2": "MLP head (R0)", "E3": "MLP head (R0)"},
         "VREx": "V-REx (R2)", "NOTEARS-MB": "NOTEARS Markov blanket (R2)", "TorchMLP": "Torch MLP (R0, IG host)"}
TIER = {"cmt": "CausalMal-TraceX", "cmt_noinv": "Ablation", "cmt_nocf": "Ablation", "LightGBM": "R0", "XGBoost": "R0",
        "LogReg": "R0", "MLP": "R0", "deep0": "R0", "VREx": "R2", "NOTEARS-MB": "R2", "TorchMLP": "R0"}


def label(model, mod):
    v = LABEL[model]
    return v[mod] if isinstance(v, dict) else v


def adir(*p):
    q = os.path.join(RES, *p)
    os.makedirs(q, exist_ok=True)
    return q


class Preds:
    """Stored predictions of every model and seed for one modality (+ E1 thresholds tuned on validation)."""

    def __init__(self, mod, models=ALL, seeds=SEEDS):
        self.mod = mod
        self.d = load(mod)
        self.S = splits(self.d)
        self.z, self.tau = {}, {}
        for m in models:
            for s in seeds:
                p = os.path.join(WORK, "preds", mod, f"{m}_s{s}.npz")
                if not os.path.exists(p):
                    continue
                z = dict(np.load(p))
                self.z[(m, s)] = z
                if mod == "E1":
                    self.tau[(m, s)] = z["tau"] if "tau" in z else tune_thresholds(z["val"], self.d.Y[self.S["validation"]])
        self.seeds_of = {m: [s for s in seeds if (m, s) in self.z] for m in models}
        self.models = [m for m in models if len(self.seeds_of[m]) >= 2]           # E1 ablations: 3 seeds (CPU budget)
        self.seeds = seeds

    def get(self, m, s, key):
        return self.z[(m, s)][key].astype(np.float32)


def eval_sets(mod, d, S):
    """(name, record index into d or None, Y, groups, key) of every evaluated set."""
    per = periods(d)
    out = [("ID (calibration split)", S["calibration"], "cal"), ("Temporal test (all periods)", S["test"], "test")]
    te = S["test"]
    for p in PERIODS[mod]:
        out.append((f"period {p}", te[per[te] == p], ("test", per[te] == p)))
    return out


def metrics_for(pr, m, key, idx, Y, groups, W, mask=None):
    """Metric -> [n_seeds, R] for model m on one evaluated set."""
    res = {}
    for k, s in enumerate(pr.seeds_of[m]):
        P = pr.get(m, s, key)
        if mask is not None:
            P = P[mask]
        mt = MT.all_metrics(W, pr.mod, Y, P, tau=pr.tau.get((m, s)), C=len(pr.d.classes))
        for name, v in mt.items():
            if v is None:
                continue
            res.setdefault(name, []).append(v)
    return {k: np.vstack(v) for k, v in res.items()}


def summarise(vals):
    """[n_seeds, R+1] -> point (seed mean of row 0), CI of the seed mean over resamples, per-seed points."""
    point = np.nanmean(vals[:, 0])
    lo, hi = MT.ci(np.nanmean(vals[:, 1:], 0))
    return point, lo, hi, vals[:, 0]


def _model_part(args):
    """Rows and bootstrap store of one model on every evaluated set (the weights depend only on the set's groups,
    R and the seed, so every model and seed is scored on the same resamples)."""
    mod, m, R, seed = args
    pr = Preds(mod, models=[m])
    if m not in pr.models:
        return [], {}
    d, S = pr.d, pr.S
    rows, store = [], {}
    sets = eval_sets(mod, d, S)
    if mod == "E1":
        X3, L3, Y3, m3 = d3()
        sets.append(("Cross-source D3", None, "d3"))
    for name, idx, key in sets:
        if key == "d3":
            Y, groups, k_, mask = Y3, m3.record_id.to_numpy(), "d3", None
        elif isinstance(key, tuple):
            Y, groups, k_, mask = d.Y[idx], d.groups_id[idx], key[0], key[1]
        else:
            Y, groups, k_, mask = d.Y[idx], d.groups_id[idx], key, None
        W = MT.boot_weights(groups, R, seed)
        vals = metrics_for(pr, m, k_, idx, Y, groups, W, mask)
        store[(name, m)] = vals
        for met, v in vals.items():
            p, lo, hi, per_seed = summarise(v)
            rows.append({"modality": mod, "set": name, "model": m, "model_label": label(m, mod), "tier": TIER[m],
                         "metric": met, "value": p, "ci_lo": lo, "ci_hi": hi, "n_records": len(Y),
                         "n_seeds": len(pr.seeds_of[m]),
                         "seed_values": ";".join(f"{x:.4f}" for x in per_seed), "source": "measured"})
    # intervened sets: macro-F1 with CIs, same records for every model and seed
    idx = set_index(mod)
    Y, groups = d.Y[idx], d.groups_id[idx]
    W = MT.boot_weights(groups, R, seed)
    clean_pos = np.searchsorted(S["test"], idx)
    cl = []
    for s in pr.seeds_of[m]:
        P = pr.get(m, s, "test")[clean_pos]
        cl.append(_mf1(mod, W, Y, P, pr.tau.get((m, s))))
    store[("clean@set_index", m)] = {"macro_f1": np.vstack(cl)}
    p, lo, hi, ps = summarise(np.vstack(cl))
    rows.append({"modality": mod, "set": "clean (intervention records)", "model": m, "model_label": label(m, mod),
                 "tier": TIER[m], "metric": "macro_f1", "value": p, "ci_lo": lo, "ci_hi": hi, "n_records": len(Y),
                 "n_seeds": len(pr.seeds_of[m]), "seed_values": ";".join(f"{x:.4f}" for x in ps), "source": "measured"})
    for name in set_names(mod):
        key = "set:" + name
        if key not in pr.z[(m, pr.seeds_of[m][0])]:
            continue
        v = np.vstack([_mf1(mod, W, Y, pr.get(m, s, key), pr.tau.get((m, s))) for s in pr.seeds_of[m]])
        store[(name, m)] = {"macro_f1": v}
        p, lo, hi, ps = summarise(v)
        rows.append({"modality": mod, "set": name, "family": family_of(name), "rate": float(name.split("@")[1]),
                     "model": m, "model_label": label(m, mod), "tier": TIER[m], "metric": "macro_f1", "value": p,
                     "ci_lo": lo, "ci_hi": hi, "n_records": len(Y), "n_seeds": len(pr.seeds_of[m]),
                     "seed_values": ";".join(f"{x:.4f}" for x in ps), "source": "measured"})
    return rows, store


def attribution_tables(mod, R=1000, seed=20261208, log=say, workers=None):
    """Main attribution metrics with CIs for every model on ID, temporal (all + per period), D3 (E1), and every
    intervened set (macro-F1 only, CIs from the same bootstrap). Models run in parallel processes."""
    import multiprocessing as mp
    models = Preds(mod).models
    workers = workers or int(os.environ.get("ATTR_WORKERS", "1"))
    args = [(mod, m, R, seed) for m in models]
    if workers > 1:
        with mp.get_context("fork").Pool(workers) as pool:
            parts = pool.map(_model_part, args, chunksize=1)
    else:
        parts = [_model_part(a) for a in args]
    rows, store = [], {}
    for (r, st), m in zip(parts, models):
        rows += r
        store.update(st)
        log(f"{mod} {m} done")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(adir("attribution"), f"{mod}_attribution_metrics.csv"), index=False)
    np.savez_compressed(os.path.join(WORK, f"boot_{mod}.npz"),
                        **{f"{a}||{b}||{k}": v for (a, b), dd in store.items() for k, v in dd.items()})
    return df, store


def _mf1(mod, W, Y, P, tau):
    if mod == "E1":
        Yhat = (P >= tau[None, :]).astype(np.int8)
        return MT.macro_f1_ml(W, Y, Yhat)[0]
    return MT.macro_f1_mc(W, Y, P.argmax(1), P.shape[1])[0]
