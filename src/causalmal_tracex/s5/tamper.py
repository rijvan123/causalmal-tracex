# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Gap and tamper detection per anti-forensic technique (Fig. 9a): intervened copies (rate 0.5, all variants of a
family, only records the intervention changed) against the clean copies of the same test records. Scores: the
mechanism negative log-likelihood of the causal model (equivalently 1 - p_OOD of the gate; one model per seed) and,
for E1, the S4 recording-flag count (gap and tamper flags summed over windows) as a rule-based reference. ROC-AUC
with DeLong 95% CI per seed; curves for seed 20261208. Every value is 'measured'."""
import os

import numpy as np
import pandas as pd

from causalmal_tracex.s5 import metrics as MT
from causalmal_tracex.s5.common import RES, SEED0, SEEDS, WORK
from causalmal_tracex.s5.datasets import family_of, intervened, load, set_index, set_names, splits
from causalmal_tracex.s5.train import pdir

FLAG_COLS = list(range(61, 68))                                                     # 7 E1 gap/tamper flags


def changed(Xa, Xb, La=None, Lb=None):
    if Xa.ndim == 3:
        out = np.zeros(len(Xa), bool)
        for i in range(len(Xa)):
            a, b = np.nan_to_num(Xa[i]), np.nan_to_num(Xb[i])
            out[i] = (La[i] != Lb[i]) or not np.allclose(a, b, atol=1e-6)
        return out
    return ~np.all(np.isclose(np.nan_to_num(Xa), np.nan_to_num(Xb), atol=1e-6), axis=1) | \
        (np.isnan(Xa) != np.isnan(Xb)).any(1)


def roc_curve(y, s):
    o = np.argsort(-s, kind="stable")
    y = y[o]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    return np.r_[0, fp / max(fp[-1], 1)], np.r_[0, tp / max(tp[-1], 1)]


def run():
    rows, curves = [], []
    for mod in ("E1", "E2", "E3"):
        d = load(mod)
        S = splits(d)
        te = S["test"]
        idx = set_index(mod)
        pos_in_test = np.searchsorted(te, idx)
        X0 = np.asarray(d.X[idx]) if mod != "E1" else None
        fams = {}
        for n in set_names(mod):
            if n.endswith("@0.5") and family_of(n) != "nuisance":
                fams.setdefault(n.split(":")[0], []).append(n)
        chg = {}
        for f, names in fams.items():
            for n in names:
                X1, L1 = intervened(mod, n)
                if mod == "E1":
                    if "clean" not in chg:
                        chg["clean"] = intervened(mod, "clean@0")                 # same records, same order
                    Xc, Lc = chg["clean"]
                    chg[n] = changed(X1, Xc, L1, Lc)
                    flags1 = np.nansum(np.nan_to_num(X1[:, :, FLAG_COLS]), axis=(1, 2))
                    flags0 = np.nansum(np.nan_to_num(Xc[:, :, FLAG_COLS]), axis=(1, 2))
                    chg[n + "|flags"] = (flags0, flags1)
                else:
                    chg[n] = changed(np.asarray(X1, np.float64), np.asarray(X0, np.float64))
        for s in SEEDS:
            z = np.load(os.path.join(pdir(mod), f"cmt_s{s}.npz"))
            clean = z["nll:test"][pos_in_test]
            for f, names in fams.items():
                pos_s, neg_s, pf, nf = [], [], [], []
                for n in names:
                    c = chg[n]
                    pos_s.append(z["nll:set:" + n][c])
                    neg_s.append(clean[c])
                    if mod == "E1":
                        f0, f1 = chg[n + "|flags"]
                        pf.append(f1[c])
                        nf.append(f0[c])
                ps, ns = np.concatenate(pos_s), np.concatenate(neg_s)
                if len(ps) < 2:
                    continue
                y = np.r_[np.ones(len(ps)), np.zeros(len(ns))]
                for det, sc in (("mechanism NLL (CausalMal-TraceX)", np.r_[ps, ns]),) + \
                        ((("recording flags (rule)", np.r_[np.concatenate(pf), np.concatenate(nf)]),) if mod == "E1" else ()):
                    dl = MT.delong(y, sc)
                    rows.append({"modality": mod, "family": f, "attack_v20_1": __import__("causalmal_tracex.s5.common",
                                 fromlist=["ATTACK_OF"]).ATTACK_OF.get(f, ""), "detector": det, "seed": s,
                                 "n_intervened": int(len(ps)), "n_clean": int(len(ns)), "auc": dl["auc"], "lo": dl["lo"],
                                 "hi": dl["hi"], "source": "measured"})
                    if s == SEED0:
                        fx, ty = roc_curve(y, sc)
                        keep = np.unique(np.linspace(0, len(fx) - 1, min(len(fx), 400)).astype(int))
                        for a_, b_ in zip(fx[keep], ty[keep]):
                            curves.append({"modality": mod, "family": f, "detector": det, "fpr": a_, "tpr": b_})
    out = os.path.join(RES, "verification")
    os.makedirs(out, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "tamper_detection_auc_by_seed.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(out, "tamper_detection_roc_seed20261208.csv"), index=False)
    summ = df.groupby(["modality", "family", "attack_v20_1", "detector"]).agg(
        auc_mean=("auc", "mean"), auc_sd=("auc", "std"), lo_min=("lo", "min"), hi_max=("hi", "max"),
        n_intervened=("n_intervened", "first"), seeds=("seed", "nunique")).reset_index()
    summ["source"] = "measured"
    summ.to_csv(os.path.join(out, "tamper_detection_summary.csv"), index=False)
    return summ
