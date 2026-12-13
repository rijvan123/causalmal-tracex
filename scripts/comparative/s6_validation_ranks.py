# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Validation macro-F1 of the public-code reproductions, computed exactly as the S5 baseline selection
(causalmal_tracex.s5.tests.val_f1: seed mean, E1 thresholds tuned on validation), placed beside the S5 selection
table. Shows where each reproduction would rank among the R0-R2 baselines; the S5 selection itself is locked
(S5 D4) and is not changed. Usage: python -I s6_validation_ranks.py <out_csv>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import s6_analysis as A  # noqa: E402


def main(out):
    from causalmal_tracex.models.cmt import tune_thresholds
    from causalmal_tracex.s5.analysis import _mf1
    from causalmal_tracex.s5.datasets import load, splits
    sel = pd.read_csv(os.path.join(K.S6, "data", "s5res", "results", "tests", "baseline_selection_on_validation.csv"))
    lamsel = pd.read_csv(os.path.join(K.RES, "comparison", "S6_notears_lambda_selection.csv"))
    rows = []
    for mod in ("E1", "E2", "E3"):
        d = load(mod)
        S = splits(d)
        Y = d.Y[S["validation"]]
        W = np.ones((1, len(Y)), np.float32)
        lam = float(lamsel[(lamsel.modality == mod) & lamsel.selected].lambda1.iloc[0])
        models = {"VREx-DomainBed": "VREx-DomainBed", "NOTEARS-authors-MB": A.nt_name(lam)}
        if mod == "E3":
            models["LightGBM-MOTIF"] = "LightGBM-MOTIF"
        for tag, model in models.items():
            z = A.load_preds(mod, model)
            v = []
            for s, zz in z.items():
                P = zz["val"].astype(np.float32)
                tau = tune_thresholds(zz["val"], Y) if mod == "E1" else None
                v.append(_mf1(mod, W, Y, P, tau)[0])
            rows.append({"modality": mod, "model": tag, "label": A.LABEL[tag], "validation_macro_f1": float(np.mean(v)),
                         "n_seeds": len(v), "origin": "S6 public code"})
    s6 = pd.DataFrame(rows)
    s5 = sel.assign(origin="S5", n_seeds=np.nan)
    allm = pd.concat([s5, s6], ignore_index=True)
    R2 = {"VREx", "NOTEARS-MB", "VREx-DomainBed", "NOTEARS-authors-MB"}
    R0 = {"LightGBM", "LogReg", "MLP", "TorchMLP", "XGBoost", "deep0", "LightGBM-MOTIF"}
    allm["tier"] = ["R2" if m in R2 else ("R0" if m in R0 else "CausalMal-TraceX") for m in allm.model]
    allm["rank_among_R0_R2"] = np.nan
    for mod, g in allm.groupby("modality"):
        gg = g[g.tier != "CausalMal-TraceX"].sort_values("validation_macro_f1", ascending=False)
        for r, i in enumerate(gg.index, 1):
            allm.loc[i, "rank_among_R0_R2"] = r
    allm["would_be_selected_if_pooled"] = allm.rank_among_R0_R2 == 1
    allm["source"] = "measured"
    allm.to_csv(out, index=False)
    print(allm[["modality", "model", "tier", "origin", "validation_macro_f1", "rank_among_R0_R2"]]
          .sort_values(["modality", "rank_among_R0_R2"]).to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(K.RES, "comparison", "S6_validation_selection_with_reproductions.csv"))
