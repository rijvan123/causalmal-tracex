# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Supplementary figure (S4 draft): (a) group-aware temporal splits per modality; (b) intervention-leakage check
(prediction P6): artefact-only ROC-AUC with DeLong 95% intervals against the [0.45, 0.55] support band; for E3
also the mean of 10 re-randomised runs with the 95% interval of the mean (leakage_rerandomise.py).
R3 rules through figkit: 16 cm wide, FreeSans >= 7 pt, lines >= 1 pt, Okabe-Ito colours with marker redundancy.
Usage: python -I fig_s4_leakage_splits.py <results_dir> <out_png>"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figkit as fk  # noqa: E402  (sets the typeface and palette)

CM = 1 / 2.54
SPLIT_COL = {"fit": fk.BLUE, "validation": fk.SKY, "calibration": fk.ORANGE, "test": fk.VERMILLION}
MOD_STYLE = {"E1": (fk.BLUE, "o"), "E2": (fk.GREEN, "s"), "E3": (fk.PURPLE, "D")}


def split_counts(res):
    sp = json.load(open(os.path.join(res, "splits", "splits_summary.json")))
    e2 = json.load(open(os.path.join(res, "e2", "e2_build_summary.json")))["split_counts"]
    e3 = json.load(open(os.path.join(res, "e3", "e3_build_summary.json")))["split_counts"]
    e1 = sp["e1_split_usable"]
    return {"E1 (D1 incidents)": e1, "E2 (D2 records)": {s: e2["0"][s] + e2["1"][s] for s in e2["0"]},
            "E3 (D4 files)": e3}


def main():
    res, out = sys.argv[1:3]
    fig, (a, b) = plt.subplots(1, 2, figsize=(16 * CM, 8.2 * CM), gridspec_kw={"width_ratios": [1, 1.35]})
    # (a) split shares per modality, with counts
    sc = split_counts(res)
    for r, (name, c) in enumerate(sc.items()):
        tot = sum(c.values())
        left = 0.0
        for s in ("fit", "validation", "calibration", "test"):
            w = c.get(s, 0) / tot
            a.barh(r, w, left=left, color=SPLIT_COL[s], edgecolor="black", linewidth=1.0, height=0.6,
                   hatch="//" if s == "test" else None, label=s if r == 0 else None)
            if w > 0.08:
                a.text(left + w / 2, r, f"{c.get(s, 0):,}", ha="center", va="center", fontsize=7,
                       color="white" if s in ("fit", "test") else "black")
            left += w
    a.set_yticks(range(len(sc)), list(sc), fontsize=7.5)
    a.invert_yaxis()
    a.set_xlim(0, 1)
    a.set_xlabel("Share of records (training period, then test period)", fontsize=7.5)
    a.tick_params(labelsize=7, width=1.0)
    a.legend(fontsize=7, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    a.set_title("a", loc="left", fontsize=10, fontweight="bold")
    # (b) P6 leakage check
    lk = pd.read_csv(os.path.join(res, "leakage", "p6_leakage_check.csv"))
    keep = lk[(lk.families.str.startswith("all")) | (lk.families == "semi-synthetic injection")]
    keep = keep[~((keep.modality == "E1") & keep.families.str.startswith("none"))].reset_index(drop=True)
    y = np.arange(len(keep))
    b.axvspan(0.45, 0.55, color=fk.tint(fk.GREEN, 0.25), zorder=0, label="support band [0.45, 0.55]")
    b.axvline(0.5, color="black", lw=1.0, ls=":")
    for i, r in keep.iterrows():
        col, mk = MOD_STYLE[r.modality]
        b.errorbar(r.auc, i, xerr=[[r.auc - r.lo], [r.hi - r.auc]], fmt=mk, color=col, ms=4, lw=1.2, capsize=2,
                   mec="black", mew=0.8)
    rp = os.path.join(res, "leakage", "p6_e3_rerandomisation.csv")              # E3: mean of 10 re-randomised runs
    handles = []
    if os.path.exists(rp):
        rr = pd.read_csv(rp)
        rr = rr[rr.families.str.startswith("all")].set_index("target")
        for i, r in keep.iterrows():
            if r.modality == "E3" and r.target in rr.index:
                m = rr.loc[r.target]
                b.errorbar(m.auc_mean, i + 0.3, xerr=[[m.auc_mean - m.mean_lo], [m.mean_hi - m.auc_mean]], fmt="D",
                           mfc="white", mec=fk.PURPLE, color=fk.PURPLE, ms=3.5, lw=1.0, capsize=1.5, mew=1.0)
        handles = [plt.Line2D([], [], marker="o", color="0.45", mec="black", mew=0.8, ms=4, lw=1.2,
                              label="single run, every row (DeLong 95% CI)"),
                   plt.Line2D([], [], marker="D", color=fk.PURPLE, mfc="white", mec=fk.PURPLE, ms=3.5, lw=1.0,
                              label="E3: mean of 10 re-randomised runs (95% CI)")]
    lab = [f"{r.modality}: " + ("semi-synthetic vs real" if "semi" in r.families else
                                 r.target.replace("anti_forensic_label", "anti-forensic label").replace("_", " "))
           for r in keep.itertuples()]
    b.set_yticks(y, lab, fontsize=7)
    b.invert_yaxis()
    b.set_xlim(0.2, 0.9)
    b.set_xlabel("Artefact-only ROC-AUC", fontsize=7.5)
    b.tick_params(labelsize=7, width=1.0)
    band = plt.Rectangle((0, 0), 1, 1, color=fk.tint(fk.GREEN, 0.25), label="support band [0.45, 0.55]")
    b.legend(handles=[band] + handles, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22),
             ncol=1)
    b.set_title("b", loc="left", fontsize=10, fontweight="bold")
    for ax in (a, b):
        for s in ax.spines.values():
            s.set_linewidth(1.0)
    fig.tight_layout()
    fig.savefig(out, dpi=600)
    print("saved", out)


if __name__ == "__main__":
    main()
