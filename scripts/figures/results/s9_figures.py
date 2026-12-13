# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Figs. 7-10 of the Results (S5) from the measured S5 outputs (results/ and the bootstrap arrays).
Usage: python -I s5_figures.py <fig7|fig8|fig9|fig10|all> [outdir]"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import s5style as st  # noqa: E402
import figkit as fk  # noqa: E402
from causalmal_tracex.s5 import metrics as MT  # noqa: E402
from causalmal_tracex.s5.common import ATTACK_OF, RES, SEED0, SEEDS, WORK  # noqa: E402
from causalmal_tracex.s5.datasets import PERIODS, family_of, set_names  # noqa: E402

OUT = os.path.join(RES, "figures")
H8 = float(os.environ.get("H8", 21)); H9 = float(os.environ.get("H9", 23.5)); H10 = float(os.environ.get("H10", 22))
ID = "ID (calibration split)"
TEMP = "Temporal test (all periods)"
MODS = ("E1", "E2", "E3")
MOD_MK = {"E1": ("o", fk.BLACK), "E2": ("s", fk.ORANGE), "E3": ("D", fk.PURPLE)}
TARGET = {"E1": "E1 technique (D1)", "E2": "E2 family (D2)", "E3": "E3 family (D4)"}


def boot(mod):
    z = np.load(os.path.join(WORK, f"boot_{mod}.npz"))
    return {tuple(k.split("||")): z[k] for k in z.files}


def sm(B, s, m, met="macro_f1"):
    k = (s, m, met)
    return np.nanmean(B[k], 0) if k in B else None


def pci(a):
    lo, hi = MT.ci(a[1:])
    return a[0], lo, hi


def sel():
    s = pd.read_csv(os.path.join(RES, "tests", "baseline_selection_on_validation.csv"))
    return {m: g[g.best_R0].model.iloc[0] for m, g in s.groupby("modality")}, \
           {m: g[g.best_R0_R2].model.iloc[0] for m, g in s.groupby("modality")}


def setting_label(name):
    s = name.split("@")[0]
    parts = s.split(":")
    fam = parts[0]
    lab = {"clear": "log clearing", "disable": "logging disabled", "file_delete": "file deletion",
           "timestomp": "timestomping (simulated)", "hiding": "memory hiding", "packing": "packing",
           "header": "header tampering"}.get(fam, fam)
    var = ", ".join(p.replace("_", " ") for p in parts[1:] if p not in ("-", ""))
    return f"{ATTACK_OF.get(fam, '')} {lab}" + (f" ({var})" if var else "")


FAM_NAME = {"clear": "log clearing", "disable": "logging disabled", "file_delete": "file deletion",
            "timestomp": "timestomping", "hiding": "memory hiding", "packing": "packing", "header": "header tampering"}


def attack_ids(fam):
    """ATT&CK v20.1 identifiers of an intervention family; a parent implied by a listed sub-technique is left out."""
    ids = ATTACK_OF.get(fam, "").split("/")
    return "/".join(i for i in ids if not any(j.startswith(i + ".") for j in ids))


def intervention_variant(name):
    parts = name.split("@")[0].split(":")
    var = ", ".join(p.replace("_", " ") for p in parts[1:] if p not in ("-", ""))
    return var or ("simulated" if parts[0] == "timestomp" else "all")


def eb(ax, x, y, lo, hi, color, marker, label=None, horizontal=False, ms=4.0, mfc=None, z=3):
    if y is None or not np.isfinite(y):
        return
    err = [[max(y - lo, 0)], [max(hi - y, 0)]] if np.isfinite(lo) else None
    kw = dict(fmt=marker, color=color, ms=ms, mec="black", mew=1.0, lw=1.2, capsize=2, label=label, zorder=z,
              mfc=mfc or color)
    if horizontal:
        ax.errorbar(y, x, xerr=err, **kw)
    else:
        ax.errorbar(x, y, yerr=err, **kw)


# =============================================================================================== Fig. 7
def fig7():
    best_r0, best_bl = sel()
    W, H = 16.0, 23.5
    fig = plt.figure(figsize=(W * st.CM, H * st.CM))

    def axc(x0, y0, w, h):                                                         # axes from centimetres
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    def letter(x, y, s):
        fig.text(x / W, y / H, s, fontsize=10, fontweight="bold", va="bottom", ha="left")

    fam = [("best R0 (correlational)", None, fk.ORANGE, "D"), ("V-REx (invariant)", "VREx", fk.SKY, "P"),
           ("CausalMal-TraceX", "cmt", fk.GREEN, "o")]
    # (a) macro-F1 across settings, three model families per modality
    boxes = {"E1": (1.2, 4.85), "E2": (6.75, 4.2), "E3": (11.65, 4.2)}
    for k, mod in enumerate(MODS):
        x0, w = boxes[mod]
        ax = axc(x0, 19.0, w, 3.35)
        B = boot(mod)
        names = set_names(mod)
        setts = [("ID", ID), ("Temporal", TEMP)] + ([("Cross-\nsource", "Cross-source D3")] if mod == "E1" else []) + \
                [("Nuisance", [n for n in names if family_of(n) == "nuisance"]),
                 ("Anti-\nforensic", [n for n in names if family_of(n) != "nuisance"])]
        for j, (lab, m, col, mk) in enumerate(fam):
            m = m or best_r0[mod]
            for i, (sl, s) in enumerate(setts):
                if isinstance(s, list):
                    arrs = [sm(B, n, m) for n in s if sm(B, n, m) is not None]
                    if not arrs:
                        continue
                    a = np.mean(arrs, 0)
                else:
                    a = sm(B, s, m)
                    if a is None:
                        continue
                p, lo, hi = pci(a)
                eb(ax, i + (j - 1) * 0.22, p, lo, hi, col, mk, label=lab if (i == 0 and k == 0) else None)
        ax.set_xticks(range(len(setts)), [s for s, _ in setts], fontsize=7)
        ax.set_xlim(-0.35, len(setts) - 0.65)
        ax.set_ylim(bottom=0)
        if k == 0:
            ax.set_ylabel("Macro-F1")
        ax.set_title(TARGET[mod], fontsize=7.5, pad=3)
        st.tidy(ax)
        if k == 0:
            h_a = ax.get_legend_handles_labels()
    fig.legend(*h_a, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(8.5 / W, 23.4 / H),
               handletextpad=0.3, columnspacing=1.5)
    letter(0.1, 22.95, "a")
    # (b) PR-AUC at a 1% base rate
    ax = axc(1.2, 13.85, 2.6, 3.4)
    br = pd.read_csv(os.path.join(RES, "tests", "base_rate_pr_auc.csv"))
    br = br[br.base_rate == 0.01]
    for i, mod in enumerate(("E1", "E2")):
        for j, (lab, m, col, mk) in enumerate(fam):
            m = m or best_r0[mod]
            r = br[(br.modality == mod) & (br.model == m)]
            if len(r):
                r = r.iloc[0]
                eb(ax, i + (j - 1) * 0.22, r.pr_auc, r.lo, r.hi, col, mk)
    ax.set_xticks([0, 1], ["E1\ntechnique", "E2\nmalicious"], fontsize=7)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("PR-AUC at 1% base rate")
    ax.set_title("Base-rate streams", fontsize=7.5, pad=3)
    st.tidy(ax)
    letter(0.1, 17.75, "b")
    # (c) causal-attribution precision on semi-synthetic incidents (known causes)
    ax = axc(7.3, 13.85, 5.0, 3.4)
    p3 = pd.read_csv(os.path.join(RES, "tests", "P3_causal_attribution_precision.csv"))
    order = ["IE (CausalMal-TraceX)", "IE (empty graph)", "IE (full graph)", "Occlusion (no SCM)", "Integrated Gradients",
             "TreeSHAP", "DiCE", "TARNet"]
    order = [o for o in order if o in set(p3.method)]
    colm = {"IE (CausalMal-TraceX)": fk.GREEN, "IE (empty graph)": "#5FB89A", "IE (full graph)": "#8CCFB8",
            "Occlusion (no SCM)": fk.GREY, "Integrated Gradients": fk.SKY, "TreeSHAP": fk.ORANGE, "DiCE": fk.PURPLE,
            "TARNet": fk.YELLOW}
    for i, mth in enumerate(order):
        for met, mk, off, mfc in (("hit1", "o", -0.17, None), ("prec3", "s", 0.17, "white")):
            r = p3[(p3.method == mth) & (p3.metric == met)]
            if len(r):
                r = r.iloc[0]
                eb(ax, i + off, r.value, r.ci_lo, r.ci_hi, colm[mth], mk, horizontal=True, mfc=mfc or colm[mth], ms=3.6)
    parts = sorted(f for f in os.listdir(os.path.join(WORK, "p3")) if f.endswith(f"_s{SEED0}.csv.gz"))
    ntrue = pd.concat([pd.read_csv(os.path.join(WORK, "p3", f)) for f in parts]).drop_duplicates("record").n_true.mean()
    ax.axvline(ntrue / 12, color="black", ls=":", lw=1.0)
    nseed = p3.groupby("method").seeds.max()
    ylab = {"IE (CausalMal-TraceX)": "IE, CausalMal-TraceX", "IE (empty graph)": "IE, empty graph",
            "IE (full graph)": "IE, full graph"}
    ax.set_yticks(range(len(order)), [ylab.get(o, o) + (f" ({int(nseed[o])} seeds)" if nseed[o] < 5 else "")
                                      for o in order], fontsize=7)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 0.4)
    ax.set_xlabel("Share of records (semi-synthetic test)")
    hc = [plt.Line2D([], [], marker="o", color=fk.GREY, mec="black", ls="", ms=3.6, label="hit@1"),
          plt.Line2D([], [], marker="s", color="black", mfc="white", mec="black", ls="", ms=3.6, label="precision@3"),
          plt.Line2D([], [], color="black", ls=":", lw=1.0, label=f"random ranking ({ntrue / 12:.2f})")]
    fig.legend(handles=hc, loc="upper left", bbox_to_anchor=(12.5 / W, 17.3 / H), fontsize=7, handletextpad=0.4,
               handlelength=1.6)
    st.tidy(ax)
    letter(4.4, 17.75, "c")
    # (d) macro-F1 and TPR at FPR = 1% on the temporal test, all models
    models = ["cmt", "cmt_noinv", "cmt_nocf", "deep0", "LightGBM", "XGBoost", "LogReg", "MLP", "VREx", "NOTEARS-MB"]
    for c, (met, xl, x0, w) in enumerate((("macro_f1", "Macro-F1, temporal test", 4.6, 5.0),
                                          ("tpr_fpr1", "TPR at FPR = 1%, temporal test", 10.4, 5.2))):
        ax = axc(x0, 8.35, w, 3.7)
        for mod in MODS:
            a = pd.read_csv(os.path.join(RES, "attribution", f"{mod}_attribution_metrics.csv"))
            a = a[(a.set == TEMP) & (a.metric == met)].set_index("model")
            mk, col = MOD_MK[mod]
            for i, m in enumerate(models):
                if m in a.index:
                    r = a.loc[m]
                    eb(ax, i + {"E1": -0.24, "E2": 0, "E3": 0.24}[mod], r.value, r.ci_lo, r.ci_hi, col, mk,
                       horizontal=True, ms=3.3, label=(mod if (i == 0 and c == 0) else None))
        ax.set_yticks(range(len(models)), [st.mstyle(m)[0] if c == 0 else "" for m in models], fontsize=7)
        ax.set_ylim(len(models) - 0.5, -0.5)
        ax.set_xlim(left=0)
        ax.set_xlabel(xl)
        st.tidy(ax)
        if c == 0:
            h_d = ax.get_legend_handles_labels()
    fig.legend(*h_d, loc="lower right", ncol=3, bbox_to_anchor=(15.6 / W, 12.1 / H), fontsize=7, handletextpad=0.3,
               columnspacing=1.2)
    letter(0.1, 12.3, "d")
    # (e) attribution change under each technique intervention (rate 0.5), paired with the clean copies
    ax = axc(5.85, 1.0, 9.75, 5.75)
    rows = []
    for mod in MODS:
        B = boot(mod)
        for n in set_names(mod):
            if not n.endswith("@0.5") or family_of(n) == "nuisance":
                continue
            for m, col, mk in ((best_r0[mod], fk.ORANGE, "D"), ("cmt", fk.GREEN, "o")):
                a, c0 = sm(B, n, m), sm(B, "clean@set_index", m)
                if a is None or c0 is None:
                    continue
                p, lo, hi = pci(a - c0)
                rows.append((mod, n, m, p, lo, hi, col, mk))
    labs = []
    for mod, n, *_ in rows:
        if (mod, n) not in labs:
            labs.append((mod, n))
    for mod, n, m, p, lo, hi, col, mk in rows:
        i = labs.index((mod, n))
        eb(ax, i + (0.17 if m == "cmt" else -0.17), p, lo, hi, col, mk, horizontal=True, ms=3.6)
    ax.axvline(0, color="black", lw=1.0)
    groups = []                                                                    # (modality, family) -> row indices
    for i, (mod, n) in enumerate(labs):
        fam_ = n.split("@")[0].split(":")[0]
        if not groups or groups[-1][0] != (mod, fam_):
            groups.append(((mod, fam_), []))
        groups[-1][1].append(i)
    ax.set_yticks(range(len(labs)), [intervention_variant(n) for _, n in labs], fontsize=7)
    ax.set_ylim(len(labs) - 0.5, -0.5)
    for (mod, fam_), idx in groups:
        y0, y1 = ax.transData.transform([(0, idx[0] - 0.38), (0, idx[-1] + 0.38)])[:, 1] / fig.bbox.height
        ym = (y0 + y1) / 2
        fig.add_artist(plt.Line2D([3.5 / W] * 2, [y0, y1], color="black", lw=1.0))
        lab = f"{mod} {FAM_NAME.get(fam_, fam_)}"
        ids = attack_ids(fam_)
        fig.text(0.3 / W, ym, f"{lab}\n{ids}" if len(idx) > 1 else f"{lab} {ids}", fontsize=7, va="center",
                 ha="left", linespacing=1.1)
    ax.set_xlabel("Change in macro-F1 against the clean copies of the same records (intervention rate 0.5)")
    h = [plt.Line2D([], [], marker="D", color=fk.ORANGE, mec="black", ls="", ms=3.6, label="best R0 (correlational)"),
         plt.Line2D([], [], marker="o", color=fk.GREEN, mec="black", ls="", ms=3.6, label="CausalMal-TraceX")]
    fig.legend(handles=h, loc="lower right", ncol=2, bbox_to_anchor=(15.6 / W, 6.8 / H), fontsize=7,
               handletextpad=0.3, columnspacing=1.2)
    st.tidy(ax)
    letter(0.1, 7.0, "e")
    return st.save(fig, OUT, "Fig7_attribution_shortcuts")


# =============================================================================================== Fig. 8
def fig8():
    best_r0, best_bl = sel()
    short = {"deep0": "deep head (R0)", "LogReg": "logistic regression (R0)", "LightGBM": "LightGBM (R0)",
             "XGBoost": "XGBoost (R0)", "MLP": "MLP (R0)", "VREx": "V-REx (R2)", "NOTEARS-MB": "NOTEARS-MB (R2)",
             "cmt": "CausalMal-TraceX", "TorchMLP": "Torch MLP (R0)"}
    fig = plt.figure(figsize=(16 * st.CM, H8 * st.CM))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.1], hspace=0.62, wspace=1.3, left=0.085, right=0.965,
                          top=0.955, bottom=0.2)
    aut = pd.read_csv(os.path.join(RES, "tests", "AUT_by_model.csv"))
    # (a) decay over time
    for k, mod in enumerate(MODS):
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
        B = boot(mod)
        pers = PERIODS[mod]
        for m, col, mk, ls in ((best_r0[mod], fk.ORANGE, "D", "-."), ("VREx", fk.SKY, "P", "--"), ("cmt", fk.GREEN, "o", "-")):
            ys = [pci(sm(B, f"period {p}", m)) if sm(B, f"period {p}", m) is not None else (np.nan,) * 3 for p in pers]
            y = np.array([v[0] for v in ys])
            a = aut[(aut.modality == mod) & (aut.model == m)]
            lab = f"{short.get(m, m)}, AUT {a.AUT_macro_f1.iloc[0]:.3f}" if len(a) else short.get(m, m)
            ax.plot(range(len(pers)), y, color=col, ls=ls, lw=1.2, zorder=2)
            for i, (p, lo, hi) in enumerate(ys):
                eb(ax, i, p, lo, hi, col, mk, label=lab if i == 0 else None, ms=3.5)
        ax.set_xticks(range(len(pers)), pers, fontsize=7)
        ax.set_xlim(-0.4, len(pers) - 0.6)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Macro-F1" if k == 0 else "")
        ax.set_title(TARGET[mod], fontsize=7.5)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.13), handletextpad=0.3, frameon=False)
        st.tidy(ax)
        if k == 0:
            st.panel(ax, "a", x=-0.3)
    # (b) cross-source D1 -> D3
    ax = fig.add_subplot(gs[1, 0:2])
    a = pd.read_csv(os.path.join(RES, "attribution", "E1_attribution_metrics.csv"))
    a = a[a.metric == "macro_f1"]
    models = ["cmt", "deep0", "LightGBM", "XGBoost", "LogReg", "MLP", "VREx", "NOTEARS-MB"]
    for i, m in enumerate(models):
        r1 = a[(a.set == TEMP) & (a.model == m)]
        r3 = a[(a.set == "Cross-source D3") & (a.model == m)]
        if not len(r1) or not len(r3):
            continue
        r1, r3 = r1.iloc[0], r3.iloc[0]
        col, mk = st.mstyle(m)[1], st.mstyle(m)[2]
        ax.plot([0, 1], [r1.value, r3.value], color=col, lw=1.0, zorder=1)
        eb(ax, -0.03 * (i - 3.5), r1.value, r1.ci_lo, r1.ci_hi, col, mk, ms=3.5, label=short.get(m, m))
        eb(ax, 1 + 0.03 * (i - 3.5), r3.value, r3.ci_lo, r3.ci_hi, col, mk, ms=3.5)
    ax.set_xticks([0, 1], ["D1 temporal\ntest", "D3 cross-\nsource"], fontsize=7)
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("E1 macro-F1")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(-0.35, -0.2), ncol=2, handletextpad=0.3,
              columnspacing=0.8, frameon=False)
    st.tidy(ax)
    st.panel(ax, "b", x=-0.3)
    # (c) coverage per period
    ax = fig.add_subplot(gs[1, 2:4])
    cv = pd.read_csv(os.path.join(RES, "verification", "P4_coverage.csv"))
    xt = []
    for mod in MODS:
        g = cv[cv.modality == mod]
        setts = ["within period (calibration halves, swapped)"] + [f"temporal test, {p}" for p in PERIODS[mod]]
        mk, col = MOD_MK[mod]
        for s_ in setts:
            x = len(xt)
            xt.append(f"{mod} " + ("within" if s_.startswith("within") else s_.split(", ")[1]))
            gg = g[g.setting == s_]
            if not len(gg):
                continue
            vals = gg.coverage.to_numpy()
            eb(ax, x, vals.mean(), vals.min(), vals.max(), col, mk, ms=3.5, mfc="white" if s_.startswith("within") else col)
    ax.axhline(0.90, color="black", ls="--", lw=1.0, label="nominal 1 − α = 0.90")
    ax.set_xticks(range(len(xt)), xt, rotation=90, fontsize=7)
    ax.set_ylabel("Conformal coverage")
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    st.tidy(ax)
    st.panel(ax, "c", x=-0.3)
    # (d) risk-coverage, one small axis per modality
    rc = pd.read_csv(os.path.join(RES, "verification", "risk_coverage_curves.csv"))
    sty = {"s_a (CausalMal-TraceX)": (fk.GREEN, "-", "s_a, CausalMal-TraceX"), "union score": ("#5FB89A", "--", "union score"),
           "CoShaRE-style mask": (fk.ORANGE, "-.", "CoShaRE-style mask"),
           "Transcend-style credibility": (fk.PURPLE, ":", "Transcend-style credibility"),
           "model probability p_a": (fk.GREY, (0, (1, 1)), "model probability p_a")}
    sub = gs[1, 4:6].subgridspec(3, 1, hspace=0.25)
    for j, mod in enumerate(MODS):
        ax = fig.add_subplot(sub[j, 0])
        g = rc[rc.modality == mod].groupby(["score", "coverage"]).risk.mean().reset_index()
        for sc, (col, ls, lab) in sty.items():
            x = g[g.score == sc]
            if len(x):
                ax.plot(1 - x.coverage, x.risk, color=col, ls=ls, lw=1.2, label=lab if j == 0 else None)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_yticks([0, 0.5, 1.0])
        ax.text(0.03, 0.08, mod, transform=ax.transAxes, fontsize=7.5, fontweight="bold")
        if j < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel("Abstention rate (1 − coverage)")
        if j == 1:
            ax.set_ylabel("Risk: wrong share of accepted attributions")
        st.tidy(ax)
        if j == 0:
            st.panel(ax, "d", x=-0.3)
            h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="upper left", bbox_to_anchor=(0.69, 0.14), handletextpad=0.3, frameon=False)
    return st.save(fig, OUT, "Fig8_shift_coverage_risk")


# =============================================================================================== Fig. 9
FAM_LABEL = {"clear": "log clearing (T1685.005)", "disable": "logging disabled (T1685.001/T1685/T1690)",
             "file_delete": "file deletion (T1070.004)", "timestomp": "timestomping, simulated (T1070.006)",
             "hiding": "E2 memory hiding (T1014/T1055/T1564)", "packing": "E3 packing (T1027.002/T1027)",
             "header": "E3 header tampering (T1027)"}
FAM_SHORT = {"clear": "log clearing", "disable": "logging disabled", "file_delete": "file deletion",
             "timestomp": "timestomping (sim.)", "hiding": "E2 memory hiding", "packing": "E3 packing",
             "header": "E3 header tampering"}
FAM_STY = {"clear": (fk.VERMILLION, "-"), "disable": (fk.ORANGE, "--"), "file_delete": (fk.PURPLE, "-."),
           "timestomp": (fk.SKY, ":"), "hiding": (fk.GREEN, "-"), "packing": (fk.BLACK, "--"), "header": (fk.GREY, "-.")}


def heat_label(name):
    """Short three-line column label of an E1 anti-forensic set (ATT&CK v20.1 IDs in Supplementary Table S7)."""
    parts = name.split("@")[0].split(":")
    fam, var = parts[0], [p.replace("_", " ") for p in parts[1:] if p not in ("-", "")]
    head = {"clear": "clearing", "disable": "logging off", "file_delete": "file\ndeletion",
            "timestomp": "time-\nstomping"}.get(fam, fam)
    if fam == "timestomp":
        return head + "\nsimulated"
    if fam == "clear":
        return head + "\n" + "\n".join(w for v in var for w in v.split())
    return head + "\n" + "\n".join(var)


def _read_or_none(f):
    """Set-verification file; None when the set produced no attribution (file without columns)."""
    try:
        return pd.read_csv(f)
    except pd.errors.EmptyDataError:
        return None


def fig9():
    fig = plt.figure(figsize=(16 * st.CM, H9 * st.CM))
    kw = dict(wspace=0.55, left=0.09, right=0.93)                              # one grid per row: custom gaps
    if H9 == 23.5:
        g0 = fig.add_gridspec(1, 4, top=0.975, bottom=0.80, **kw)
        g1 = fig.add_gridspec(1, 4, top=0.625, bottom=0.445, **kw)
        g2 = fig.add_gridspec(1, 4, top=0.345, bottom=0.05, **kw)
    else:                                                                       # S9: page-height layout (7 pt kept)
        g0 = fig.add_gridspec(1, 4, top=0.958, bottom=0.775, **kw)
        g1 = fig.add_gridspec(1, 4, top=0.585, bottom=0.41, **kw)
        g2 = fig.add_gridspec(1, 4, top=0.315, bottom=0.058, **kw)
    # (a) tamper detection ROC
    ax = fig.add_subplot(g0[0, 0:2])
    cur = pd.read_csv(os.path.join(RES, "verification", "tamper_detection_roc_seed20261208.csv"))
    sm_ = pd.read_csv(os.path.join(RES, "verification", "tamper_detection_summary.csv"))
    for (mod, f), g in cur[cur.detector.str.startswith("mechanism")].groupby(["modality", "family"], sort=False):
        a = sm_[(sm_.modality == mod) & (sm_.family == f) & sm_.detector.str.startswith("mechanism")]
        col, ls = FAM_STY.get(f, (fk.BLACK, "-"))
        lab = FAM_SHORT.get(f, f) + (f" {a.auc_mean.iloc[0]:.2f}" if len(a) else "")
        ax.plot(g.fpr, g.tpr, color=col, ls=ls, lw=1.2, label=lab)
    ax.plot([0, 1], [0, 1], color="black", lw=1.0, ls=":")
    ax.set_xlabel("False-positive rate (clean copies)")
    ax.set_ylabel("True-positive rate (intervened)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2 if H9 == 23.5 else -0.27), ncol=2, handlelength=2.2,
              handletextpad=0.4, columnspacing=1.0, frameon=False, title="mechanism NLL, AUC (5 seeds)",
              title_fontsize=7)
    st.tidy(ax)
    st.panel(ax, "a", x=-0.2)
    # (d) FAR / FVR against the conformal level and K
    al = pd.read_csv(os.path.join(RES, "verification", "gate_alpha_sweep.csv"))
    ks = pd.read_csv(os.path.join(RES, "verification", "K_sweep.csv"))
    ax1 = fig.add_subplot(g0[0, 2])
    ax2 = fig.add_subplot(g0[0, 3])
    for mod in MODS:
        mk, col = MOD_MK[mod]
        g = al[al.modality == mod].groupby("alpha").agg(FAR=("FAR_passed", "mean"), FVR=("FVR", "mean"),
                                                         ab=("abstention_rate", "mean")).reset_index()
        ax1.plot(g.alpha, g.FAR, color=col, marker=mk, ms=3, lw=1.0, ls="-", mec="black", mew=0.8,
                 label=f"{mod} FAR (passed)")
        ax1.plot(g.alpha, g.FVR, color=col, marker=mk, ms=3, lw=1.0, ls="--", mfc="white", mec=col, mew=1.0,
                 label=f"{mod} FVR (verified)")
        k = ks[(ks.modality == mod) & (ks.method == "gate off")].groupby("K").agg(FVR=("FVR", "mean"),
                                                                                  nv=("n_verified", "mean")).reset_index()
        ax2.plot(k.K, k.FVR, color=col, marker=mk, ms=3, lw=1.0, ls="--", mfc="white", mec=col, mew=1.0,
                 label=f"{mod}")
    ax1.axhline(0.05, color="black", lw=1.0, ls=":")
    ax2.axhline(0.05, color="black", lw=1.0, ls=":")
    ax1.set_xlabel("Conformal level α of the gate")
    ax1.set_ylabel("Rate")
    ax1.set_ylim(0, 1)
    ax2.set_xlabel("Counterfactuals per test K")
    ax2.set_ylabel("FVR (gate off)")
    ax2.set_xscale("log")
    ax2.set_xticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    ax2.xaxis.set_minor_locator(plt.NullLocator())
    ax2.set_ylim(0, 1)
    h_, l_ = ax1.get_legend_handles_labels()
    o_ = [i for i, t in enumerate(l_) if "FAR" in t] + [i for i, t in enumerate(l_) if "FVR" in t]
    ax1.legend([h_[i] for i in o_], [l_[i] for i in o_], fontsize=7, loc="upper center", bbox_to_anchor=(1.2, -0.25),
               ncol=2, handletextpad=0.3, columnspacing=1.0, frameon=False)
    for a_ in (ax1, ax2):
        st.tidy(a_)
    st.panel(ax1, "d", x=-0.45)
    # (b) attributions before / after anti-forensic interventions (E1, rate 0.5): kept share pooled over the 5 seeds
    # (thresholded predictions); PN/PS means of the attributions (none passes the gate) from the verification runs
    ax = fig.add_subplot(g1[0, :])
    from causalmal_tracex.s5.datasets import load, splits, set_index
    from causalmal_tracex.s5.vjobs import e1_sens_seeds
    d = load("E1")
    S = splits(d)
    idx = set_index("E1")
    cpos = np.searchsorted(S["test"], idx)
    sets = [n for n in set_names("E1") if n.endswith("@0.5") and family_of(n) != "nuisance"]
    base = np.zeros(len(d.classes))
    kept = np.zeros((len(d.classes), len(sets)))
    for s_ in SEEDS:
        z = np.load(os.path.join(WORK, "preds", "E1", f"cmt_s{s_}.npz"))
        tau = z["tau"][None, :]
        A0 = z["test"][cpos] >= tau
        base += A0.sum(0)
        for j, n in enumerate(sets):
            if "set:" + n in z.files:
                kept[:, j] += (A0 & (z["set:" + n] >= tau)).sum(0)
    tech = list(np.argsort(-base)[:10])
    tech = [t for t in tech if base[t] > 0]
    vt = pd.concat([pd.read_csv(os.path.join(WORK, "verify", "E1", f"cmt_K10_s{s_}.csv.gz")) for s_ in SEEDS])
    vt = vt[vt.split == "test"]
    vs = {}
    for n in sets:
        fr = [os.path.join(WORK, "verify", "E1", "sets", f"cmt_{n}_s{s_}.csv.gz") for s_ in e1_sens_seeds()]
        fr = [_read_or_none(f) for f in fr if os.path.exists(f)]
        fr = [x for x in fr if x is not None]
        vs[n] = pd.concat(fr) if fr else pd.DataFrame(columns=["label", "PN", "PS"])
    M = np.full((len(tech), len(sets) + 1), np.nan)
    ann = [["" for _ in range(len(sets) + 1)] for _ in tech]
    for i, t in enumerate(tech):
        name = d.classes[t]
        c = vt[vt.label == name]
        M[i, 0] = 1.0
        ann[i][0] = f"n={int(base[t])}\n{c.PN.mean():.2f}/{c.PS.mean():.2f}" if len(c) else f"n={int(base[t])}"
        for j, n in enumerate(sets):
            M[i, j + 1] = kept[t, j] / base[t]
            v = vs[n][vs[n].label == name]
            ann[i][j + 1] = f"{M[i, j + 1]:.2f}" + (f"\n{v.PN.mean():.2f}/{v.PS.mean():.2f}" if len(v) else "")
    im = ax.imshow(M, aspect="auto", cmap="cividis", vmin=0, vmax=1)
    for i in range(len(tech)):
        for j in range(len(sets) + 1):
            if ann[i][j]:
                ax.text(j, i, ann[i][j], ha="center", va="center", fontsize=7,
                        color="white" if (np.isfinite(M[i, j]) and M[i, j] < 0.55) else "black", linespacing=0.95)
    ax.set_yticks(range(len(tech)), [d.classes[t] for t in tech], fontsize=7)
    ax.set_xticks(range(len(sets) + 1), ["clean"] + [heat_label(n) for n in sets], fontsize=7, rotation=0)
    plt.setp(ax.get_xticklabels(), fontsize=7)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("Share of clean attributions kept", fontsize=7)
    ax.tick_params(axis="x", length=0, pad=3)
    cb.ax.tick_params(labelsize=7, width=1.0)
    cb.outline.set_linewidth(1.0)
    st.panel(ax, "b", x=-0.07)
    # (c) case study
    _case(fig, g2[0, :])
    return st.save(fig, OUT, "Fig9_antiforensic_case_study")


def _case(fig, cell):
    sub = cell.subgridspec(2, 3, height_ratios=[1, 1], width_ratios=[1.6, 1.6, 1.45], hspace=0.32, wspace=0.1)
    tl = pd.read_csv(os.path.join(RES, "case", "case_E1-0747_timeline.csv"))
    at = pd.read_csv(os.path.join(RES, "case", "case_E1-0747_attributions.csv"))
    rep = json.load(open(os.path.join(RES, "case", "case_E1-0747_report.json")))
    ax = fig.add_subplot(sub[0, 0:2])
    tot0 = tl[[c for c in tl.columns if c.startswith("X0_") and not c.startswith("X0_flag")]].sum(1)
    tot1 = tl[[c for c in tl.columns if c.startswith("X1_") and not c.startswith("X1_flag")]].sum(1)
    ax.plot(tl.window, tot0 + 1, **{k: v for k, v in st.OBS.items() if k != "hatch"}, label="observed record X0 (complete)")
    ax.plot(tl.window, tot1 + 1, color=fk.ORANGE, lw=1.2, ls="-", label="after replayed clearing X1 (intervened)")
    for w in np.flatnonzero(tl.X0_flag_clearing.to_numpy() > 0):
        ax.axvline(w, color=fk.BLACK, lw=1.0, ls=":")
    ax.set_yscale("log")
    ax.set_ylabel("Events per window + 1")
    ax.set_xlim(0, len(tl))
    ax.tick_params(labelbottom=False)
    ax.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, handletextpad=0.3, frameon=False,
              borderaxespad=0.1)
    st.tidy(ax)
    st.panel(ax, "c", x=-0.09, y=1.22)
    ax2 = fig.add_subplot(sub[1, 0:2], sharex=ax)
    rows = at.dropna(subset=["s_a"]) if "s_a" in at else at.iloc[0:0]
    if len(rows):
        r = rows.sort_values("p_a", ascending=False).iloc[0]
        g = r.g_best
        ie = json.loads(r[f"block_IE:{g}"])
        xs = np.arange(len(ie)) * 20 + 10
        ax2.bar(xs, ie, width=18, facecolor="white", edgecolor=fk.VERMILLION, hatch="////", ls=(0, (4, 2)), lw=1.2)
        ax2.axhline(0, color="black", lw=1.0)
        ax2.set_ylabel(f"Effect on p({r.technique})")
        ax2.set_title(f"counterfactual: {g.replace('_', ' ')} → donor values per 20-min block", fontsize=7, loc="left",
                      pad=3)
    ax2.set_xlabel(f"60-s window of {rep['incident']} ({rep['windows'][0]} windows)")
    st.tidy(ax2)
    axt = fig.add_subplot(sub[:, 2])
    axt.axis("off")
    lines = [f"{rep['incident']}: replayed T1685.005", f"({rep['replay']['events_destroyed']:,} events removed)", ""]
    for _, r in at.iterrows():
        lines.append(f"{r.record[:2]} {r.technique}: p = {r.p_a:.2f}")
        if isinstance(r.get("outcome"), str):
            lines.append(f"  {r.outcome}; s = {r.s_a:.2f}")
            lines.append(f"  PN {r.PN:.2f}, PS {r.PS:.2f}, Inv {r.Inv:.2f}")
        else:
            lines.append(f"  gate: {r.gate}")
    if not len(at):
        tops = rep["top5"]
        for t in tops:
            lines.append(f"{t['record']} top: " + ", ".join(f"{a} {p:.2f}" for a, p, _ in t["top5"][:2]))
        lines.append("no technique above its threshold")
    lines.append("")
    lines.append("Report-level evidence:")
    for mod, it in rep["report_level_items"].items():
        out = "abstain" if it.get("abstain") else ("verified" if it.get("verified_gate") else "not verified")
        lines.append(f"{mod} {it['label']}: {out}")
    led = rep["ledger"]
    lines += ["", f"Ledger: {led['n_entries']} entries, signed;",
              "verification " + ("passed" if not led["verification_problems"] else "failed") + ";",
              "relabelling tamper " + ("detected" if led["relabel_tamper_detected"] else "missed")]
    axt.text(0.02, 0.98, "\n".join(lines), ha="left", va="top", fontsize=7, transform=axt.transAxes, linespacing=1.2,
             bbox=dict(facecolor="white", edgecolor=fk.GREY, lw=1.0, boxstyle="round,pad=0.4"))


# =============================================================================================== Fig. 10
GROUP_ORDER = ["process_execution", "script_command", "process_access_injection", "module_driver_load", "service_task",
               "registry", "file", "wmi_pipes", "logon_privilege", "network", "logging_sensor_control", "other", "recording"]


GROUP_SHORT = {"process_execution": "process execution", "script_command": "script, command",
               "process_access_injection": "injection, access", "module_driver_load": "module, driver",
               "service_task": "service, task", "registry": "registry", "file": "file", "wmi_pipes": "WMI, pipes",
               "logon_privilege": "logon, privilege", "network": "network", "logging_sensor_control": "logging, sensor",
               "other": "other", "recording": "recording flags"}
ATTACK_SHORT = {"edit_field": "field edit", "swap_digest": "digest swap", "delete_entry": "deletion",
                "reorder": "reordering", "insert_forged": "forged insertion", "truncate": "truncation",
                "forge_signature": "forged signature", "relabel_cf_as_observed": "counterfactual → observed",
                "relabel_cf_as_observed_recomputed_chain": "cf → observed, chain rebuilt",
                "edit_recomputed_chain": "edit, chain rebuilt", "rewrite_resign_new_key": "rewrite, new key"}


def fig10():
    fig = plt.figure(figsize=(16 * st.CM, H10 * st.CM))
    # ---------------------------------------------------------------- row 1: (a) E1 graph, (b) ledger
    ax = fig.add_axes([0.2125, 0.614, 0.33, 0.33 * 16 / H10])                    # square heat map
    stb = pd.read_csv(os.path.join(RES, "supplementary", "graph_edge_stability.csv"))
    g = stb[(stb.modality == "E1") & (stb.kind == "contemporaneous")]
    G = [x for x in GROUP_ORDER if x in set(g.src_group) | set(g.dst_group)]
    M = np.zeros((len(G), len(G)))
    for r in g.itertuples():
        if r.src_group in G and r.dst_group in G:
            M[G.index(r.src_group), G.index(r.dst_group)] = r.stability
    im = ax.imshow(M, cmap="Greens", vmin=0, vmax=1)
    ax.plot([-0.5, len(G) - 0.5], [-0.5, len(G) - 0.5], color=fk.BLACK, lw=1.0, ls="--")
    lab = [GROUP_SHORT.get(x, x.replace("_", " ")) for x in G]
    ax.set_xticks(range(len(G)), lab, rotation=90, fontsize=7)
    ax.set_yticks(range(len(G)), lab, fontsize=7)
    ax.set_xlabel("Effect group (child)", labelpad=2)
    ax.set_ylabel("Cause group (parent)")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.0)
    cax = fig.add_axes([0.2125, 0.614 + 0.33 * 16 / H10 + 0.024 * 22 / H10, 0.33, 0.011 * 22 / H10])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.xaxis.set_label_position("top")
    cb.set_label("Share of seeds with the edge (5 seeds)", fontsize=7, labelpad=2)
    cb.ax.tick_params(labelsize=7, width=1.0)
    cb.outline.set_linewidth(1.0)
    fig.text(0.01, 0.962, "a", fontsize=10, fontweight="bold")
    # (b) ledger overhead (top) and tamper detection (bottom)
    ov = pd.read_csv(os.path.join(RES, "ledger", "ledger_overhead.csv"))
    tp = pd.read_csv(os.path.join(RES, "ledger", "ledger_tamper_tests.csv"))
    axb1 = fig.add_axes([0.72, 0.835, 0.25, 0.095])
    o = ov.groupby("n_entries").agg(app=("append_ms_per_1000", "mean"), ver=("verify_ms_per_1000", "mean"),
                                    bpe=("bytes_per_entry", "mean")).reset_index()
    axb1.plot(o.n_entries, o.app, color=fk.BLUE, marker="o", ms=3.5, lw=1.2, mec="black", mew=0.8, label="append")
    axb1.plot(o.n_entries, o.ver, color=fk.ORANGE, marker="s", ms=3.5, lw=1.2, ls="--", mec="black", mew=0.8,
              label="verify")
    axb1.set_xscale("log")
    axb1.set_xticks([1e3, 1e4, 1e5], ["10³", "10⁴", "10⁵"])
    axb1.xaxis.set_minor_locator(plt.NullLocator())
    axb1.set_xlabel("Ledger entries", labelpad=1)
    axb1.set_ylabel("ms per\n1,000 entries")
    axb1.set_ylim(0, max(o.app.max(), o.ver.max()) * 1.35)
    axb1.legend(fontsize=7, loc="upper left", ncol=2, handlelength=1.6, columnspacing=0.8, borderaxespad=0.1)
    axb1.set_title(f"{o.bpe.mean():.0f} bytes per entry", fontsize=7, pad=2)
    st.tidy(axb1)
    fig.text(0.585, 0.962, "b", fontsize=10, fontweight="bold")
    axb2 = fig.add_axes([0.79, 0.53, 0.16, 0.215])
    D = tp[["detection_rate", "detection_rate_pinned_key"]].to_numpy(float)
    axb2.imshow(D, cmap="Greens", vmin=0, vmax=1.6, aspect="auto")
    for i in range(D.shape[0]):
        for j in range(2):
            axb2.text(j, i, f"{D[i, j]:.2f}", ha="center", va="center", fontsize=7, color="black")
    axb2.set_yticks(range(len(tp)), [ATTACK_SHORT.get(a_, a_) for a_ in tp.attack], fontsize=7)
    axb2.set_xticks([0, 1], ["no pinned\nkey", "pinned\nkey"], fontsize=7)
    axb2.xaxis.tick_top()
    axb2.tick_params(length=0)
    for sp in axb2.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(1.0)
    axb2.text(0.5, -0.04, f"detection rate,\n{int(tp.trials.iloc[0])} trials each", transform=axb2.transAxes,
              ha="center", va="top", fontsize=7)
    # ---------------------------------------------------------------- row 2: (c) memorisation
    axc1 = fig.add_axes([0.25, 0.27, 0.26, 0.19])
    mia = pd.concat([pd.read_csv(os.path.join(WORK, "privacy", f)) for f in sorted(os.listdir(os.path.join(WORK, "privacy")))
                     if f.startswith("mia_")], ignore_index=True)
    mia = mia[mia.design.str.startswith("adjacent")]
    combos = [("cmt", "loss", "CausalMal-TraceX,\nloss attack"), ("cmt", "mechanism likelihood",
                                                                   "CausalMal-TraceX,\nlikelihood attack"),
              ("deep0", "loss", "deep head (R0),\nloss attack"), ("TorchMLP", "loss", "Torch MLP (R0),\nloss attack"),
              ("VREx", "loss", "V-REx (R2),\nloss attack")]
    for i, (m, a_, _) in enumerate(combos):
        for mod in MODS:
            x = mia[(mia.modality == mod) & (mia.model == m) & (mia.attack == a_)]
            if not len(x):
                continue
            mk, col = MOD_MK[mod]
            eb(axc1, i + {"E1": -0.24, "E2": 0, "E3": 0.24}[mod], x.auc.mean(), x.auc_lo.min(), x.auc_hi.max(), col, mk,
               horizontal=True, ms=3.5, label=mod if i == 0 else None)
    axc1.axvline(0.5, color="black", lw=1.0, ls=":")
    axc1.set_yticks(range(len(combos)), [c[2] for c in combos], fontsize=7)
    axc1.set_ylim(len(combos) - 0.5, -0.5)
    axc1.set_xlim(0, 1)
    axc1.set_xlabel("Membership-inference AUC")
    axc1.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17 if H10 == 22 else -0.27), ncol=3, handletextpad=0.2,
                columnspacing=0.8)
    st.tidy(axc1)
    fig.text(0.01, 0.475, "c", fontsize=10, fontweight="bold")
    for k, mod in enumerate(MODS):                                              # DCR, one axis per modality
        f = os.path.join(WORK, "privacy", f"dcr_{mod}_s{SEED0}.npz")
        axd = fig.add_axes([0.73, 0.27 + (2 - k) * 0.075, 0.24, 0.045])
        if not os.path.exists(f):
            continue
        z = np.load(f)
        data = [z["dcr_train"], z["dcr_test"], z["dcr_cf"]]
        bp = axd.boxplot(data, vert=False, patch_artist=True, showfliers=False, widths=0.6,
                         medianprops=dict(color="black", lw=1.2), whiskerprops=dict(lw=1.0), capprops=dict(lw=1.0),
                         boxprops=dict(lw=1.0))
        for patch, kind in zip(bp["boxes"], ("obs", "obs", "cf")):
            if kind == "cf":
                patch.set(facecolor="white", edgecolor=fk.VERMILLION, hatch="////", linestyle=(0, (4, 2)), linewidth=1.2)
            else:
                patch.set(facecolor=fk.tint(fk.SKY, 0.3), edgecolor=fk.BLUE, linewidth=1.2)
        axd.set_yticks([1, 2, 3], ["training (LOO)", "test", "counterfactual"], fontsize=7)
        axd.set_ylim(3.6, 0.4)
        axd.set_xlim(left=0)
        axd.text(1.0, 1.0, mod, transform=axd.transAxes, ha="right", va="bottom", fontsize=7, fontweight="bold")
        if k == 2:
            axd.set_xlabel("Distance to closest training record")
        st.tidy(axd)
    # ---------------------------------------------------------------- row 3: (d) CPU cost
    axd1 = fig.add_axes([0.25, 0.05, 0.27, 0.09])
    axd2 = fig.add_axes([0.73, 0.05, 0.24, 0.09])
    for i, mod in enumerate(MODS):
        f = os.path.join(RES, "cost", f"cpu_cost_{mod}.json")
        if not os.path.exists(f):
            continue
        c = json.load(open(f))
        parts = [("head", c["train_head_s"], fk.GREEN), ("mechanisms and graph", c["train_graph_mech_s"], fk.SKY),
                 ("gate calibration", c["calibration_bounds_s"], fk.ORANGE)]
        left = 0
        for lab_, v, col in parts:
            axd1.barh(i, v, left=left, color=col, edgecolor="black", lw=1.0, height=0.6, label=lab_ if i == 0 else None)
            left += v
        k = c["verify_s_per_attribution"]
        mk, col = MOD_MK[mod]
        axd2.plot([int(x) for x in k], list(k.values()), color=col, marker=mk, ms=3.5, lw=1.2, mec="black", mew=0.8,
                  label=mod)
    axd1.set_yticks(range(3), MODS, fontsize=7)
    axd1.set_ylim(2.6, -0.6)
    axd1.set_xlabel("CPU seconds on 2 vCPUs (seed 20261208)")
    axd1.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, handlelength=1.2, columnspacing=0.8,
                borderaxespad=0.0)
    axd2.set_xscale("log")
    axd2.set_yscale("log")
    axd2.set_xticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    axd2.xaxis.set_minor_locator(plt.NullLocator())
    axd2.set_xlabel("Counterfactuals per test K")
    axd2.set_ylabel("s per attribution")
    axd2.legend(fontsize=7, loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, borderaxespad=0.0)
    for a_ in (axd1, axd2):
        st.tidy(a_)
    fig.text(0.01, 0.19, "d", fontsize=10, fontweight="bold")
    return st.save(fig, OUT, "Fig10_graph_provenance_privacy_cost")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if len(sys.argv) > 2:
        OUT = sys.argv[2]
    res = []
    for name, fn in (("fig7", fig7), ("fig8", fig8), ("fig9", fig9), ("fig10", fig10)):
        if which in ("all", name):
            res.append(fn())
    print(json.dumps(res, indent=1))
