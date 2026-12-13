# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5 Supplementary figures S2-S8 (Supplementary Fig. S1, the protocol schematic, is fig_s1_protocol.py).
Every plotted value is 'measured' (results/ and work/ outputs of the S5 run).
Usage: python -I s5_supp_figures.py <s2|s3|s4|s5|s6|s7|s8|all> [outdir]"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figkit as fk  # noqa: E402
from s5style import CM, mstyle, panel, save, tidy  # noqa: E402

ROOT = "/home/user/s5"
RES = os.path.join(ROOT, "results")
WORK = os.path.join(ROOT, "work", "v2")
SEEDS = [20261208 + k for k in range(5)]
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(RES, "figures")
QA = []


def roc(y, s):
    o = np.argsort(-s, kind="stable")
    y = np.asarray(y)[o]
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    return np.r_[0, fp / max(fp[-1], 1)], np.r_[0, tp / max(tp[-1], 1)]


# ------------------------------------------------------------------------------ S6 external checks (O2, D3)
def s6():
    fig = plt.figure(figsize=(16 * CM, 12.4 * CM))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.34, left=0.08, right=0.98, top=0.95, bottom=0.10)
    o2 = pd.read_csv(os.path.join(RES, "external", "O2_files_gap_tamper_scores.csv"))
    o2 = o2[o2.windows > 0]
    sm = pd.read_csv(os.path.join(RES, "external", "O2_gap_tamper_detection_summary.csv"))
    # (a) O2 ROC: recording-flag rule and mechanism NLL (mean over seeds)
    ax = fig.add_subplot(gs[0, 0])
    y = o2.positive.to_numpy()
    flags = o2[[c for c in o2.columns if c.startswith("flag_")]].sum(1).to_numpy(float)
    for sc, lab, col, ls, key in ((o2.nll_mean.to_numpy(float), "mechanism NLL (mean of 5 seeds)", fk.GREEN, "-",
                                   "mechanism NLL (mean over 5 seeds)"),
                                  (flags, "recording-flag rule", fk.ORANGE, (0, (4, 2)), "recording-flag rule (flag count)")):
        x_, y_ = roc(y, sc)
        r = sm[sm.detector == key].iloc[0]
        ax.plot(x_, y_, color=col, ls=ls, lw=1.2, label=f"{lab}\nAUC {r.auc:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]")
    ax.plot([0, 1], [0, 1], color=fk.GREY, lw=1.0, ls=":")
    ax.set_xlabel("false-positive rate (files without an anti-forensic label)")
    ax.set_ylabel("true-positive rate")
    ax.set_title(f"O2: {int(y.sum())} anti-forensic of {len(y)} files", loc="left")
    ax.legend(loc="lower right", fontsize=7, handlelength=1.6)
    tidy(ax)
    panel(ax, "a")
    # (b) O2 rule detection rate per labelled technique and false-flag rate
    ax = fig.add_subplot(gs[0, 1])
    rr = sm[sm.detector.str.startswith("rule ")].reset_index(drop=True)
    short = {"log clearing (T1685.005)": "log\nclearing", "logging disabled (T1685.001/T1685)": "logging\ndisabled",
             "timestomping (T1070.006)": "time-\nstomping", "any anti-forensic label": "any anti-\nforensic\nlabel"}
    labs = [short.get(d.replace("rule detection rate: ", ""), "no label\n(false\nflags)") for d in rr.detector]
    xs = np.arange(len(rr))
    ax.bar(xs, rr.auc, color=[fk.BLUE] * (len(rr) - 1) + [fk.GREY], edgecolor=fk.BLACK, lw=1.0, width=0.62)
    ax.errorbar(xs, rr.auc, yerr=[rr.auc - rr.ci_low, rr.ci_high - rr.auc], fmt="none", ecolor=fk.BLACK, lw=1.0)
    for x_, r in zip(xs, rr.itertuples()):
        ax.text(x_, 1.04, f"{r.n_positive}/{r.n_files}", ha="center", fontsize=7)
    ax.set_xticks(xs, labs, fontsize=7)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("share of files flagged by the rule")
    ax.set_title("O2: recording-flag rule per label (95% CP CI)", loc="left")
    tidy(ax)
    panel(ax, "b")
    # (c) D3 under the E1 intervention families: mean AP against rate (5 seeds)
    ax = fig.add_subplot(gs[1, 0])
    ds = pd.read_csv(os.path.join(RES, "external", "D3_interventions_attribution_summary.csv"))
    fams = [("clean", "clean"), ("clear", "log clearing"), ("disable", "logging disabled"), ("file_delete", "file deletion"),
            ("timestomp", "timestomping (simulated)"), ("missing", "missingness")]
    cols = [fk.BLACK, fk.VERMILLION, fk.ORANGE, fk.PURPLE, fk.SKY, fk.GREY]
    for model, ls, mk in (("cmt", "-", "o"), ("LightGBM", (0, (4, 2)), "D")):
        q = ds[ds.model == model]
        base = q[q.family == "clean"].mean_ap_mean.mean()
        for (f, flab), c in zip(fams[1:], cols[1:]):
            g = q[q.family == f].groupby("rate").mean_ap_mean.mean()
            x_ = np.r_[0.0, g.index.to_numpy()]
            ax.plot(x_, np.r_[base, g.to_numpy()], color=c, ls=ls, marker=mk, ms=3, lw=1.0,
                    label=flab if model == "cmt" else None)
    ax.plot([], [], color=fk.BLACK, ls="-", marker="o", ms=3, lw=1.0, label="CausalMal-TraceX")
    ax.plot([], [], color=fk.BLACK, ls=(0, (4, 2)), marker="D", ms=3, lw=1.0, label="LightGBM (R0)")
    ax.set_xlabel("intervention rate")
    ax.set_ylabel("mean average precision (24 heads)")
    ax.set_title("D3 cross-source records (n = 78) under interventions", loc="left")
    ax.set_ylim(0, None)
    ax.legend(ncol=2, fontsize=7, loc="lower left", handlelength=2.2, columnspacing=0.8)
    tidy(ax)
    panel(ax, "c")
    # (d) D3 gap and tamper detection (mechanism NLL, changed records vs their clean copies, rate 0.5)
    ax = fig.add_subplot(gs[1, 1])
    td = pd.read_csv(os.path.join(RES, "external", "D3_tamper_detection_by_seed.csv"))
    order = ["clear", "disable", "file_delete", "timestomp"]
    names = {"clear": "log clearing", "disable": "logging\ndisabled", "file_delete": "file\ndeletion",
             "timestomp": "timestomping\n(simulated)"}
    for k, f in enumerate(order):
        g = td[td.family == f]
        ax.scatter(np.full(len(g), k) + np.linspace(-0.12, 0.12, len(g)), g.auc, s=12, color=fk.GREEN, zorder=3)
        ax.errorbar(k + 0.28, g.auc.mean(), yerr=[[g.auc.mean() - g.ci_low.mean()], [g.ci_high.mean() - g.auc.mean()]],
                    fmt="s", color=fk.BLACK, ms=4, lw=1.0)
        ax.text(k, 1.02, f"n = {int(g.n_changed.iloc[0])}", ha="center", fontsize=7)
    ax.axhline(0.5, color=fk.GREY, lw=1.0, ls=":")
    ax.set_xticks(range(len(order)), [names[f] for f in order])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("ROC-AUC (mechanism NLL)")
    ax.set_title("D3: tamper detection, rate 0.5 (dots: seeds)", loc="left")
    tidy(ax)
    panel(ax, "d")
    QA.append(save(fig, OUT, "SuppFigS6_external_checks"))


# ------------------------------------------------------------------------------ S7 cross-platform check
def s7():
    fig = plt.figure(figsize=(16 * CM, 6.6 * CM))
    gs = fig.add_gridspec(1, 3, wspace=0.42, left=0.07, right=0.99, top=0.86, bottom=0.22)
    df = pd.read_csv(os.path.join(RES, "external", "Linux_crossplatform_check_by_seed.csv"))
    ax = fig.add_subplot(gs[0, 0])
    plats = ["Windows (D1 test)", "Linux (D1 sysmon:linux)"]
    for j, (model, key) in enumerate((("CausalMal-TraceX", "cmt"), ("LightGBM (R0)", "LightGBM"))):
        lab, col, mk, _ = mstyle(key)
        for i, p in enumerate(plats):
            g = df[(df.model == model) & (df.platform == p)]
            ratio = g.mean_ap / g.prevalence_mean
            x_ = i + (j - 0.5) * 0.3
            ax.scatter(np.full(len(g), x_), ratio, s=10, color=col, marker=mk, alpha=0.7)
            ax.errorbar(x_ + 0.08, ratio.mean(), yerr=ratio.std(ddof=1), fmt=mk, color=fk.BLACK, mfc=col, ms=4, lw=1.0,
                        label=lab if i == 0 else None)
    ax.axhline(1, color=fk.GREY, lw=1.0, ls=":")
    ax.set_xticks([0, 1], ["Windows\n(D1 test, n = 329)", "Linux\n(D1, n = 116)"])
    ax.set_ylabel("mean AP / label prevalence")
    ax.set_ylim(0, None)
    ax.legend(fontsize=7, loc="center", bbox_to_anchor=(0.70, 0.84), handletextpad=0.3)
    ax.set_title("technique ranking (dots: seeds)", loc="left")
    tidy(ax)
    panel(ax, "a")
    ax = fig.add_subplot(gs[0, 1])
    for j, (model, key) in enumerate((("CausalMal-TraceX", "cmt"), ("LightGBM (R0)", "LightGBM"))):
        lab, col, mk, _ = mstyle(key)
        for i, p in enumerate(plats):
            g = df[(df.model == model) & (df.platform == p)]
            x_ = i + (j - 0.5) * 0.3
            ax.scatter(np.full(len(g), x_), g.hit_at_1_labelled, s=10, color=col, marker=mk, alpha=0.7)
            ax.errorbar(x_ + 0.08, g.hit_at_1_labelled.mean(), yerr=g.hit_at_1_labelled.std(ddof=1), fmt=mk,
                        color=fk.BLACK, mfc=col, ms=4, lw=1.0)
    ax.set_xticks([0, 1], ["Windows", "Linux"])
    ax.set_ylabel("hit@1 (records with a head label)")
    ax.set_ylim(0, None)
    ax.set_title("top-ranked technique correct", loc="left")
    tidy(ax)
    panel(ax, "b")
    ax = fig.add_subplot(gs[0, 2])
    g = df[(df.model == "CausalMal-TraceX") & (df.platform == plats[1])].reset_index(drop=True)
    xs = np.arange(len(g))
    ax.bar(xs - 0.18, g.attributions, width=0.36, color=fk.BLUE, edgecolor=fk.BLACK, lw=1.0, label="attributions made")
    ax.bar(xs + 0.18, g.gate_passed, width=0.36, color="white", edgecolor=fk.BLACK, lw=1.0, hatch="////",
           label="passed the gate")
    ax.set_xticks(xs, [str(s)[-2:] for s in g.seed])
    ax.set_xlabel("seed (2026120x)")
    ax.set_ylabel("count on 116 Linux records")
    ax.set_ylim(0, max(200, g.attributions.max() * 1.45))
    ax.legend(fontsize=7, loc="upper right")
    ax.set_title("attributions on Linux records", loc="left")
    tidy(ax)
    panel(ax, "c")
    QA.append(save(fig, OUT, "SuppFigS7_cross_platform_check"))

MODS = ("E1", "E2", "E3")
TEMP = "Temporal test (all periods)"
TARGET = {"E1": "E1 technique (D1)", "E2": "E2 family (D2)", "E3": "E3 family (D4)"}
ORDER = ["cmt", "cmt_noinv", "cmt_nocf", "deep0", "LightGBM", "XGBoost", "LogReg", "MLP", "TorchMLP", "VREx", "NOTEARS-MB"]


# ------------------------------------------------------------------------------ S2 seed variance and learning curves
SHORT = {"cmt": "CausalMal-TraceX", "cmt_noinv": "λ_inv = 0", "cmt_nocf": "λ_cf = 0", "deep0": "deep head (R0)",
         "LightGBM": "LightGBM (R0)", "XGBoost": "XGBoost (R0)", "LogReg": "logistic regr. (R0)", "MLP": "MLP (R0)",
         "TorchMLP": "Torch MLP (R0)", "VREx": "V-REx (R2)", "NOTEARS-MB": "NOTEARS-MB (R2)"}


def s2():
    fig = plt.figure(figsize=(16 * CM, 20 * CM))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.15, 1.6], hspace=0.28, left=0.165, right=0.985, top=0.965, bottom=0.08)
    gs = outer[0].subgridspec(1, 3, wspace=0.3)
    gb = outer[1].subgridspec(2, 3, hspace=0.12, wspace=0.5)
    for k, mod in enumerate(MODS):
        ax = fig.add_subplot(gs[0, k])
        f = os.path.join(RES, "attribution", f"{mod}_attribution_metrics.csv")
        a = pd.read_csv(f)
        a = a[(a.set == TEMP) & (a.metric == "macro_f1")].set_index("model")
        ms = [m for m in ORDER if m in a.index]
        for i, m in enumerate(ms):
            v = np.array([float(x) for x in str(a.loc[m, "seed_values"]).split(";") if x not in ("", "nan")])
            lab, col, mk, _ = mstyle(m)
            ax.scatter(v, np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), s=10, color=col, marker=mk,
                       edgecolor="black", linewidth=1.0, zorder=3)
            ax.plot([v.mean()] * 2, [i - 0.32, i + 0.32], color="black", lw=1.2)
        ax.set_yticks(range(len(ms)), [SHORT.get(m, m) if k == 0 else "" for m in ms], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlim(left=0)
        ax.set_xlabel("Macro-F1, temporal test")
        ax.set_title(TARGET[mod], loc="left", fontsize=7.5)
        tidy(ax)
        if k == 0:
            panel(ax, "a", x=-0.62)
    lc = pd.read_csv(os.path.join(RES, "supplementary", "learning_curves.csv"))
    for k, mod in enumerate(MODS):
        h = lc[(lc.modality == mod) & (lc.block == "head")]
        ax = fig.add_subplot(gb[0, k])
        ax2 = fig.add_subplot(gb[1, k], sharex=ax)
        for s_, g in h.groupby("seed"):
            ax.plot(g.epoch, g.val_score, color=fk.GREEN, lw=1.0, alpha=0.85)
            ax2.plot(g.epoch, g.val_loss, color=fk.GREY, lw=1.0)
            r = g[g.epoch == int(g.best_epoch.iloc[0])]
            if len(r):
                ax.scatter(r.epoch, r.val_score, s=16, color=fk.VERMILLION, edgecolor="black", linewidth=1.0, zorder=3)
                ax2.scatter(r.epoch, r.val_loss, s=16, color=fk.VERMILLION, edgecolor="black", linewidth=1.0, zorder=3)
        ax.set_ylabel(("Validation mean AP" if mod == "E1" else "Validation macro-F1"), fontsize=7)
        ax2.set_ylabel("Validation loss", fontsize=7)
        ax2.set_xlabel("Epoch (attribution head)")
        ax.tick_params(labelbottom=False)
        ax.set_title(TARGET[mod] + ", 5 seeds", loc="left", fontsize=7.5)
        tidy(ax)
        tidy(ax2)
        if k == 0:
            panel(ax, "b", x=-0.5)
            panel(ax2, "c", x=-0.5)
    h = [plt.Line2D([], [], color=fk.GREEN, lw=1.0, label="validation score (one line per seed)"),
         plt.Line2D([], [], color=fk.GREY, lw=1.0, label="validation loss"),
         plt.Line2D([], [], marker="o", color=fk.VERMILLION, mec="black", ls="", ms=4, label="selected epoch")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=7, bbox_to_anchor=(0.55, 0.0), frameon=False)
    QA.append(save(fig, OUT, "SuppFigS2_seed_variance_learning_curves"))


# ------------------------------------------------------------------------------ S3 sensitivity: K, edge threshold, window
def s3():
    W, H = 16.0, 9.0
    fig = plt.figure(figsize=(W * CM, H * CM))

    def axc(x0, y0, w, h):                                                         # axes from centimetres
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])
    mk = {"E1": ("o", fk.BLACK), "E2": ("s", fk.ORANGE), "E3": ("D", fk.PURPLE)}
    ks = pd.read_csv(os.path.join(RES, "verification", "K_sweep.csv"))
    ax = axc(1.35, 3.0, 3.9, 4.9)
    for mod in MODS:
        g = ks[(ks.modality == mod) & (ks.method == "gate off")].groupby("K")
        y = g.s_a_mean.mean()
        ax.plot(y.index, y.to_numpy(), color=mk[mod][1], marker=mk[mod][0], ms=4, lw=1.2, label=mod)
        f = g.FVR.mean()
        ax.plot(f.index, f.to_numpy(), color=mk[mod][1], marker=mk[mod][0], ms=4, lw=1.0, ls=(0, (3, 2)), mfc="white")
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 5, 10, 20], ["2", "5", "10", "20"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("donors K")
    ax.set_ylabel("mean s_a (solid); FVR without gate (dashed)")
    ax.set_ylim(0, 1.02)
    ax.set_title("number of donors", loc="left")
    tidy(ax)
    panel(ax, "a")
    h_mod = ax.get_legend_handles_labels()
    ws = pd.read_csv(os.path.join(RES, "verification", "edge_threshold_sweep.csv"))
    ax = axc(6.6, 3.0, 3.9, 4.9)
    for mod in MODS:
        g = ws[(ws.modality == mod) & (ws.method == "gate off")].groupby("edge_threshold")
        y = g.s_a_mean.mean()
        ax.plot(y.index, y.to_numpy(), color=mk[mod][1], marker=mk[mod][0], ms=4, lw=1.2)
        b = g.bounds_used_share.mean()
        ax.plot(b.index, b.to_numpy(), color=mk[mod][1], marker=mk[mod][0], ms=4, lw=1.0, ls=(0, (3, 2)), mfc="white")
    ax.axvline(0.3, color=fk.GREY, lw=1.0, ls=":")
    ax.set_xlabel("edge threshold ω")
    ax.set_ylabel("mean s_a (solid); share with bounds (dashed)")
    ax.set_ylim(0, 1.02)
    ax.set_title("graph sparsity", loc="left")
    tidy(ax)
    panel(ax, "b")
    fig.legend(*h_mod, loc="upper center", ncol=3, bbox_to_anchor=(5.9 / W, 1.55 / H), fontsize=7,
               handletextpad=0.4, columnspacing=1.6)
    ax = axc(11.85, 3.0, 3.9, 4.9)
    wl = pd.read_csv(os.path.join(RES, "supplementary", "window_length_sensitivity.csv")).sort_values("window_s")
    x = np.arange(len(wl))
    for col_, lab, c, m_ in (("Temporal test | pr_auc", "mean AP, temporal test", fk.GREEN, "o"),
                             ("ID (calibration split) | pr_auc", "mean AP, ID", fk.BLUE, "s"),
                             ("Temporal test | macro_f1", "macro-F1, temporal test", fk.ORANGE, "D")):
        if col_ in wl:
            ax.plot(x, wl[col_], color=c, marker=m_, ms=4, lw=1.2, label=lab)
    ax.set_xticks(x, [f"{int(w)} s" for w in wl.window_s])
    ax.set_xlim(-0.3, len(wl) - 0.7)
    ax.set_xlabel("E1 window length (seed 20261208)")
    ax.set_ylabel("score")
    ax.set_ylim(0, None)
    ax.set_title("window length", loc="left")
    fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(11.2 / W, 1.75 / H), fontsize=7,
               handletextpad=0.4)
    tidy(ax)
    panel(ax, "c")
    QA.append(save(fig, OUT, "SuppFigS3_sensitivity_K_sparsity_window"))


# ------------------------------------------------------------------------------ S4 per-technique, per-family, per-group
def s4():
    pc = pd.read_csv(os.path.join(RES, "supplementary", "per_technique_family_results.csv"))
    pg = pd.read_csv(os.path.join(RES, "supplementary", "per_group_plugin_verification.csv"))
    fig = plt.figure(figsize=(16 * CM, 23 * CM))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.45, 1.0], hspace=0.3, left=0.105, right=0.985, top=0.94, bottom=0.13)
    top = outer[0].subgridspec(1, 3, wspace=0.7)
    for k, mod in enumerate(MODS):
        ax = fig.add_subplot(top[0, k])
        g = pc[pc.modality == mod]
        models = list(dict.fromkeys(g.model))
        models = ["cmt"] + [m for m in models if m != "cmt"]
        cls = g[g.model == "cmt"].sort_values("n_test", ascending=False).head(25)
        names = cls["class"].tolist()
        y = np.arange(len(names))
        for j, m in enumerate(models):
            gg = g[g.model == m].set_index("class").reindex(names)
            col = mstyle("cmt")[1] if m == "cmt" else "white"
            ax.barh(y + (j - 0.5) * 0.4, gg.f1_mean, height=0.38, color=col, edgecolor="black", lw=1.0,
                    hatch=None if m == "cmt" else "////")
        ax.set_yticks(y, [f"{n} ({int(c)})" for n, c in zip(names, cls.n_test)], fontsize=7)
        ax.set_ylim(len(names) - 0.4, -0.6)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1.0])
        ax.set_xlabel("F1 per class (mean of seeds)")
        ax.set_title(TARGET[mod] + (", 25 largest" if (g.model == "cmt").sum() > 25 else ""), loc="left", fontsize=7.5)
        tidy(ax)
        panel(ax, "abc"[k], x={"E1": -0.47, "E2": -0.75}.get(mod, -0.55))
    h = [plt.Rectangle((0, 0), 1, 1, fc=mstyle("cmt")[1], ec="black", lw=1.0, label="CausalMal-TraceX"),
         plt.Rectangle((0, 0), 1, 1, fc="white", ec="black", lw=1.0, hatch="////",
                       label="best baseline on validation (E1: logistic regression; E2, E3: V-REx)")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.55, 0.998), frameon=False)
    ax = fig.add_subplot(outer[1])
    xt, xs, mids = [], 0, []
    for mod in MODS:
        g = pg[pg.modality == mod].sort_values("share_best", ascending=False)
        x = np.arange(len(g)) + xs
        ax.bar(x - 0.2, g.share_best, width=0.4, color=fk.BLUE, edgecolor="black", lw=1.0,
               label="share as best-supported group" if mod == "E1" else None)
        ax.bar(x + 0.2, g.cited_share, width=0.4, color="white", edgecolor="black", lw=1.0, hatch="////",
               label="share cited among the top 3" if mod == "E1" else None)
        xt += [str(n).replace("_", " ") for n in g.group] + [""]
        mids.append((xs + (len(g) - 1) / 2, mod))
        xs += len(g) + 1
    ax.set_xticks(range(len(xt)), xt, rotation=90, fontsize=7)
    ax.set_xlim(-0.8, len(xt) - 1.2)
    ax.set_ylim(0, 1.08)
    for xm, mod in mids:
        ax.text(xm, 1.03, {"E1": "E1 activity groups", "E2": "E2 plugin groups", "E3": "E3 feature blocks"}[mod],
                ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("Share of test attributions (all seeds)")
    ax.legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.0, 0.95))
    tidy(ax)
    panel(ax, "d", x=-0.05)
    QA.append(save(fig, OUT, "SuppFigS4_per_technique_family_group"))


# ------------------------------------------------------------------------------ S5 leakage (P6) and de-duplication
def s5():
    fig = plt.figure(figsize=(16 * CM, 13.5 * CM))
    ga = fig.add_gridspec(1, 1, left=0.2, right=0.97, top=0.93, bottom=0.6)
    gb = fig.add_gridspec(1, 1, left=0.1, right=0.97, top=0.44, bottom=0.17)
    ax = fig.add_subplot(ga[0, 0])
    runs = pd.read_csv(os.path.join(RES, "leakage", "p6_e1_rerandomisation_runs.csv"))
    tg = list(dict.fromkeys(runs.target))
    for i, t in enumerate(tg):
        g = runs[runs.target == t]
        ax.scatter(g.auc, np.full(len(g), i) + np.linspace(-0.15, 0.15, len(g)), s=10, color=fk.BLUE, zorder=3)
        for r in g.itertuples():
            ax.plot([r.lo, r.hi], [i, i], color=fk.GREY, lw=1.0, alpha=0.5)
    ax.axvspan(0.45, 0.55, color=fk.GREEN, alpha=0.15, lw=0)
    ax.axvline(0.5, color="black", lw=1.0, ls=":")
    lab = {"anti_forensic_label": "anti-forensic label"}
    ax.set_yticks(range(len(tg)), [lab.get(t, t.replace("_", " ")) for t in tg], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Artefact-only ROC-AUC (dots: 10 re-randomisations; lines: DeLong 95% CI)")
    ax.set_title("E1 intervention leakage (P6), re-randomised split", loc="left")
    tidy(ax)
    panel(ax, "a", x=-0.235)
    ax = fig.add_subplot(gb[0, 0])
    nd = pd.read_csv(os.path.join(RES, "supplementary", "near_duplicate_analysis.csv"))
    names = {"all test records": "all test records", "without near-duplicates": "without\nnear-duplicates",
             "near-duplicates only": "near-duplicates\nonly"}
    ticks, x0 = [], 0.0
    for key, g in nd[nd.model == "cmt"].groupby("modality"):
        xs = []
        for j, sub in enumerate(("all test records", "without near-duplicates", "near-duplicates only")):
            r = g[g.subset == sub]
            if not len(r):
                continue
            r = r.iloc[0]
            x = x0 + j
            ax.bar(x, r.macro_f1_mean, width=0.7, color=[fk.BLUE, "white", fk.GREY][j], edgecolor="black", lw=1.0,
                   hatch="////" if j == 1 else None)
            ax.errorbar(x, r.macro_f1_mean, yerr=r.macro_f1_sd, fmt="none", ecolor="black", lw=1.0, capsize=2)
            ticks.append((x, f"{names[sub]}\nn = {int(r.n):,}"))
            xs.append(x)
        share = g.share_near_duplicates.iloc[0] * 100
        txt = {"E2": f"E2 family (D2): {share:.1f}% near-duplicates", "E3": f"E3 family (D4): {share:.1f}% near-duplicates"}[key]
        ax.text(np.mean(xs), -0.42, txt, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5)
        x0 += len(xs) + 0.8
    ax.set_xticks([t for t, _ in ticks], [l for _, l in ticks], fontsize=7)
    ax.set_ylabel("Macro-F1, CausalMal-TraceX")
    ax.set_ylim(0, 0.3)
    ax.set_title("Test records that are near-duplicates of a training record (de-duplication)", loc="left")
    tidy(ax)
    panel(ax, "b", x=-0.09)
    QA.append(save(fig, OUT, "SuppFigS5_leakage_deduplication"))


# ------------------------------------------------------------------------------ S8 learned graph structure (E2, E3)
def s8():
    st_ = pd.read_csv(os.path.join(RES, "supplementary", "graph_edge_stability.csv"))
    fig = plt.figure(figsize=(16 * CM, 8.4 * CM))
    boxes = ((0.17, 0.47), (0.635, 0.895))
    for k, mod in enumerate(("E2", "E3")):
        ax = fig.add_subplot(fig.add_gridspec(1, 1, left=boxes[k][0], right=boxes[k][1], top=0.89, bottom=0.27)[0, 0])
        g = st_[st_.modality == mod]
        groups = sorted(set(g.src_group) | set(g.dst_group))
        M = np.full((len(groups), len(groups)), np.nan)
        for r in g.groupby(["src_group", "dst_group"]).stability.max().reset_index().itertuples():
            M[groups.index(r.src_group), groups.index(r.dst_group)] = r.stability
        im = ax.imshow(np.nan_to_num(M), cmap="Blues", vmin=0, vmax=1)
        names = [x.replace("_", " ") for x in groups]
        ax.set_xticks(range(len(groups)), names, rotation=90, fontsize=7)
        ax.set_yticks(range(len(groups)), names, fontsize=7)
        ax.set_xlabel("effect group")
        if k == 0:
            ax.set_ylabel("cause group")
        jac = g.node_edge_jaccard_mean_over_seed_pairs.iloc[0] if len(g) else np.nan
        ax.set_title(f"{mod} {'plugin groups' if mod == 'E2' else 'feature blocks'} (Jaccard {jac:.2f})",
                     loc="left", fontsize=7.5)
        panel(ax, "ab"[k], x=-0.52 if k == 0 else -0.62)
    cax = fig.add_axes([0.915, 0.3, 0.012, 0.56])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("share of seeds with the edge", fontsize=7)
    cb.ax.tick_params(labelsize=7, width=1.0)
    cb.outline.set_linewidth(1.0)
    QA.append(save(fig, OUT, "SuppFigS8_learned_graphs_E2_E3"))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"s2": s2, "s3": s3, "s4": s4, "s5": s5, "s6": s6, "s7": s7, "s8": s8}
    for k, f in fns.items():
        if which in (k, "all"):
            f()
    for q in QA:
        print(json.dumps(q))
