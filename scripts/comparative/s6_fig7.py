# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Fig. 7 with the S6 comparison panel: the S5 figure (same data, styles and statistics) with the published methods
reproduced from public code added to panel c (DiCE on all 403 incidents and 5 seeds; TARNet from CATENets) and to
panel d (V-REx from DomainBed; NOTEARS from the authors' code with the Markov-blanket classifier; LightGBM in the
MOTIF benchmark configuration, E3 only), below a divider labelled 'public code'. Panels a, b and e are unchanged.
Usage: python -I s6_fig7.py <outdir>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

sys.path.insert(0, os.path.join(K.S5CODE, "plots"))
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import figkit as fk  # noqa: E402
import s5_figures as F5  # noqa: E402
import s5style as st  # noqa: E402
from causalmal_tracex.s5.common import RES, WORK  # noqa: E402
from causalmal_tracex.s5.datasets import family_of, set_names  # noqa: E402

CMP = os.path.join(K.RES, "comparison")
PUBLIC_D = [("VREx-DomainBed", "V-REx (DomainBed public code)"), ("NOTEARS-authors-MB", "NOTEARS + MB (authors' code)"),
            ("LightGBM-MOTIF", "LightGBM (MOTIF public code)")]


def fig7(outdir):
    best_r0, best_bl = F5.sel()
    W, H = 16.0, 23.5
    fig = plt.figure(figsize=(W * st.CM, H * st.CM))

    def axc(x0, y0, w, h):
        return fig.add_axes([x0 / W, y0 / H, w / W, h / H])

    def letter(x, y, s):
        fig.text(x / W, y / H, s, fontsize=10, fontweight="bold", va="bottom", ha="left")

    fam = [("best R0 (correlational)", None, fk.ORANGE, "D"), ("V-REx (invariant)", "VREx", fk.SKY, "P"),
           ("CausalMal-TraceX", "cmt", fk.GREEN, "o")]
    # (a) unchanged from S5
    boxes = {"E1": (1.2, 4.85), "E2": (6.75, 4.2), "E3": (11.65, 4.2)}
    for k, mod in enumerate(F5.MODS):
        x0, w = boxes[mod]
        ax = axc(x0, 19.15, w, 3.25)
        B = F5.boot(mod)
        names = set_names(mod)
        setts = [("ID", F5.ID), ("Temporal", F5.TEMP)] + ([("Cross-\nsource", "Cross-source D3")] if mod == "E1" else []) + \
                [("Nuisance", [n for n in names if family_of(n) == "nuisance"]),
                 ("Anti-\nforensic", [n for n in names if family_of(n) != "nuisance"])]
        for j, (lab, m, col, mk) in enumerate(fam):
            m = m or best_r0[mod]
            for i, (sl, s) in enumerate(setts):
                if isinstance(s, list):
                    arrs = [F5.sm(B, n, m) for n in s if F5.sm(B, n, m) is not None]
                    if not arrs:
                        continue
                    a = np.mean(arrs, 0)
                else:
                    a = F5.sm(B, s, m)
                    if a is None:
                        continue
                p, lo, hi = F5.pci(a)
                F5.eb(ax, i + (j - 1) * 0.22, p, lo, hi, col, mk, label=lab if (i == 0 and k == 0) else None)
        ax.set_xticks(range(len(setts)), [s for s, _ in setts], fontsize=7)
        ax.set_xlim(-0.35, len(setts) - 0.65)
        ax.set_ylim(bottom=0)
        if k == 0:
            ax.set_ylabel("Macro-F1")
        ax.set_title(F5.TARGET[mod], fontsize=7.5, pad=3)
        st.tidy(ax)
        if k == 0:
            h_a = ax.get_legend_handles_labels()
    fig.legend(*h_a, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(8.5 / W, 23.45 / H),
               handletextpad=0.3, columnspacing=1.5)
    letter(0.1, 22.95, "a")
    # (b) unchanged from S5
    ax = axc(1.2, 13.55, 2.6, 3.75)
    br = pd.read_csv(os.path.join(RES, "tests", "base_rate_pr_auc.csv"))
    br = br[br.base_rate == 0.01]
    for i, mod in enumerate(("E1", "E2")):
        for j, (lab, m, col, mk) in enumerate(fam):
            m = m or best_r0[mod]
            r = br[(br.modality == mod) & (br.model == m)]
            if len(r):
                r = r.iloc[0]
                F5.eb(ax, i + (j - 1) * 0.22, r.pr_auc, r.lo, r.hi, col, mk)
    ax.set_xticks([0, 1], ["E1\ntechnique", "E2\nmalicious"], fontsize=7)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("PR-AUC at 1% base rate")
    ax.set_title("Base-rate streams", fontsize=7.5, pad=3)
    st.tidy(ax)
    letter(0.1, 17.75, "b")
    # (c) P3 with the public-code DiCE and TARNet rows
    ax = axc(7.3, 13.55, 5.0, 3.75)
    p3 = pd.read_csv(os.path.join(CMP, "S6_P3_causal_attribution_precision.csv"))
    order = ["IE (CausalMal-TraceX)", "IE (empty graph)", "IE (full graph)", "Occlusion (no SCM)", "Integrated Gradients",
             "TreeSHAP", "DiCE", "TARNet", "DiCE (public code)", "TARNet (public code)"]
    order = [o for o in order if o in set(p3.method)]
    colm = {"IE (CausalMal-TraceX)": fk.GREEN, "IE (empty graph)": "#5FB89A", "IE (full graph)": "#8CCFB8",
            "Occlusion (no SCM)": fk.GREY, "Integrated Gradients": fk.SKY, "TreeSHAP": fk.ORANGE, "DiCE": fk.PURPLE,
            "TARNet": fk.YELLOW, "DiCE (public code)": fk.PURPLE, "TARNet (public code)": fk.YELLOW}
    for i, mth in enumerate(order):
        for met, mk, off, mfc in (("hit1", "o", -0.17, None), ("prec3", "s", 0.17, "white")):
            r = p3[(p3.method == mth) & (p3.metric == met)]
            if len(r):
                r = r.iloc[0]
                F5.eb(ax, i + off, r.value, r.ci_lo, r.ci_hi, colm[mth], mk, horizontal=True, mfc=mfc or colm[mth], ms=3.4)
    parts = sorted(f for f in os.listdir(os.path.join(WORK, "p3")) if f.endswith(f"_s{K.SEED0}.csv.gz"))
    ntrue = pd.concat([pd.read_csv(os.path.join(WORK, "p3", f)) for f in parts]).drop_duplicates("record").n_true.mean()
    ax.axvline(ntrue / 12, color="black", ls=":", lw=1.0)
    hh = p3[p3.metric == "hit1"].set_index("method")
    ylab = {"IE (CausalMal-TraceX)": "IE, CausalMal-TraceX", "IE (empty graph)": "IE, empty graph",
            "IE (full graph)": "IE, full graph", "DiCE (public code)": "DiCE (public code)",
            "TARNet (public code)": "TARNet (CATENets code)"}

    def lab_c(o):
        base = ylab.get(o, o)
        n, s = int(hh.loc[o, "n_records"]), int(hh.loc[o, "seeds"])
        if o == "DiCE":
            return f"DiCE ({s} seeds, {n})"
        return base + (f" ({s} seeds)" if s < 5 else "")
    ax.set_yticks(range(len(order)), [lab_c(o) for o in order], fontsize=7)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, 0.4)
    npub = sum(1 for o in order if "public code" in o)
    if npub:
        ax.axhline(len(order) - npub - 0.5, color="black", lw=1.0, ls="-")
    ax.set_xlabel("Share of records (semi-synthetic test)")
    hc = [plt.Line2D([], [], marker="o", color=fk.GREY, mec="black", ls="", ms=3.4, label="hit@1"),
          plt.Line2D([], [], marker="s", color="black", mfc="white", mec="black", ls="", ms=3.4, label="precision@3"),
          plt.Line2D([], [], color="black", ls=":", lw=1.0, label=f"random ranking ({ntrue / 12:.2f})")]
    fig.legend(handles=hc, loc="upper left", bbox_to_anchor=(12.5 / W, 17.3 / H), fontsize=7, handletextpad=0.4,
               handlelength=1.6)
    st.tidy(ax)
    letter(4.4, 17.75, "c")
    # (d) all S5 models plus the reproduced published methods
    s5models = ["cmt", "cmt_noinv", "cmt_nocf", "deep0", "LightGBM", "XGBoost", "LogReg", "MLP", "VREx", "NOTEARS-MB"]
    s6m = pd.read_csv(os.path.join(CMP, "S6_reproduced_attribution_metrics.csv"))
    rows = [(m, st.mstyle(m)[0]) for m in s5models] + PUBLIC_D
    for c, (met, xl, x0, w) in enumerate((("macro_f1", "Macro-F1, temporal test", 4.6, 5.0),
                                          ("tpr_fpr1", "TPR at FPR = 1%, temporal test", 10.4, 5.2))):
        ax = axc(x0, 7.35, w, 4.55)
        for mod in F5.MODS:
            a = pd.read_csv(os.path.join(RES, "attribution", f"{mod}_attribution_metrics.csv"))
            a = a[(a.set == F5.TEMP) & (a.metric == met)].set_index("model")
            b = s6m[(s6m.modality == mod) & (s6m.set == F5.TEMP) & (s6m.metric == met)].set_index("model")
            mk, col = F5.MOD_MK[mod]
            for i, (m, _) in enumerate(rows):
                src = a if m in a.index else (b if m in b.index else None)
                if src is None:
                    continue
                r = src.loc[m]
                F5.eb(ax, i + {"E1": -0.24, "E2": 0, "E3": 0.24}[mod], r.value, r.ci_lo, r.ci_hi, col, mk,
                      horizontal=True, ms=3.2, label=(mod if (i == 0 and c == 0) else None))
        ax.set_yticks(range(len(rows)), [lab if c == 0 else "" for _, lab in rows], fontsize=7)
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.set_xlim(left=0)
        ax.axhline(len(s5models) - 0.5, color="black", lw=1.0)
        ax.set_xlabel(xl)
        st.tidy(ax)
        if c == 0:
            h_d = ax.get_legend_handles_labels()
    fig.legend(*h_d, loc="lower right", ncol=3, bbox_to_anchor=(15.6 / W, 11.95 / H), fontsize=7, handletextpad=0.3,
               columnspacing=1.2)
    letter(0.1, 12.15, "d")
    # (e) unchanged from S5 (compressed)
    ax = axc(5.85, 0.95, 9.75, 5.0)
    rows_e = []
    for mod in F5.MODS:
        B = F5.boot(mod)
        for n in set_names(mod):
            if not n.endswith("@0.5") or family_of(n) == "nuisance":
                continue
            for m, col, mk in ((best_r0[mod], fk.ORANGE, "D"), ("cmt", fk.GREEN, "o")):
                a, c0 = F5.sm(B, n, m), F5.sm(B, "clean@set_index", m)
                if a is None or c0 is None:
                    continue
                p, lo, hi = F5.pci(a - c0)
                rows_e.append((mod, n, m, p, lo, hi, col, mk))
    labs = []
    for mod, n, *_ in rows_e:
        if (mod, n) not in labs:
            labs.append((mod, n))
    for mod, n, m, p, lo, hi, col, mk in rows_e:
        i = labs.index((mod, n))
        F5.eb(ax, i + (0.17 if m == "cmt" else -0.17), p, lo, hi, col, mk, horizontal=True, ms=3.4)
    ax.axvline(0, color="black", lw=1.0)
    groups = []
    for i, (mod, n) in enumerate(labs):
        fam_ = n.split("@")[0].split(":")[0]
        if not groups or groups[-1][0] != (mod, fam_):
            groups.append(((mod, fam_), []))
        groups[-1][1].append(i)
    ax.set_yticks(range(len(labs)), [F5.intervention_variant(n) for _, n in labs], fontsize=7)
    ax.set_ylim(len(labs) - 0.5, -0.5)
    for (mod, fam_), idx in groups:
        y0, y1 = ax.transData.transform([(0, idx[0] - 0.38), (0, idx[-1] + 0.38)])[:, 1] / fig.bbox.height
        ym = (y0 + y1) / 2
        fig.add_artist(plt.Line2D([3.5 / W] * 2, [y0, y1], color="black", lw=1.0))
        lab = f"{mod} {F5.FAM_NAME.get(fam_, fam_)}"
        ids = F5.attack_ids(fam_)
        fig.text(0.3 / W, ym, f"{lab}\n{ids}" if len(idx) > 1 else f"{lab} {ids}", fontsize=7, va="center",
                 ha="left", linespacing=1.1)
    ax.set_xlabel("Change in macro-F1 against the clean copies of the same records (intervention rate 0.5)")
    h = [plt.Line2D([], [], marker="D", color=fk.ORANGE, mec="black", ls="", ms=3.4, label="best R0 (correlational)"),
         plt.Line2D([], [], marker="o", color=fk.GREEN, mec="black", ls="", ms=3.4, label="CausalMal-TraceX")]
    ax.legend(handles=h, loc="lower left", ncol=1, fontsize=7, handletextpad=0.3, frameon=False)
    st.tidy(ax)
    letter(0.1, 6.1, "e")
    return st.save(fig, outdir, "Fig7_attribution_shortcuts_comparison")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(K.RES, "figures")
    os.makedirs(out, exist_ok=True)
    rep = fig7(out)
    print(rep)
    fm = [e for e in ("pdf", "eps", "png", "tiff") if os.path.exists(os.path.join(out, f"{rep['figure']}.{e}"))]
    pd.DataFrame([{"figure": rep["figure"], "width_cm": rep["width_cm"], "height_cm": rep["height_cm"],
                   "min_font_pt": rep["min_font_pt"], "min_line_pt": rep["min_line_pt"], "text_overlap_check": "yes",
                   "n_problems": rep["n_problems"], "problems": "; ".join(rep["problems"]), "formats": ", ".join(fm),
                   "png_tiff_dpi": 300, "font": "FreeSans (Arial substitute, S2)", "palette": "Okabe–Ito",
                   "source": "measured"}]).to_csv(os.path.join(out, "S6_Figure_QA.csv"), index=False)
