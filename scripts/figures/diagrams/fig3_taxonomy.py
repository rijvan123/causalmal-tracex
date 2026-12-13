# -*- coding: utf-8 -*-
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 3 - Technique and modality taxonomy (R3 diagram 3).
Panel a: attribution target x evidence modality and artefact type (datasets D1-D4, O1).
Panel b: explanation and causal families x rung of the causal ladder x verification support x
robustness to anti-forensic interventions; the CausalMal-TraceX path is highlighted.
Author: Rijvan Beg, SRM University-AP (rijvan.beg@gmail.com)."""
from figkit import Fig, KINDS, GREEN, BLACK, tint
from matplotlib.patches import Rectangle, Circle, RegularPolygon


def cell(F, x, y, w, h, kind, text=None, fs=7.0, bold=False):
    st = KINDS[kind]
    r = Rectangle((x, y), w, h, facecolor=st["fc"], edgecolor=st["ec"], linestyle=st["ls"],
                  linewidth=F._lw(st["lw"]), hatch=st["hatch"], zorder=3)
    F.ax.add_patch(r)
    if text:
        t = F.text(x + w / 2, y + h / 2, text, fs=fs, weight="bold" if bold else "normal", zorder=5)
        F.texts_free.remove(t)
        F.boxes.append((text, x, y, w, h, [t]))


def build():
    F = Fig("Fig3_taxonomy", 16.0, 11.6)

    # ================================================================ panel a
    F.panel(0.05, 11.58, "a")
    F.text(0.45, 11.42, "Attribution target × evidence modality and artefact type (cells: datasets used)",
           fs=7.5, weight="bold", ha="left", va="center")
    x0, rhw = 0.20, 3.05          # row-header width
    cw = (16.0 - 0.20 - x0 - rhw) / 3
    hy, hh = 10.02, 1.15           # header row
    heads = [("E1 host telemetry", "event types × 60-s windows\n× 4 log channels"),
             ("E2 volatile memory", "9 plugin groups,\n55 features"),
             ("E3 static file", "9 EMBER v2 feature\ngroups, 2,381 features")]
    cell(F, x0, hy, rhw, hh, "band", None)
    F.text(x0 + rhw / 2, hy + hh / 2, "Target", fs=7.5, weight="bold")
    for i, (t, b) in enumerate(heads):
        cx = x0 + rhw + i * cw
        cell(F, cx, hy, cw, hh, "band", None)
        F.text(cx + cw / 2, hy + hh - 0.25, t, fs=7.5, weight="bold")
        F.text(cx + cw / 2, hy + 0.40, b, fs=7.0)
    rows = [("Detection\n(malicious or benign)", [("module", "semi-synthetic windows\n(injected vs benign)"),
                                                 ("proposed", "D2"), ("module", "O1 EMBER2024\n(optional)")]),
            ("ATT&CK v20.1\ntechnique (multi-label)", [("proposed", "D1 (train, test);\nD3 (cross-source)"),
                                                     ("plain", "no labels"), ("plain", "no labels")]),
            ("Malware family", [("proposed", "D1 (where labelled)"), ("proposed", "D2 (3 categories,\n15 families)"),
                                ("proposed", "D4 (454 families)")])]
    rh = 0.74
    for j, (rt, cells) in enumerate(rows):
        ry = hy - (j + 1) * rh
        cell(F, x0, ry, rhw, rh, "band", None)
        F.text(x0 + 0.12, ry + rh / 2, rt, fs=7.0, weight="bold", ha="left")
        for i, (k, t) in enumerate(cells):
            cell(F, x0 + rhw + i * cw, ry, cw, rh, k, t, fs=7.0)

    # ================================================================ panel b
    ka = hy - 3 * rh - 0.40
    F.legend_row([("proposed", "target evaluated with CausalMal-TraceX"),
                  ("module", "known-cause tests or optional track"),
                  ("plain", "not possible (no labels)")], 0.20, ka, gap=0.45, w=0.50, h=0.28)
    top = 6.78
    F.panel(0.05, top + 0.42, "b")
    F.text(0.45, top + 0.27, "Explanation and causal families × causal rung × verification support × "
           "anti-forensic robustness", fs=7.5, weight="bold", ha="left", va="center")
    fam_w = 4.35
    groups = [("Rung of the causal ladder", ["Associ-\nation", "Inter-\nvention", "Counter-\nfactual"]),
              ("Verification support", ["None", "Fidelity", "PN/PS", "Calibrated\ngate"]),
              ("Anti-forensic robustness", ["Not\ntested", "Data\nshift", "do-inter-\nventions"])]
    ncols = sum(len(g[1]) for g in groups)
    sub_w = (16.0 - 0.20 - 0.20 - fam_w) / ncols
    gy, gh = top - 0.42, 0.40       # group header
    sy, sh = gy - 0.62, 0.62        # sub header
    cell(F, 0.20, sy, fam_w, gh + sh, "band", None)
    F.text(0.20 + fam_w / 2, sy + (gh + sh) / 2, "Family (examples)", fs=7.5, weight="bold")
    col_x = {}
    cx = 0.20 + fam_w
    for gname, subs in groups:
        cell(F, cx, gy, sub_w * len(subs), gh, "band", None)
        F.text(cx + sub_w * len(subs) / 2, gy + gh / 2, gname, fs=7.5, weight="bold")
        for s in subs:
            cell(F, cx, sy, sub_w, sh, "band", None)
            F.text(cx + sub_w / 2, sy + sh / 2, s, fs=7.0)
            col_x[(gname, s)] = cx + sub_w / 2
            cx += sub_w
    G1, G2, G3 = (g[0] for g in groups)
    fams = [
        ("Correlational importance", "SHAP, gradients, perturbation", [(G1, "Associ-\nation"), (G2, "Fidelity"), (G3, "Not\ntested")]),
        ("Counterfactual explanations", "DiCE-style, gradient-based", [(G1, "Inter-\nvention"), (G2, "Fidelity"), (G3, "Not\ntested")]),
        ("Invariant learning", "V-REx-style risk penalties", [(G1, "Associ-\nation"), (G2, "None"), (G3, "Data\nshift")]),
        ("Causal discovery", "NOTEARS-style, PC", [(G1, "Inter-\nvention"), (G2, "None"), (G3, "Not\ntested")]),
        ("Treatment-effect estimation", "TARNet-style networks", [(G1, "Inter-\nvention"), (G2, "None"), (G3, "Not\ntested")]),
        ("Deep structural causal models", "mechanisms with abduction", [(G1, "Counter-\nfactual"), (G2, "None"), (G3, "Not\ntested")]),
        ("CausalMal-TraceX (proposed)", "within-modality deep SCM + gate",
         [(G1, "Counter-\nfactual"), (G2, "PN/PS"), (G2, "Calibrated\ngate"), (G3, "do-inter-\nventions")]),
    ]
    rh = 0.66
    for j, (name, ex, marks) in enumerate(fams):
        ry = sy - (j + 1) * rh
        proposed = name.startswith("CausalMal")
        kind = "proposed" if proposed else "plain"
        cell(F, 0.20, ry, fam_w, rh, kind, None)
        F.text(0.32, ry + rh / 2 + 0.13, name, fs=7.0, weight="bold", ha="left")
        F.text(0.32, ry + rh / 2 - 0.15, ex, fs=7.0, ha="left", style="italic")
        cx = 0.20 + fam_w
        for gname, subs in groups:
            for s in subs:
                cell(F, cx, ry, sub_w, rh, kind, None)
                cx += sub_w
        pts = []
        for gname, s in marks:
            mx, my = col_x[(gname, s)], ry + rh / 2
            if proposed:
                F.ax.add_patch(Rectangle((mx - 0.13, my - 0.13), 0.26, 0.26, facecolor=GREEN,
                                         edgecolor=BLACK, linewidth=F._lw(1.0), zorder=6))
            else:
                F.ax.add_patch(Circle((mx, my), 0.12, facecolor=BLACK, edgecolor=BLACK,
                                      linewidth=F._lw(1.0), zorder=6))
            pts.append((mx, my))
        if proposed:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            F.line(xs, ys, lw=2.2, color=GREEN, zorder=5)
    # key
    ky = sy - len(fams) * rh - 0.42
    F.ax.add_patch(Circle((0.45, ky + 0.14), 0.12, facecolor=BLACK, edgecolor=BLACK, linewidth=F._lw(1.0), zorder=6))
    F.text(0.68, ky + 0.14, "usual position of a family as applied to malware attribution",
           fs=7.0, ha="left")
    F.ax.add_patch(Rectangle((9.10, ky + 0.01), 0.26, 0.26, facecolor=GREEN, edgecolor=BLACK,
                             linewidth=F._lw(1.0), zorder=6))
    F.line([8.55, 9.95], [ky + 0.14, ky + 0.14], lw=2.2, color=GREEN, zorder=5)
    F.text(10.15, ky + 0.14, "path used by CausalMal-TraceX", fs=7.0, ha="left")
    return F


if __name__ == "__main__":
    import sys
    f = build()
    probs = f.check()
    print("\n".join(probs) if probs else "no overflow")
    print(f.save(sys.argv[1] if len(sys.argv) > 1 else "."))
