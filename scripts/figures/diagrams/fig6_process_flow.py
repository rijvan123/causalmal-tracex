# -*- coding: utf-8 -*-
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 6 - Process flow of CausalMal-TraceX (R3 diagram 6).

Swimlane flowchart with decision diamonds. Clause tags (italic, blue) name the clause whose title
covers the step: ISO/IEC 27037:2012 and 27042:2015 clause titles from the publisher previews,
NIST SP 800-86 section 3 headings and NIST SP 800-61 Rev. 3 Table 3 CSF 2.0 subcategories, all read
on 8 December 2026 (S2_web_verification.csv).
"""
from figkit import Fig, KINDS, BLACK, BLUE, VERMILLION, GREY
from matplotlib.patches import Polygon

FS_T, FS_B = 7.5, 7.0
LH = {7.0: 0.284, 7.5: 0.305}
S = "§"


def node(F, x, y, w, h, title, body=(), tag=None, kind="module", round_=0.08):
    """Process box: bold title, body lines, then an italic blue clause tag; all centred vertically."""
    F.box(x, y, w, h, kind=kind, label=title.replace("\n", " "), round_=round_)
    lines = [(t, FS_T, "bold", "normal", BLACK) for t in title.split("\n")]
    lines += [(t, FS_B, "normal", "normal", BLACK) for t in body]
    if tag:
        lines += [(t, FS_B, "normal", "italic", BLUE) for t in tag.split("\n")]
    total = sum(LH[l[1]] for l in lines)
    ty = y + h / 2 + total / 2
    arts = []
    bg = "white" if kind == "cf" else None
    for s, fs, wt, st, col in lines:
        arts.append(F.text(x + w / 2, ty, s, fs=fs, weight=wt, style=st, color=col, va="top", bg=bg))
        ty -= LH[fs]
    for a in arts:
        F.texts_free.remove(a)
    lab, bx, by, bw, bh, _ = F.boxes[-1]
    F.boxes[-1] = (lab, bx, by, bw, bh, arts)


def decision(F, cx, cy, w, h, text):
    F.diamond(cx, cy, w, h, text, kind="plain", fs=FS_T)


def chip(F, x, y, text, kind, fs=FS_B, h=0.32, padx=0.12):
    w = F.text_width(text, fs) + 2 * padx
    F.box(x, y, w, h, None, text, kind=kind, fs=fs, round_=0.05)
    return w


def lab(F, x, y, s, ha="center"):
    F.text(x, y, s, fs=7.0, style="italic", ha=ha, bg="white", zorder=8)


def build():
    W, H = 16.0, 12.75
    F = Fig("Fig6_process_flow", W, H)
    lanes = [(8.75, 12.65, "Acquisition, preservation"), (4.60, 8.60, "Analysis, verification"),
             (0.50, 4.45, "Reporting, retention")]
    for y0, y1, name in lanes:
        F.box(0.08, y0, W - 0.16, y1 - y0, kind="band", label=name, round_=0.08, zorder=0.5)
        F.text(0.33, (y0 + y1) / 2, name, fs=FS_T, weight="bold", rotation=90)

    # ---------------- lane 1 (left to right)
    m1 = 11.15
    node(F, 0.55, m1 - 0.65, 2.15, 1.30, "Incident trigger", ["alert or request"], "DE.AE-02", round_=0.40)
    node(F, 3.00, m1 - 0.80, 2.70, 1.60, "Acquisition", ["E1 logs; E2, E3 records"],
         f"27037 {S}5.4.3\u2013{S}5.4.4;\n800-86 {S}3.1; RS.AN-07")
    F.arrow(2.70, m1, 3.00, m1, None, lw=1.2)
    d3x = 6.95
    decision(F, d3x, m1, 2.10, 1.45, "Hash\nmatch?")
    F.text(d3x, m1 + 1.02, f"27037 {S}5.4.5, {S}6.1", fs=7.0, style="italic", color=BLUE)
    F.arrow(5.70, m1, d3x - 1.05, m1, None, lw=1.2)
    node(F, d3x - 1.20, 9.00, 2.40, 1.05, "Quarantine and\nre-acquire", [], f"27037 {S}6.9")
    F.arrow(d3x, m1 - 0.725, d3x, 10.05, None, lw=1.2)
    lab(F, d3x + 0.12, 10.25, "no", ha="left")
    F.poly_arrow([(d3x - 1.20, 9.52), (4.35, 9.52), (4.35, m1 - 0.80)], lw=1.2)
    node(F, 8.40, m1 - 0.80, 2.60, 1.60, "Gap/tamper\ndetection", ["clearing, silence,", "logging, time checks"],
         f"800-86 {S}3.2; DE.AE-02")
    F.arrow(d3x + 1.05, m1, 8.40, m1, None, lw=1.2)
    lab(F, d3x + 1.22, m1 + 0.20, "yes")
    d5x = 12.55
    decision(F, d5x, m1, 2.40, 1.45, "Tampered\nwindows?")
    F.arrow(11.00, m1, d5x - 1.20, m1, None, lw=1.2)
    node(F, d5x - 1.20, 9.00, 2.40, 1.05, "Flag and exclude\nthe windows", [], f"27042 {S}6.4")
    F.arrow(d5x, m1 - 0.725, d5x, 10.05, None, lw=1.2)
    lab(F, d5x + 0.12, 10.25, "yes", ha="left")
    xj = 14.95
    F.line([d5x + 1.20, xj], [m1, m1], lw=1.2)
    lab(F, d5x + 1.45, m1 + 0.20, "no")
    F.line([d5x + 1.20, xj], [9.52, 9.52], lw=1.2)

    # ---------------- lane 2 (right to left)
    m2 = 6.90
    node(F, 13.30, m2 - 0.75, 2.55, 1.50, "Activity traces", ["60-s windows;", "HMAC pseudonyms"],
         f"800-86 {S}3.2")
    F.arrow(xj, m1, xj, m2 + 0.75, None, lw=1.2)
    node(F, 9.95, m2 - 0.80, 2.95, 1.60, "Causal attribution", ["technique, family and", "causing activity groups"],
         f"27042 {S}6.2, {S}7;\nRS.AN-03", kind="proposed")
    F.arrow(13.30, m2, 12.90, m2, None, lw=1.2)
    node(F, 6.70, m2 - 0.75, 2.85, 1.50, "Counterfactual\ngeneration", ["K = 10 per cited cause"],
         f"27042 {S}5.3; RS.AN-06", kind="cf")
    F.arrow(9.95, m2, 9.55, m2, None, lw=1.2)
    gx = 4.95
    decision(F, gx, m2, 2.60, 1.60, "Verification\ngate")
    F.text(gx, m2 + 1.02, f"27042 {S}5.5, {S}8", fs=7.0, style="italic", color=BLUE)
    F.arrow(6.70, m2, gx + 1.30, m2, None, lw=1.2)
    node(F, 0.60, m2 - 0.80, 2.75, 1.60, "Drift and invariance\nmonitor", ["coverage, abstention and",
                                                                          "invariance per period"],
         f"27042 {S}5.5", kind="module")
    F.poly_arrow([(1.97, m2 + 0.80), (1.97, 8.30), (11.42, 8.30), (11.42, m2 + 0.80)], lw=1.2,
                 label="retraining loop (model update recorded in the ledger)", label_xy=(6.70, 8.30))

    # gate outcomes
    yb = 5.05
    oy, oh = 3.10, 0.85
    outs = [(5.05, "Automated finding", "verified", "verified"),
            (7.95, "Reported as\nunverified", "notver", "not verified"),
            (10.95, "Abstain: refer\nto an analyst", "abstain", "too uncertain")]
    F.line([gx, gx], [m2 - 0.80, yb], lw=1.2)
    F.line([gx, outs[-1][0]], [yb, yb], lw=1.2)
    for cx, t, k, l in outs:
        F.arrow(cx, yb, cx, oy + oh, None, lw=1.2)
        lab(F, cx + 0.10, 4.80, l, ha="left")
    for cx, t, k, l in outs:
        w = 2.45 if "\n" not in t else 2.45
        tagt = f"27042 {S}10" if k == "abstain" else None
        node(F, cx - w / 2, oy, w, oh + (0.0), t, [], None, kind=k)
    F.text(outs[2][0] + 1.35, oy + oh / 2, f"27042 {S}10\n(competence)", fs=7.0, style="italic", color=BLUE,
           ha="left")

    # ---------------- lane 3
    yc = 2.78
    for cx, t, k, l in outs:
        F.line([cx, cx], [oy, yc], lw=1.2)
    F.line([outs[0][0], outs[-1][0]], [yc, yc], lw=1.2)
    rx, rw, ry, rh = 6.35, 3.20, 1.10, 1.35
    F.arrow(7.95, yc, 7.95, ry + rh, None, lw=1.2)
    F.box(rx, ry, rw, rh, kind="module", label="Report", round_=0.08)
    t1 = F.text(rx + rw / 2, ry + rh - 0.10, "Report", fs=FS_T, weight="bold", va="top")
    t2 = F.text(rx + rw / 2, ry + rh - 0.42, f"27042 {S}9; 800-86 {S}3.4", fs=FS_B, style="italic", color=BLUE,
                va="top")
    for a in (t1, t2):
        F.texts_free.remove(a)
    lab_, bx, by, bw, bh, _ = F.boxes[-1]
    F.boxes[-1] = (lab_, bx, by, bw, bh, [t1, t2])
    c1 = F.text_width("observed", FS_B) + 0.24
    c2 = F.text_width("counterfactual", FS_B) + 0.24
    cx0 = rx + (rw - (c1 + c2 + 0.10)) / 2
    chip(F, cx0, ry + 0.12, "observed", "obs")
    chip(F, cx0 + c1 + 0.10, ry + 0.12, "counterfactual", "cf")
    node(F, 11.30, ry + 0.05, 3.30, 1.25, "Retention or disposal", ["timer; disposal recorded"],
         f"27042 {S}6.4", round_=0.42)
    F.arrow(rx + rw, ry + rh / 2, 11.30, ry + rh / 2, None, lw=1.2)
    # outcome statistics to the monitor
    F.poly_arrow([(rx, ry + rh / 2), (1.92, ry + rh / 2), (1.92, m2 - 0.70)], lw=1.2,
                 label="outcome rates per period", label_xy=(4.15, ry + rh / 2))

    # key
    x = 0.12
    x = F.legend_row([("module", "Process step"), ("proposed", "Proposed model step"),
                      ("cf", "Counterfactual (labelled)"), ("obs", "Observed")], x, 0.08,
                     gap=0.35, w=0.50, h=0.28)
    F.diamond(x + 0.30, 0.22, 0.55, 0.30, "", kind="plain")
    F.boxes.pop()
    F.text(x + 0.70, 0.22, "Decision", fs=7.0, ha="left")
    x += 0.70 + F.text_width("Decision", 7.0) + 0.35
    F.text(x, 0.22, f"27042 {S}9", fs=7.0, style="italic", color=BLUE, ha="left")
    F.text(x + F.text_width(f"27042 {S}9", 7.0, style="italic") + 0.10, 0.22, "standard clause", fs=7.0,
           ha="left")
    return F


if __name__ == "__main__":
    import sys
    f = build()
    probs = f.check()
    print("\n".join(probs) if probs else "no overflow")
    print(f.save(sys.argv[1] if len(sys.argv) > 1 else "."))
