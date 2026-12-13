# -*- coding: utf-8 -*-
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
#
# S3 revision (8 Dec 2026) of the S2 script: two wording changes only, to match equations (18)-(19):
#   gate box: "against known false causes" -> "against wrong attributions (calibration)"
#   outcome line: "outcome per cited cause" -> "one outcome per attribution"
"""Fig. 5 - Internal working of CausalMal-TraceX (R3 diagram 5).

Panel a: causal-counterfactual engine (attribution path, then abduction-action-prediction,
tests over K counterfactuals and the conformal verification gate), with tensor sizes.
Panel b: integrity and provenance engine (ledger entry fields, hash chain, Merkle root,
verification walk, tamper examples).
Formulas are set with matplotlib mathtext in FreeSans at 10 pt so that sub- and superscripts
(0.7 x base) stay at 7 pt; all other text is 7-8 pt.
"""
from figkit import Fig, KINDS, BLACK, BLUE, VERMILLION, GREY, tint
from matplotlib.patches import Circle

FS_T, FS_B, FS_M = 7.5, 7.0, 10.0
LH = {7.0: 0.284, 7.5: 0.305, 8.0: 0.325, 10.0: 0.47}


def rich_box(F, x, y, w, h, title, lines, kind="module", pad_top=0.10, fs_title=FS_T, round_=0.08,
             align="center"):
    """Box with a bold title and a list of lines; each line is str (7 pt) or (str, fs) or
    (str, fs, style). Lines starting with '$' are mathtext."""
    F.box(x, y, w, h, kind=kind, label=title or (lines[0] if lines else "box"), round_=round_)
    arts = []
    bg = "white" if kind == "cf" else None
    tx = x + w / 2 if align == "center" else x + 0.12
    ha = "center" if align == "center" else "left"
    ty = y + h - pad_top
    if title:
        for tl in title.split("\n"):
            arts.append(F.text(tx, ty, tl, fs=fs_title, weight="bold", va="top", ha=ha, bg=bg))
            ty -= LH[fs_title]
        ty -= 0.03
    for ln in lines:
        if isinstance(ln, str):
            s, fs, st = ln, FS_B, "normal"
        elif len(ln) == 2:
            (s, fs), st = ln, "normal"
        else:
            s, fs, st = ln
        arts.append(F.text(tx, ty, s, fs=fs, va="top", ha=ha, style=st, bg=bg))
        ty -= LH[fs]
    # register the text artists with the box for the overflow check
    lab, bx, by, bw, bh, _ = F.boxes[-1]
    for a in arts:
        if a in F.texts_free:
            F.texts_free.remove(a)
    F.boxes[-1] = (lab, bx, by, bw, bh, arts)
    return ty


def chip(F, x, y, text, kind, fs=FS_B, h=0.34, padx=0.14):
    w = F.text_width(text, fs) + 2 * padx
    F.box(x, y, w, h, None, text, kind=kind, fs=fs, round_=0.05)
    return w


def build():
    W, H = 16.0, 13.6
    F = Fig("Fig5_internal_working_S3rev", W, H)

    # ------------------------------------------------------------------ panel a
    F.panel(0.05, H - 0.02, "a")
    F.text(0.50, H - 0.22, "Causal–counterfactual engine (run per modality m ∈ {E1, E2, E3})",
           fs=8.0, weight="bold", ha="left")
    bw, bg_ = 2.94, 0.275
    xs = [0.10 + k * (bw + bg_) for k in range(5)]
    r1y, rh = 10.10, 2.90          # row 1: attribution path
    r2y = 6.65                     # row 2: counterfactual path

    rich_box(F, xs[0], r1y, bw, rh, "Observed input", [
        "E1: T × d₁ window matrix",
        "T ≤ 240 windows of 60 s",
        "E2: 55 memory features",
        "E3: 2,381 PE features",
        "(E2, E3: 9 groups each)",
        "environment label e",
        "E1 gap/tamper flags in x"], kind="obs")
    rich_box(F, xs[1], r1y, bw, rh, "Causal graph G", [
        "d × d adjacency, acyclic",
        "prior edges (black)",
        "learned edges (blue)"], kind="proposed")
    cx0 = xs[1] + bw / 2
    nodes = {"n1": (cx0 - 0.90, r1y + 0.95), "n2": (cx0 - 0.25, r1y + 1.32), "n3": (cx0 + 0.45, r1y + 1.05),
             "n4": (cx0 - 0.15, r1y + 0.42), "n5": (cx0 + 0.90, r1y + 0.45)}
    prior = [("n1", "n2"), ("n2", "n3"), ("n1", "n4"), ("n3", "n5")]
    learned = [("n4", "n5"), ("n2", "n4")]
    for a, b in prior + learned:
        (xa, ya), (xb, yb_) = nodes[a], nodes[b]
        col = BLACK if (a, b) in prior else BLUE
        F.arrow(xa, ya, xb, yb_, None, lw=1.0, color=col, shrinkA=4.5, shrinkB=4.5, head=6, zorder=5)
    for k, (xn, yn) in nodes.items():
        F.ax.add_patch(Circle((xn, yn), 0.11, facecolor="white", edgecolor=BLACK, linewidth=F._lw(1.0),
                              zorder=6))
    rich_box(F, xs[2], r1y, bw, rh, "Structural mechanisms", [
        (r"$x_j = f_{\theta,j}(\mathrm{pa}_j,\,u_j)$", FS_M),
        "location–scale MLPs",
        "≤ 5 M parameters",
        "loss: likelihood +",
        "attribution + V-REx",
        "+ consistency"], kind="proposed")
    rich_box(F, xs[3], r1y, bw, rh, "Attribution heads", [
        "E1: 2-layer Transformer",
        "over the T windows;",
        "E2, E3: MLP",
        "technique: |A| sigmoid",
        "outputs (multi-label)",
        "family: |F|-way softmax",
        "(where labelled)"], kind="proposed")
    rich_box(F, xs[4], r1y, bw, rh, "Interventional effect", [
        (r"$\mathrm{IE}_a(g)$", FS_M),
        "drop in the score of",
        "technique a when group g",
        "is set to benign values",
        "(do-operator)",
        "size: groups × |A|",
        "top 3 groups cited"], kind="proposed")
    for i in range(4):
        F.arrow(xs[i] + bw, r1y + rh / 2, xs[i + 1], r1y + rh / 2, None, lw=1.2)

    rich_box(F, xs[4], r2y, bw, rh, "1  Abduction", [
        (r"$u_j = (x_j - \mu_j)\,/\,\sigma_j$", FS_M),
        "exact for observed",
        "nodes; unobserved",
        "noise is sampled",
        "size: d per incident"], kind="module")
    rich_box(F, xs[3], r2y, bw, rh, "2  Action", [
        (r"$\mathrm{do}(x_g = b_g)$", FS_M),
        "necessity: benign donor",
        "values b for group g",
        "sufficiency: group g put",
        "into a matched benign",
        "trace"], kind="module")
    rich_box(F, xs[2], r2y, bw, rh, "3  Prediction", [
        (r"$x^{\mathrm{cf}}$", FS_M),
        "mechanisms re-run with",
        "the inferred noise",
        "K = 10 per cause and",
        "test; size K × d",
        "labelled counterfactual"], kind="cf")
    rich_box(F, xs[1], r2y, bw, rh, "4  Tests over K", [
        "PN: share of necessity",
        "counterfactuals losing a",
        "PS: share of sufficiency",
        "counterfactuals gaining a",
        "Inv: a kept under",
        "do(e = e′)",
        "Tian–Pearl bounds",
        "if not identified"], kind="proposed")
    rich_box(F, xs[0], r2y, bw, rh, "5  Conformal gate", [
        "p-value of the PN, PS,",
        "Inv score against wrong",
        "attributions (calibration)",
        "verified: p ≤ 0.05",
        "abstain: α = 0.10 set",
        "empty or ambiguous, or",
        "out of distribution"], kind="proposed")
    F.arrow(xs[4] + bw / 2, r1y, xs[4] + bw / 2, r2y + rh, None, lw=1.2)
    F.text(xs[4] + bw / 2 - 0.10, (r1y + r2y + rh) / 2, "cited causes g", fs=7.0, style="italic", ha="right")
    for i in range(4, 0, -1):
        F.arrow(xs[i], r2y + rh / 2, xs[i - 1] + bw, r2y + rh / 2, None, lw=1.2)

    oy = 6.00
    F.poly_arrow([(xs[0] + 0.40, r2y), (xs[0] + 0.40, oy + 0.17), (xs[0] + 0.78, oy + 0.17)], lw=1.2)
    cx = xs[0] + 0.80
    for t, k in [("Verified", "verified"), ("Not verified", "notver"), ("Abstain → analyst referral", "abstain")]:
        cx += chip(F, cx, oy, t, k) + 0.15
    F.text(cx + 0.05, oy + 0.17, "one outcome per attribution; every step is written to the ledger (b)",
           fs=7.0, style="italic", ha="left")

    # ------------------------------------------------------------------ panel b
    F.panel(0.05, 5.67, "b")
    F.text(0.50, 5.47, "Integrity and provenance engine (hash-chained ledger)", fs=8.0, weight="bold", ha="left")
    ey0, eh = 0.95, 3.75
    etop = ey0 + eh
    ex, ew = 2.40, 3.75
    F.box(ex, ey0, ew, eh, kind="store", label="entry i", round_=0.08)
    t0 = F.text(ex + ew / 2, etop - 0.10, "Ledger entry i (fields)", fs=FS_T, weight="bold", va="top")
    fields = ["h(i−1) of the previous entry",
              "evidence ID",
              "SHA-256 of the acquired item",
              "or of the counterfactual set",
              "action: acquire, intervene,",
              "attribute, verify, report or dispose",
              "model hash; seed",
              "intervention hash",
              "pseudonymised actor",
              "timestamp token (signed locally)"]
    arts = [t0]
    fy = etop - 0.50
    row_y = []
    for s_ in fields:
        arts.append(F.text(ex + 0.15, fy, s_, fs=FS_B, ha="left", va="top"))
        row_y.append(fy - 0.14)
        fy -= 0.305
    for a in arts:
        F.texts_free.remove(a)
    lab, bx, by, bw2, bh2, _ = F.boxes[-1]
    F.boxes[-1] = (lab, bx, by, bw2, bh2, arts)
    ycon = row_y[0]
    rich_box(F, 0.10, etop - 1.45, 1.90, 1.45, "Entry i−1", ["action: acquire", "…", "gives h(i−1)"],
             kind="store")
    F.arrow(2.00, ycon, ex, ycon, None, lw=1.2)
    rich_box(F, 6.50, etop - 1.85, 1.95, 1.85, "Entry i+1", ["h(i) of entry i", "action: intervene", "SHA-256 of the",
                                                            "counterfactual set"], kind="store")
    F.arrow(ex + ew, ycon, 6.50, ycon, None, lw=1.2)
    F.text(4.25, 0.62, r"$h(i) = \mathrm{SHA\text{-}256}(\,\mathrm{entry}(i)\ \Vert\ h(i-1)\,)$", fs=FS_M)

    # Merkle tree
    mcx = 9.85
    leaves = [mcx - 0.90, mcx - 0.30, mcx + 0.30, mcx + 0.90]
    ly = 1.05
    for k, lx in enumerate(leaves):
        F.box(lx - 0.26, ly, 0.52, 0.34, None, f"h({k + 1})" if k < 3 else "h(n)", kind="store", fs=7.0,
              round_=0.04)
    my = 1.95
    mids = [(leaves[0] + leaves[1]) / 2, (leaves[2] + leaves[3]) / 2]
    for k, mxx in enumerate(mids):
        F.box(mxx - 0.32, my, 0.64, 0.34, None, "H(·‖·)", kind="store", fs=7.0, round_=0.04)
        F.line([leaves[2 * k], mxx], [ly + 0.34, my], lw=1.0)
        F.line([leaves[2 * k + 1], mxx], [ly + 0.34, my], lw=1.0)
    ry = 2.85
    F.box(mcx - 0.95, ry, 1.90, 0.40, None, "Merkle root R", kind="store", fs=7.0, round_=0.04)
    for mxx in mids:
        F.line([mxx, mcx], [my + 0.34, ry], lw=1.0)
    rich_box(F, mcx - 1.38, 3.55, 2.76, 1.15, None, ["R signed with Ed25519;", "timestamp signed locally",
                                                     "(no RFC 3161 service)"], kind="plain", pad_top=0.12)
    F.arrow(mcx, ry + 0.40, mcx, 3.55, None, lw=1.0)
    F.text(mcx, 0.75, "entries of one batch", fs=7.0, style="italic")

    vx, vw = 11.25, 4.65
    rich_box(F, vx, 3.00, vw, 1.95, "Verification walk", [
        "1  re-hash every item and entry",
        "2  recompute h(1) … h(n) in order",
        "3  recompute R; check its signature",
        "4  store check: no counterfactual hash",
        "    in the write-once store"], kind="module", align="left")
    rich_box(F, vx, 0.42, vw, 2.43, "Tamper examples (all detected)", [
        "edit an acquired item → its hash differs",
        "from the ledger entry (step 1)",
        "delete or reorder an entry → the chain",
        "breaks at the next entry (step 2)",
        "relabel a counterfactual set as observed",
        "→ h(i) and R change; store check",
        "fails (steps 2–4)"], kind="adversary", align="left")

    F.legend_row([("obs", "Observed (acquired) evidence"),
                  ("cf", "Counterfactual evidence (labelled)"),
                  ("proposed", "Proposed model component"),
                  ("store", "Ledger record")], 0.10, 0.06, gap=0.35, w=0.50, h=0.28)
    return F


if __name__ == "__main__":
    import sys
    f = build()
    probs = f.check()
    print("\n".join(probs) if probs else "no overflow")
    print(f.save(sys.argv[1] if len(sys.argv) > 1 else "."))
