# -*- coding: utf-8 -*-
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 1 - Conceptual diagram of CausalMal-TraceX (R3 diagram 1).
Author: Rijvan Beg, SRM University-AP (rijvan.beg@gmail.com)."""
from figkit import Fig


def build():
    F = Fig("Fig1_conceptual_diagram", 16.0, 9.6)
    W = F.w

    # ---------------------------------------------------------------- legend strip (top)
    F.legend_row([("obs", "Observed evidence (acquired)"),
                  ("cf", "Counterfactual evidence (generated, labelled)"),
                  ("proposed", "Proposed model"),
                  ("module", "Concept or process")], 0.25, 9.08, gap=0.40)

    # ---------------------------------------------------------------- row 1 (left to right)
    y1, h1 = 5.95, 2.75
    F.box(0.20, y1, 2.45, h1, "Malware\nincident",
          "ATT&CK v20.1\ntechniques and,\nwhere labelled, a\nmalware family,\non a Windows host", kind="module")
    # activity in three modalities: container + three sub-boxes
    ax0, aw = 3.65, 3.55
    F.box(ax0, y1, aw, h1, kind="module", label="activity container")
    F.text(ax0 + aw / 2, y1 + h1 - 0.24, "Activity in three modalities", fs=7.5, weight="bold")
    sub = [("E1 host telemetry", "event logs, 4 channels"),
           ("E2 volatile memory", "55 plugin features"),
           ("E3 static file", "2,381 PE-file features")]
    sy = y1 + h1 - 0.42
    for t, b in sub:
        sy -= 0.70
        F.box(ax0 + 0.12, sy, aw - 0.24, 0.66, t, b, kind="plain", fs=7.0, fs_title=7.5, round_=0.06)
        sy -= 0.03
    F.box(8.20, y1, 3.15, h1, "Anti-forensic action\nor collection failure",
          "Defense Impairment\n(TA0112) and Stealth\n(TA0005): clear, disable,\ndelete, timestomp,\nhide, pack; or collector loss",
          kind="module")
    F.box(12.35, y1, 3.45, h1, "Observed evidence\nwith gap/tamper flags",
          "acquired, hashed, immutable;\nflags: cleared or silent\nchannel, logging change,\ntime inconsistency, cross-\nview mismatch, packing",
          kind="obs")
    yc = y1 + h1 / 2
    F.arrow(2.65, yc, 3.65, yc, "yields", label_xy=(3.15, yc + 0.30))
    F.arrow(7.20, yc, 8.20, yc, "altered\nby", label_xy=(7.70, yc + 0.42))
    F.arrow(11.35, yc, 12.35, yc, "leaves", label_xy=(11.85, yc + 0.30))

    # ---------------------------------------------------------------- row 2 (right to left)
    y2, h2 = 2.22, 2.98
    F.box(12.95, y2, 2.85, h2, "Causal graph of\nactivity evidence",
          "priors: time order,\nATT&CK tactic order,\nprocess lineage;\nrefined on training\ndata only", kind="module")
    F.box(9.10, y2, 2.75, h2, "CausalMal-TraceX\nattribution",
          "ATT&CK technique(s)\nand family, with the\nactivity groups that\ncause them", kind="proposed")
    F.box(5.95, y2, 2.15, h2, "Counter-\nfactual tests",
          "necessity,\nsufficiency,\ninvariance\n(labelled\ncounterfactual)", kind="cf")
    # verification gate with three outcomes
    gx, gw = 2.80, 2.15
    F.box(gx, y2, gw, h2, kind="module", label="gate container")
    F.text(gx + gw / 2, y2 + h2 - 0.25, "Verification\ngate", fs=7.5, weight="bold", va="top")
    oy = y2 + h2 - 0.93
    for k, t in [("verified", "Verified"), ("notver", "Not verified"), ("abstain", "Abstain")]:
        oy -= 0.38
        F.box(gx + 0.14, oy, gw - 0.28, 0.38, None, t, kind=k, fs=7.0, round_=0.06)
        oy -= 0.05
    F.text(gx + gw / 2, y2 + 0.40, "calibrated\nconfidence", fs=7.0, style="italic")
    # report with observed and counterfactual halves
    rx, rw = 0.20, 1.50
    F.box(rx, y2, rw, h2, kind="module", label="report container")
    F.text(rx + rw / 2, y2 + h2 - 0.22, "Forensic\nreport", fs=7.5, weight="bold", va="top")
    F.box(rx + 0.10, y2 + 1.00, rw - 0.20, 0.78, None, "Observed\nevidence", kind="obs", fs=7.0, round_=0.06)
    F.box(rx + 0.10, y2 + 0.12, rw - 0.20, 0.78, None, "Counter-\nfactual tests", kind="cf", fs=7.0, round_=0.06)

    # connector from row 1 to row 2 (observed evidence -> causal graph)
    F.arrow(14.32, y1, 14.32, y2 + h2, "structured by", label_xy=(14.32, (y1 + y2 + h2) / 2))
    yc2 = y2 + h2 / 2
    F.arrow(12.95, yc2, 11.85, yc2, "supports", label_xy=(12.40, yc2 + 0.30))
    F.arrow(9.10, yc2, 8.10, yc2, "tested\nby", label_xy=(8.60, yc2 + 0.42))
    F.arrow(5.95, yc2, 4.95, yc2, "scored\nby", label_xy=(5.45, yc2 + 0.42))
    F.arrow(2.80, yc2, 1.70, yc2, "reported\nin", label_xy=(2.25, yc2 + 0.42))

    # ---------------------------------------------------------------- cross-cutting concepts band
    by, bh = 0.18, 1.74
    F.box(0.20, by, W - 0.40, bh, kind="band", label="concept band")
    F.text(0.40, by + bh - 0.22, "Cross-cutting concepts (apply to every step above)", fs=7.5,
           weight="bold", ha="left")
    concepts = [("Causality", "do-interventions on\nactivity evidence"),
                ("Integrity", "SHA-256 hashes and a\nhash-chained ledger"),
                ("Provenance", "every action and\ncounterfactual ledgered"),
                ("Uncertainty", "conformal coverage,\nknown error, abstention"),
                ("Privacy", "keyed pseudonymisation\nand minimisation")]
    n = len(concepts)
    gap = 0.18
    cw = (W - 0.40 - 0.30 - gap * (n - 1)) / n
    for i, (t, b) in enumerate(concepts):
        cx = 0.35 + i * (cw + gap)
        F.box(cx, by + 0.13, cw, 1.12, t, b, kind="concept", fs=7.0, fs_title=7.5, round_=0.08)
    return F


if __name__ == "__main__":
    import sys
    f = build()
    probs = f.check()
    print("\n".join(probs) if probs else "no overflow")
    print(f.save(sys.argv[1] if len(sys.argv) > 1 else "."))
