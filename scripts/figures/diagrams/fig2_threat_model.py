# -*- coding: utf-8 -*-
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 2 - Threat model and trust boundaries (R3 diagram 2), ATT&CK v20.1 IDs.
Technique names and tactics were read from enterprise-attack-20.1.json (S0 crosswalk) on 8 Dec 2026.
Author: Rijvan Beg, SRM University-AP (rijvan.beg@gmail.com)."""
from figkit import Fig, BLACK, BLUE

ADV_EDGE = "#9E4F7F"
ADV_LS = (0, (5, 1.5, 1, 1.5))


def build():
    F = Fig("Fig2_threat_model", 16.0, 12.6)

    # ================================================================ panel a
    F.panel(0.05, 12.55, "a")
    # ---------------- adversaries (top)
    ay, ah = 10.95, 1.30
    adv = [
        (0.45, 3.20, "A1 Malware operator", "evasion, living-off-the-land\nbinaries, masquerading"),
        (3.95, 3.55, "A2 Anti-forensic attacker", "destroys, suppresses, hides or\nalters evidence (panel b)"),
        (8.05, 3.55, "A3 Data poisoner", "plants spurious correlations\nin training corpora (AS5)"),
        (12.10, 3.70, "A4 Curious analyst\nor third party", "membership inference, record\nextraction (AS4, AS7)"),
    ]
    for x, w, t, b in adv:
        F.box(x, ay, w, ah, t, b, kind="adversary", fs=7.0, fs_title=7.5)

    # ---------------- zones and trust boundaries
    zy, zh = 6.05, 4.05
    ztop = zy + zh
    zones = [(0.20, 3.05, "Endpoint\n(Windows host)"),
             (3.45, 2.30, "Collector or\nforwarder"),
             (5.95, 3.50, "Evidence store"),
             (9.65, 3.65, "Causal analysis\nand verification"),
             (13.50, 2.30, "Report")]
    for x, w, t in zones:
        F.box(x, zy, w, zh, kind="band", label="zone " + t, round_=0.08)
        F.text(x + w / 2, ztop - 0.10, t, fs=7.5, weight="bold", va="top")
    tbs = [(3.35, "TB1"), (5.85, "TB2"), (9.55, "TB3"), (13.40, "TB4")]
    for x, lab in tbs:
        F.line([x, x], [zy - 0.15, ztop + 0.20], lw=1.2, ls=(0, (3, 2)))
        F.text(x, ztop + 0.36, lab, fs=7.0, weight="bold", bg="white")

    # endpoint assets
    F.box(0.35, 7.70, 2.75, 1.45, "Live evidence", "E1 event logs,\nE2 memory, E3 PE files", kind="plain",
          fs=7.0, fs_title=7.5)
    F.box(0.35, 6.20, 2.75, 1.15, "AS6 Personal data", "user, host and IP\nidentifiers", kind="plain",
          fs=7.0, fs_title=7.5)
    # collector
    F.box(3.58, 7.70, 2.04, 1.45, "Acquisition", "parsers and\nfeature ingest;\nlog forwarding", kind="module",
          fs=7.0, fs_title=7.5)
    # evidence store assets
    F.box(6.08, 8.20, 3.24, 0.95, "AS1 Acquired evidence", "write-once, hashed", kind="obs", fs=7.0, fs_title=7.5)
    F.box(6.08, 7.08, 3.24, 0.95, "AS2 Derived evidence", "separate store", kind="cf", fs=7.0, fs_title=7.5)
    F.cylinder(6.35, 6.15, 2.70, 0.80, "AS3 Ledger, keys")
    # analysis assets
    F.box(9.78, 8.20, 3.40, 0.95, "AS4 Causal models", "graph, mechanisms, heads", kind="proposed",
          fs=7.0, fs_title=7.5)
    F.box(9.78, 7.08, 3.40, 0.95, "AS5 Training corpora", "training period only", kind="store",
          fs=7.0, fs_title=7.5)
    F.box(9.78, 6.18, 3.40, 0.72, "H1 Spurious attribution", None, kind="hazard", fs_title=7.5)
    # report
    F.box(13.63, 7.85, 2.04, 1.30, "AS7 Reports", "observed and\ncounterfactual\nparts kept apart",
          kind="module", fs=7.0, fs_title=7.5)
    F.box(13.63, 6.18, 2.04, 1.45, "H2 Counter-\nfactual shown\nas observed", None, kind="hazard", fs_title=7.5)

    # evidence flow between assets, crossing TB1-TB4 (drawn above the zone boxes)
    ey = 8.65
    F.arrow(3.10, ey, 3.58, ey, None, zorder=6)
    F.arrow(5.62, ey, 6.08, ey, None, zorder=6)
    F.arrow(9.32, ey, 9.78, ey, None, zorder=6)
    F.arrow(13.18, ey, 13.63, ey, None, zorder=6)

    # adversary attack paths (dash-dot, purple), ending at the zone they act in
    F.arrow(2.05, ay, 1.75, ztop + 0.02, None, ls=ADV_LS, color=ADV_EDGE, lw=1.2)
    F.arrow(4.80, ay, 2.75, ztop + 0.02, None, ls=ADV_LS, color=ADV_EDGE, lw=1.2)
    F.arrow(5.30, ay, 4.60, ztop + 0.02, None, ls=ADV_LS, color=ADV_EDGE, lw=1.2)
    F.arrow(9.80, ay, 10.60, ztop + 0.02, None, ls=ADV_LS, color=ADV_EDGE, lw=1.2)
    F.arrow(13.20, ay, 12.70, ztop + 0.02, None, ls=ADV_LS, color=ADV_EDGE, lw=1.2)
    F.arrow(14.80, ay, 14.65, ztop + 0.02, None, ls=ADV_LS, color=ADV_EDGE, lw=1.2)

    # ---------------- controls (where each control acts)
    cy, ch = 4.62, 1.10
    ctr = [(0.20, 3.05, "L1 gap and tamper\ndetection; forwarding"),
           (3.45, 2.30, "L2 SHA-256 at\ningest; ledger"),
           (5.95, 3.50, "L2 write-once store;\nL3 HMAC pseudonyms,\nminimisation, access log"),
           (9.65, 3.65, "L4 invariance penalty,\nmatched benign interven-\ntions, shortcut audit"),
           (13.50, 2.30, "L5 gate, abstention,\nlabels, membership-\ninference tests")]
    for x, w, t in ctr:
        F.box(x, cy, w, ch, None, t, kind="control", fs=7.0)
        F.arrow(x + w / 2, cy + ch, x + w / 2, zy, None, color=BLUE, lw=1.0)
    F.legend_row([("obs", "Observed (acquired) evidence"), ("cf", "Derived or counterfactual evidence"),
                  ("adversary", "Adversary"), ("hazard", "Hazard"), ("control", "Control (layer of Fig. 4)")],
                 0.20, cy - 0.42, gap=0.30, w=0.50, h=0.28)

    # ================================================================ panel b: technique table
    F.panel(0.05, 4.10, "b")
    cols = [(0.55, "Tactic"), (3.00, "ID"), (4.55, "Technique (ATT&CK v20.1)"), (9.05, "Modality"),
            (10.45, "Effect on evidence")]
    rows = [
        ("T1685.005", "Clear Windows Event Logs", "E1", "destroys", "channel events before the clearing time"),
        ("T1685.001", "Disable or Modify Windows Event Log", "E1", "suppresses", "channel events after switch-off"),
        ("T1685", "Disable or Modify Tools", "E1", "suppresses", "a sensor or provider (e.g., Sysmon)"),
        ("T1690", "Prevent Command History Logging", "E1", "suppresses", "command and script records"),
        ("T1070.004", "File Deletion", "E1, E3", "destroys", "file artefacts; no E3 record remains"),
        ("T1070.006", "Timestomp", "E1", "alters", "file times (events move to wrong windows)"),
        ("T1014", "Rootkit", "E2", "hides", "processes, modules or drivers from lists"),
        ("T1055, .012", "Process Injection, Process Hollowing", "E2", "hides", "code inside benign processes"),
        ("T1564.004", "NTFS File Attributes", "E1, E3", "hides", "data in alternate data streams"),
        ("T1027.002", "Software Packing", "E3", "alters", "import, string and section features"),
    ]
    top = 3.88
    rh = 0.345
    F.line([0.50, 15.80], [top, top], lw=1.0)
    for x, t in cols:
        F.text(x, top - 0.27, t, fs=7.0, weight="bold", ha="left", va="baseline")
    y = top - 0.38
    F.line([0.50, 15.80], [y, y], lw=1.0)
    for i, (tid, name, mod, verb, rest) in enumerate(rows):
        yb = y - rh * (i + 1) + 0.10
        F.text(cols[1][0], yb, tid, fs=7.0, ha="left", va="baseline")
        F.text(cols[2][0], yb, name, fs=7.0, ha="left", va="baseline")
        F.text(cols[3][0], yb, mod, fs=7.0, ha="left", va="baseline")
        F.text(cols[4][0], yb, verb, fs=7.0, ha="left", weight="bold", va="baseline")
        F.text(cols[4][0] + F.text_width(verb, 7.0, weight="bold") + 0.10, yb, rest, fs=7.0, ha="left",
               va="baseline")
    # tactic group labels and separators
    y_di = y - rh * 4
    F.text(cols[0][0], y - rh * 2, "Defense\nImpairment\n(TA0112)", fs=7.0, ha="left", weight="bold")
    F.text(cols[0][0], y - rh * 7, "Stealth\n(TA0005)", fs=7.0, ha="left", weight="bold")
    F.line([0.50, 15.80], [y_di, y_di], lw=1.0, ls=(0, (2, 2)))
    ybot = y - rh * len(rows) - 0.02
    F.line([0.50, 15.80], [ybot, ybot], lw=1.0)
    return F


if __name__ == "__main__":
    import sys
    f = build()
    probs = f.check()
    print("\n".join(probs) if probs else "no overflow")
    print(f.save(sys.argv[1] if len(sys.argv) > 1 else "."))
