# -*- coding: utf-8 -*-
# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""Fig. 4 - Layered architecture of CausalMal-TraceX (R3 diagram 4).

Clause numbers come from the publisher previews of ISO/IEC 27037:2012 and ISO/IEC 27042:2015,
NIST SP 800-86 section 3, NIST SP 800-61 Rev. 3 Table 3 (CSF 2.0 subcategories), the Bharatiya
Sakshya Adhiniyam 2023 (s. 63 and the Schedule certificate), FRE 702 and Daubert, all read on
8 December 2026 (see S2_web_verification.csv). Widths of all boxes are computed from measured text.
"""
from figkit import Fig, VERMILLION, BLACK, KINDS

S = "§"
PAD = 0.13            # horizontal text padding inside a component box (cm)
FS_B, FS_T = 7.0, 7.5  # body and title sizes (pt)


def need_w(F, title, body, chips=None):
    w = 0.0
    for ln in (title or "").split("\n"):
        w = max(w, F.text_width(ln, FS_T, weight="bold"))
    for ln in (body or "").split("\n"):
        w = max(w, F.text_width(ln, FS_B))
    if chips:
        w = max(w, sum(F.text_width(c, FS_B) + 0.26 for c in chips) + 0.08 * (len(chips) - 1))
    return w + 2 * PAD


def build():
    W, H = 16.0, 12.85
    F = Fig("Fig4_layered_architecture", W, H)
    lab_x, lab_w = 0.10, 1.72
    band_x0 = lab_x + lab_w + 0.10
    pl_w, pl_gap, r_margin, gutter = 1.85, 0.08, 0.08, 0.42
    sp2_x = W - r_margin - pl_w
    sp1_x = sp2_x - pl_gap - pl_w
    band_x1 = sp1_x - gutter
    cx0, cx1 = band_x0 + 0.10, band_x1 - 0.10
    bh, gap, base = 1.68, 0.50, 1.50

    layers = [
        ("L1", "Acquisition and\ngap/tamper\ndetection", [
            ("Evidence parsers", "E1 event logs;\nE2 memory features;\nE3 PE-file features", "module", None),
            ("Log gap detectors", "E1: clearing events 1102,\n104; channel silence; logging\nchange; time inconsistency", "module", None),
            ("E2 and E3 checks", "memory cross-view\nmismatch; packing\nindicators", "module", None)],
         f"27037 {S}5.4.2\nto {S}5.4.4;\n800-86 {S}3.1;\nDE.AE-02",
         "BSA s. 63(2)(c)\nand 63(4)\n(a)–(b)"),
        ("L2", "Preservation", [
            ("Hashing", "SHA-256 per\nacquired item;\naccess log", "module", None),
            ("Hash-chained ledger", "append-only; Merkle\nbatch root; locally\nsigned timestamp", "store", None),
            ("Write-once\nstore", "acquired\n(observed)", "obs", None),
            ("Separate\nstore", "derived and\ncounterfactual", "cf", None)],
         f"27037 {S}5.4.5\nand {S}6.1;\n27042 {S}5.2;\nRS.AN-06, -07",
         "BSA s. 63(4)(c)\ncertificate:\nhash value\n(SHA256)"),
        ("L3", "Privacy", [
            ("Keyed HMAC\npseudonymisation", "user, host and IP\nidentifiers; secret key", "module", None),
            ("Minimisation", "only the fields\nthe features need", "module", None),
            ("Retention timer", "disposal recorded\nin the ledger", "module", None)],
         f"27042 {S}6.4:\nrecord keeping",
         "GDPR Art. 25;\nDPDP Act\n2023 and\nRules 2025"),
        ("L4", "Causal\nattribution", [
            ("Causal-graph\nlearner", "priors + NOTEARS-\nstyle refinement", "proposed", None),
            ("Structural\nmechanisms", "deep, per modality;\n≤ 5 M parameters", "proposed", None),
            ("Attribution\nheads", "technique (multi-\nlabel); family", "proposed", None),
            ("Interventional\nattribution", "effect of each\nactivity group", "proposed", None)],
         f"27042 {S}6.2,\n{S}6.3 and {S}7;\n800-86 {S}3.3;\nRS.AN-03",
         "Daubert:\ntestability;\nFRE 702(c)"),
        ("L5", "Counterfactual\nverification\nand reporting", [
            ("Counterfactual\ngenerator", "K = 10 per\ntested cause", "cf", None),
            ("Tests", "necessity,\nsufficiency,\ninvariance", "proposed", None),
            ("Conformal gate", "verified, not\nverified or\nabstain", "proposed", None),
            ("Report and referral", "ATT&CK v20.1 map;\ntimeline", "module", ["observed", "counterfactual"])],
         f"27042 {S}5.3,\n{S}5.5, {S}8, {S}9;\n800-86 {S}3.4;\nRS.AN-06",
         "Daubert:\nknown error\nrate;\nFRE 702(d)"),
    ]
    interfaces = [
        "acquired evidence items (E1, E2 and E3 records) and gap/tamper flags",
        "read-only copies of the hashed acquired items",
        "pseudonymised activity traces x, environment label e and gap/tamper flags",
        "attributions (technique, family), ranked causing activity groups, graph G, mechanisms",
    ]
    inp = "incident evidence: E1 Windows event logs, E2 memory features, E3 PE-file features"
    out = "forensic report with observed and counterfactual parts kept apart; analyst referral"

    avail = cx1 - cx0
    for i, (lid, lname, comps, std, adm) in enumerate(layers):
        y = base + i * (bh + gap)
        F.box(lab_x, y, lab_w, bh, lid, lname, kind="band", fs=7.0, fs_title=8.0)
        F.box(band_x0, y, band_x1 - band_x0, bh, kind="band", label=f"{lid} band", round_=0.08)
        widths = [need_w(F, t, b, ch) for t, b, k, ch in comps]
        g = (avail - sum(widths)) / (len(widths) + 1)
        assert g >= 0.10, f"{lid}: components too wide (gap {g:.2f} cm)"
        extra = (g - 0.12) * (len(widths) + 1) / len(widths) if g > 0.12 else 0.0
        widths = [w + extra for w in widths]
        g = (avail - sum(widths)) / (len(widths) + 1)
        print(f"{lid}: slack per gap {g:.2f} cm; widths {[round(w, 2) for w in widths]}")
        x = cx0 + g
        by, bhh = y + 0.12, bh - 0.24
        for (t, b, k, ch), w in zip(comps, widths):
            if ch:
                # title and body in the upper part, two style chips at the bottom
                F.box(x, by, w, bhh, kind=k, label=t, round_=0.08)
                F.text(x + w / 2, by + bhh - 0.10, t, fs=FS_T, weight="bold", va="top")
                F.text(x + w / 2, by + bhh - 0.10 - 0.33, b, fs=FS_B, va="top")
                cws = [F.text_width(c, FS_B) + 0.26 for c in ch]
                cx = x + (w - (sum(cws) + 0.08 * (len(cws) - 1))) / 2
                for c, cw, ck in zip(ch, cws, ["obs", "cf"]):
                    F.box(cx, by + 0.08, cw, 0.32, None, c, kind=ck, fs=FS_B, round_=0.05)
                    cx += cw + 0.08
            else:
                F.box(x, by, w, bhh, t, b, kind=k, fs=FS_B, fs_title=FS_T, round_=0.08)
            x += w + g
        F.box(sp1_x, y, pl_w, bh, None, std, kind="plain", fs=7.0)
        F.box(sp2_x, y, pl_w, bh, None, adm, kind="plain", fs=7.0)
        if i < 4:
            ay0, ay1 = y + bh, y + bh + gap
            F.arrow(band_x0 + 0.30, ay0, band_x0 + 0.30, ay1, None, lw=1.2)
            F.text(band_x0 + 0.55, (ay0 + ay1) / 2, interfaces[i], fs=7.0, style="italic", ha="left")
            assert band_x0 + 0.55 + F.text_width(interfaces[i], 7.0, style="italic") < band_x1, interfaces[i]

    # input and output interfaces
    F.arrow(band_x0 + 0.30, base - 0.48, band_x0 + 0.30, base, None, lw=1.2)
    F.text(band_x0 + 0.55, base - 0.24, inp, fs=7.0, style="italic", ha="left")
    assert band_x0 + 0.55 + F.text_width(inp, 7.0, style="italic") < band_x1
    top5 = base + 4 * (bh + gap) + bh
    F.arrow(band_x0 + 0.30, top5, band_x0 + 0.30, top5 + 0.50, None, lw=1.2)
    F.text(band_x0 + 0.55, top5 + 0.26, out, fs=7.0, style="italic", ha="left")
    assert band_x0 + 0.55 + F.text_width(out, 7.0, style="italic") < band_x1

    # plane headers
    F.box(sp1_x, top5 + 0.12, pl_w, 0.66, None, "Standards\nplane", kind="band", fs=7.0)
    F.box(sp2_x, top5 + 0.12, pl_w, 0.66, None, "Admissibility\nand privacy", kind="band", fs=7.0)

    # write-back path from L5 to the L2 band (dashed vermillion, as all counterfactual items)
    yb2 = base + 1 * (bh + gap) + bh / 2
    y5 = base + 4 * (bh + gap) + bh / 2
    xr = band_x1 + gutter / 2
    dash = (0, (4, 2))
    F.line([band_x1, xr], [y5, y5], lw=1.2, ls=dash, color=VERMILLION)
    F.line([xr, xr], [y5, yb2], lw=1.2, ls=dash, color=VERMILLION)
    F.arrow(xr, yb2, band_x1 + 0.02, yb2, None, lw=1.2, ls=dash, color=VERMILLION)
    F.text(xr, (y5 + yb2) / 2, "write-back: ledger entries, derived and counterfactual sets",
           fs=7.0, style="italic", rotation=90, bg="white")

    # key: two rows
    F.legend_row([("obs", "Observed (acquired) evidence"),
                  ("cf", "Counterfactual or derived evidence (generated, labelled)"),
                  ("proposed", "Proposed model component")], 0.12, 0.50, gap=0.40, w=0.50, h=0.28)
    xe = F.legend_row([("store", "Ledger"), ("module", "Supporting module")], 0.12, 0.10, gap=0.40,
                      w=0.50, h=0.28)
    F.arrow(xe, 0.24, xe + 0.55, 0.24, None, lw=1.2)
    t1 = "interface (label names the artefact passed)"
    F.text(xe + 0.67, 0.24, t1, fs=7.0, ha="left")
    xe2 = xe + 0.67 + F.text_width(t1, 7.0) + 0.40
    F.arrow(xe2, 0.24, xe2 + 0.55, 0.24, None, lw=1.2, ls=dash, color=VERMILLION)
    F.text(xe2 + 0.67, 0.24, "write-back to L2", fs=7.0, ha="left")
    return F


if __name__ == "__main__":
    import sys
    f = build()
    probs = f.check()
    print("\n".join(probs) if probs else "no overflow")
    print(f.save(sys.argv[1] if len(sys.argv) > 1 else "."))
