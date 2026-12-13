# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Supplementary Fig. S1: S5 evaluation protocol (data -> splits -> models -> evaluated sets -> tests).
Usage: python -I fig_s1_protocol.py <outdir>"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figkit as fk  # noqa: E402


def main():
    out = sys.argv[1]
    f = fk.Fig("SuppFigS1_evaluation_protocol", 16.0, 13.6)
    W = 16.0
    # row titles
    rows = [(12.55, "Data (S4, frozen)"), (10.35, "Splits (group-aware, temporal)"), (7.75, "Models (5 seeds)"),
            (4.95, "Evaluated sets"), (2.05, "Tests and outputs")]
    for y, t in rows:
        f.text(0.15, y + 0.62, t, fs=8.0, ha="left", weight="bold")
    # data
    dx = [(0.15, "E1 (D1)", "778 Windows\nincidents; 24 heads"), (2.82, "E1 (D3)", "78 cross-source\nrecords"),
          (5.49, "E2 (D2)", "57,600 memory\nrecords; 16 classes"), (8.16, "E3 (D4)", "3,092 PE files;\n73 classes"),
          (10.83, "Semi-synthetic E1", "1,990 records with\nknown causes"), (13.50, "Replays (E1)", "n = 9 real\nanti-forensic records")]
    for x, t, b in dx:
        f.box(x, 11.35, 2.45, 1.15, title=t, body=b, kind="obs", fs=7.0, fs_title=7.5)
    # splits
    f.box(0.15, 9.15, 7.75, 1.15, title="Training period", kind="module", fs=7.0, fs_title=7.5,
          body="fit 70%  →  validation 10% (epoch, temperature, thresholds)  →\ncalibration 20% (ID evaluation, conformal gate, C−)")
    f.box(8.1, 9.15, 7.75, 1.15, title="Test periods (temporal shift)", kind="module", fs=7.0, fs_title=7.5,
          body="E1 2025H1–2026H2 (329 incidents);  E2 2019–2021 (40,954);\nE3 2019H1–2020H2 (1,035 files, 600 unseen families)")
    for x, t, b, k in [(0.15, "CausalMal-TraceX", "head + SCM; gate\nα = 0.10, φ = 0.05, K = 10", "proposed"),
                       (3.35, "Ablations", "λ_inv = 0, λ_cf = 0;\ngraph full / empty / no lag", "module"),
                       (6.55, "R0 correlational", "LightGBM, XGBoost,\nLogReg, MLP, deep head", "module"),
                       (9.75, "R1 explainers", "TreeSHAP, Integrated\nGradients, DiCE", "module"),
                       (12.95, "R2 causal", "V-REx, NOTEARS-MB,\nTARNet, SCM, no gate", "module")]:
        f.box(x, 6.55, 2.9, 1.15, title=t, body=b, kind=k, fs=7.0, fs_title=7.5)
    sets = [(0.15, "ID", "calibration split\n(training period)", "obs"),
            (2.82, "Temporal", "per test period;\nAUT", "obs"),
            (5.49, "Cross-source", "E1: D1 → D3", "obs"),
            (8.16, "Interventions", "nuisance, anti-forensic;\n5 rates", "cf"),
            (10.83, "Base-rate streams", "π = 1%, 5%, 10%;\n20 streams each", "obs"),
            (13.50, "Known causes", "semi-synthetic test\n(403 records)", "cf")]
    for x, t, b, k in sets:
        f.box(x, 3.75, 2.45, 1.15, title=t, body=b, kind=k, fs=7.0, fs_title=7.5)
    tests = [(0.15, "P1, P2", "paired bootstrap;\nHolm; δ = 0.02"), (2.82, "P3", "McNemar (hit@1);\nbootstrap (top 3)"),
             (5.49, "P4, P5", "coverage, CP bounds;\nFVR per period"), (8.16, "P6", "artefact-only AUC;\nre-randomisation"),
             (10.83, "Ledger, privacy", "overhead, tamper;\nMIA, DCR"), (13.50, "Cost, case study", "2 vCPUs; E1-0747\nreplayed T1685.005")]
    for x, t, b in tests:
        f.box(x, 0.85, 2.45, 1.15, title=t, body=b, kind="module" if t.startswith("P") else "store", fs=7.0, fs_title=7.5)
    # flow arrows between rows
    for y1, y2 in ((11.35, 10.30), (9.15, 7.70), (6.55, 4.90), (3.75, 2.00)):
        f.arrow(W / 2, y1, W / 2, y2, lw=1.2)
    f.legend_row([("obs", "observed evidence"), ("cf", "intervened or counterfactual evidence"),
                  ("proposed", "proposed method"), ("store", "provenance, privacy and cost")], 0.2, 0.25)
    probs = f.check()
    rep = f.save(out)
    rep["problems"] = probs
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
