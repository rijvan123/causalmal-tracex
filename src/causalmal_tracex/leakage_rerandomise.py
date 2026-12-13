# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S4 diagnostic for the E3 rows of the P6 leakage check: re-randomisation spread.

The DeLong interval of one artefact-only AUC treats the out-of-fold scores as fixed. It ignores two sources of
variation that dominate when a one-vs-rest family has only 20-80 positives: which records the matched Bernoulli
selection happens to treat, and the anti-learning bias of grouped cross-validation (a training fold sees the
complement of its test fold's chance imbalance). This script repeats the whole E3 check R times with fresh
selection, setting and rate draws, and reports per row the mean AUC, its spread and the share of runs outside
[0.45, 0.55]. Rows whose re-randomisation mean stays inside [0.45, 0.55] carry no systematic artefact signal; rows
whose mean interval lies outside carry content-dependent visibility (a real leak of the artefact measure).

Usage: python -I leakage_rerandomise.py <derived_dir> <results_dir> [R]
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex import interventions as iv  # noqa: E402
from causalmal_tracex import leakage  # noqa: E402
from causalmal_tracex.s4_interventions_run import e_tabular_leakage  # noqa: E402

leakage.LGB_PARAMS["n_jobs"] = 2                                                  # share the CPU with other runs
SEED0 = 20261208


def main():
    derived, res = sys.argv[1:3]
    R = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    X3 = np.load(os.path.join(derived, "e3", "e3_X.npy"))
    m3 = pd.read_csv(os.path.join(derived, "e3", "e3_meta.csv"), dtype={"family_head": str})
    b3 = json.load(open(os.path.join(derived, "e3", "e3_feature_groups.json")))["groups"]
    groups3 = {g: list(range(*v)) for g, v in b3.items()}
    fams = m3[m3.family_head != "other"].family_head.value_counts().index[:5]       # same five families as P6
    tmpl = iv.packer_template()
    settings = [("missing", u, mch) for u in ("features", "groups") for mch in iv.MECHANISMS] + \
               [("packing", "replace", ""), ("packing", "mask", ""), ("header", "tamper", "")]
    rows = []
    t0 = time.time()
    for r in range(R):
        rng = np.random.default_rng(SEED0 + 1000 + r)                              # fresh draws per repetition
        for fam in fams:
            y3 = (m3.family_head == fam).astype(int).to_numpy()
            for o in e_tabular_leakage("E3", X3, y3, m3.group_id.to_numpy(), groups3, rng, target=f"family_{fam}",
                                       settings=settings, bounds=b3, template=tmpl):
                o["run"] = r
                rows.append(o)
        print(time.strftime("%H:%M:%S"), "run", r, "done", round(time.time() - t0, 1), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(res, "leakage", "p6_e3_rerandomisation_runs.csv"), index=False)
    orig = pd.read_csv(os.path.join(res, "leakage", "p6_leakage_check.csv"))
    orig = orig[orig.modality == "E3"].set_index(["target", "families"])
    out = []
    for (tgt, fam), g in df.groupby(["target", "families"], sort=False):
        a = g.auc.to_numpy()
        m, s = float(np.mean(a)), float(np.std(a, ddof=1))
        lo, hi = m - 1.96 * s / np.sqrt(len(a)), m + 1.96 * s / np.sqrt(len(a))
        verdict = ("no systematic signal" if (lo >= 0.45 and hi <= 0.55) else
                   "systematic signal" if (hi < 0.45 or lo > 0.55) else "undecided")
        o = orig.loc[(tgt, fam)] if (tgt, fam) in orig.index else None
        out.append({"target": tgt, "families": fam, "runs": len(a), "auc_mean": m, "auc_sd": s,
                    "mean_lo": lo, "mean_hi": hi, "auc_p2_5": float(np.percentile(a, 2.5)),
                    "auc_p97_5": float(np.percentile(a, 97.5)), "share_outside_045_055": float(np.mean((a < .45) | (a > .55))),
                    "original_auc": None if o is None else float(o.auc),
                    "original_delong_halfwidth": None if o is None else float((o.hi - o.lo) / 2),
                    "pos": int(g.pos.iloc[0]), "verdict": verdict})
    pd.DataFrame(out).to_csv(os.path.join(res, "leakage", "p6_e3_rerandomisation.csv"), index=False)
    print(pd.DataFrame(out)[["target", "families", "auc_mean", "auc_sd", "mean_lo", "mean_hi", "original_auc",
                             "verdict"]].to_string())


if __name__ == "__main__":
    main()
