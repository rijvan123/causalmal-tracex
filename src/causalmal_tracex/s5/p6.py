# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""P6 for E1 at S5 (S4 decision D5): re-randomisation spread of the E1 intervention-leakage check.

Each repetition redraws the matched Bernoulli selection (rho = 0.5 within anti-forensic-label strata), the setting
(9 anti-forensic + 12 missingness settings) and the rate for every usable D1 incident, recomputes the artefact
features (artefact change, rate, removed share, added events, relative time, family and variant codes) exactly as
the S4 check did, and fits the artefact-only model with grouped cross-validation (artefact_only_auc). Targets: the
anti-forensic label and the five most frequent parent techniques. Per target: mean AUC over repetitions, its
spread, the interval of the mean and the share of runs outside [0.45, 0.55]; verdict 'no systematic signal' when the
interval of the mean lies inside [0.45, 0.55]."""
import os
import time

import numpy as np
import pandas as pd

from causalmal_tracex import interventions as iv
from causalmal_tracex import leakage
from causalmal_tracex.e1_features import FeatureSpec, load_incident_events
from causalmal_tracex.e1_intervene import SETTINGS_E1, run_incident
from causalmal_tracex.s5.common import DERIVED, RES, S4RES, SEED0, WORK, jdump, say

AF_PREFIX = ("T1685", "T1070", "T1690")
R_TOTAL = 10


def incidents():
    inc = pd.read_csv(os.path.join(S4RES, "e1", "d1_incidents.csv"), dtype=str).fillna("")
    tm = pd.read_csv(os.path.join(DERIVED, "e1", "e1_trace_meta.csv"))
    inc = inc.merge(tm[["incident_id", "n_events"]], on="incident_id")
    return inc[inc.n_events > 0].reset_index(drop=True)


def job_p6(r, log=say):
    leakage.LGB_PARAMS["n_jobs"] = 2
    t0 = time.time()
    inc = incidents()
    spec = FeatureSpec.from_json(os.path.join(DERIVED, "e1", "e1_feature_spec.json"))
    rng = np.random.default_rng(SEED0 + 2000 + r)                                  # fresh draws per repetition
    af = inc.techniques_v20_1.map(lambda x: int(any(t.startswith(AF_PREFIX) for t in x.split(";") if t))).to_numpy()
    sel = iv.select_matched(af, 0.5, rng)
    A0, A1, fps = [], [], []
    for i, row in inc.iterrows():
        setting = None
        if sel[i]:
            fam, var = SETTINGS_E1[rng.integers(len(SETTINGS_E1))]
            setting = (fam, var, float(rng.choice(iv.RATES)))
        seed = int(rng.integers(2**31))
        ev = load_incident_events(row.oids.split(";"), os.path.join(DERIVED, "e1_events"))
        o = run_incident(ev, spec, setting, seed)
        A0.append(o["art0"])
        A1.append(o["art1"])
        fps.append(o["fp"])
    A0, A1, fps = np.array(A0), np.array(A1), pd.DataFrame(fps)
    fam_code = pd.factorize(fps.family.fillna("none"))[0]
    var_code = pd.factorize(fps.get("variant", pd.Series([""] * len(fps))).fillna(""))[0]
    F = np.column_stack([A1 - A0, fps.get("rate", pd.Series(0.0, index=fps.index)).fillna(0).to_numpy(),
                         fps.get("removed_share", pd.Series(0.0, index=fps.index)).fillna(0).to_numpy(),
                         fps.get("n_added", pd.Series(0, index=fps.index)).fillna(0).to_numpy(),
                         fps.get("t_rel", pd.Series(0.0, index=fps.index)).fillna(0).to_numpy(), fam_code, var_code])
    grp = inc.group_id.to_numpy()
    targets = {"anti_forensic_label": af}
    labs = inc.techniques_v20_1.map(lambda x: {t.split(".")[0] for t in x.split(";") if t})
    top = pd.Series([t for L in labs for t in L]).value_counts().index[:5]
    for t in top:
        targets[f"technique_{t}"] = labs.map(lambda L, t=t: int(t in L)).to_numpy()
    rows = []
    for name, y in targets.items():
        res = leakage.artefact_only_auc(F, y, grp, seed=0)
        rows.append({"run": r, "target": name, "n_selected": int(sel.sum()), **res})
    out = os.path.join(WORK, "p6")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, f"p6_e1_run{r}.csv"), index=False)
    log(f"p6 E1 run {r}: " + "; ".join(f"{x['target']} {x['auc']:.3f}" for x in rows) + f" ({time.time() - t0:.0f}s)")
    return {"seconds": time.time() - t0}


def summarise():
    runs = [pd.read_csv(os.path.join(WORK, "p6", f)) for f in sorted(os.listdir(os.path.join(WORK, "p6")))
            if f.startswith("p6_e1_run")]
    df = pd.concat(runs, ignore_index=True)
    orig = pd.read_csv(os.path.join(S4RES, "leakage", "p6_leakage_check.csv"))
    orig = orig[(orig.modality == "E1") & orig.families.str.startswith("all E1")].set_index("target")
    out = []
    for tgt, g in df.groupby("target", sort=False):
        a = g.auc.to_numpy()
        m, s = float(np.mean(a)), float(np.std(a, ddof=1))
        lo, hi = m - 1.96 * s / np.sqrt(len(a)), m + 1.96 * s / np.sqrt(len(a))
        verdict = ("no systematic signal" if (lo >= 0.45 and hi <= 0.55) else
                   "systematic signal" if (hi < 0.45 or lo > 0.55) else "undecided")
        o = orig.loc[tgt] if tgt in orig.index else None
        out.append({"modality": "E1", "target": tgt, "runs": len(a), "auc_mean": m, "auc_sd": s, "mean_lo": lo,
                    "mean_hi": hi, "auc_p2_5": float(np.percentile(a, 2.5)), "auc_p97_5": float(np.percentile(a, 97.5)),
                    "share_outside_045_055": float(np.mean((a < .45) | (a > .55))),
                    "s4_single_run_auc": None if o is None else float(o.auc),
                    "s4_delong_lo": None if o is None else float(o.lo), "s4_delong_hi": None if o is None else float(o.hi),
                    "pos": int(g.pos.iloc[0]), "verdict": verdict, "source": "measured"})
    os.makedirs(os.path.join(RES, "leakage"), exist_ok=True)
    df.to_csv(os.path.join(RES, "leakage", "p6_e1_rerandomisation_runs.csv"), index=False)
    pd.DataFrame(out).to_csv(os.path.join(RES, "leakage", "p6_e1_rerandomisation.csv"), index=False)
    return pd.DataFrame(out)


def jobs():
    return [{"id": f"p6_e1_run{r}", "module": "causalmal_tracex.s5.p6", "fn": "job_p6", "args": [r], "est": 150}
            for r in range(R_TOTAL)]
