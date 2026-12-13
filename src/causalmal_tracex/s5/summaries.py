# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Result tables from the per-job outputs of the memorisation, counterfactual-quality, window-length and CPU-cost jobs
(results/privacy, results/supplementary, results/cost). Every value is 'measured'."""
import glob
import json
import os

import numpy as np
import pandas as pd

from causalmal_tracex.s5.common import RES, WORK


def _d(*p):
    q = os.path.join(RES, *p)
    os.makedirs(q, exist_ok=True)
    return q


def privacy():
    mia = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(WORK, "privacy", "mia_*.csv")))],
                    ignore_index=True)
    mia["source"] = "measured"
    mia.to_csv(os.path.join(_d("privacy"), "membership_inference_by_seed.csv"), index=False)
    g = mia.groupby(["modality", "design", "model", "attack"])
    s = g.agg(seeds=("seed", "nunique"), auc_mean=("auc", "mean"), auc_sd=("auc", "std"), lo_min=("auc_lo", "min"),
              hi_max=("auc_hi", "max"), advantage_mean=("advantage", "mean"),
              tpr_at_fpr1_mean=("tpr_at_fpr1", "mean")).reset_index()
    s["source"] = "measured"
    s.to_csv(os.path.join(_d("privacy"), "membership_inference_summary.csv"), index=False)
    cf = []
    for f in sorted(glob.glob(os.path.join(WORK, "privacy", "cfq_*.json"))):
        cf.append(json.load(open(f)))
    cf = pd.DataFrame(cf)
    cf["source"] = "measured"
    cf.to_csv(os.path.join(_d("privacy"), "counterfactual_quality_dcr_by_seed.csv"), index=False)
    num = [c for c in cf.columns if c not in ("modality", "seed", "source", "seconds") and cf[c].dtype != object]
    cs = cf.groupby("modality")[num].agg(["mean", "std"])
    cs.columns = [f"{a}_{b}" for a, b in cs.columns]
    cs = cs.reset_index()
    cs["seeds"] = cf.groupby("modality").seed.nunique().to_numpy()
    cs["source"] = "measured"
    cs.to_csv(os.path.join(_d("privacy"), "counterfactual_quality_dcr_summary.csv"), index=False)
    return s, cs


def winlen():
    rows = []
    for f in sorted(glob.glob(os.path.join(WORK, "winlen", "winlen_*s.json"))):
        j = json.load(open(f))
        flat = {}
        for k, v in j.items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    flat[f"{k} | {k2}"] = v2
            elif isinstance(v, list):
                flat[k] = ";".join(str(x) for x in v)
            else:
                flat[k] = v
        rows.append(flat)
    df = pd.DataFrame(rows).sort_values("window_s")
    df["source"] = "measured"
    df.to_csv(os.path.join(_d("supplementary"), "window_length_sensitivity.csv"), index=False)
    return df


def cpu():
    rows = []
    for f in sorted(glob.glob(os.path.join(RES, "cost", "cpu_cost_*.json"))):
        j = json.load(open(f))
        for K, s in j.get("verify_s_per_attribution", {}).items():
            rows.append({"modality": j["modality"], "K": int(K), "verify_s_per_attribution": s,
                         "train_total_s": j.get("train_total_s"), "train_head_s": j.get("train_head_s"),
                         "train_graph_mech_s": j.get("train_graph_mech_s"),
                         "calibration_bounds_s": j.get("calibration_bounds_s"), "cores": len(j.get("cores", [])),
                         "torch_threads": j.get("torch_threads"), "source": "measured"})
    df = pd.DataFrame(rows)
    if len(df):
        df.to_csv(os.path.join(_d("cost"), "cpu_cost_by_K.csv"), index=False)
    return df


def run_all():
    out = {}
    for name, fn in (("privacy", privacy), ("winlen", winlen), ("cpu", cpu)):
        try:
            out[name] = fn()
        except (ValueError, FileNotFoundError, KeyError) as e:                    # job outputs not there yet
            out[name] = str(e)
    return out
