# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Window-length sensitivity (S2: 60-s windows, 30 s and 300 s in sensitivity). E1 window features are rebuilt from
the pseudonymised S4 event tables with Delta = 30 s or 300 s (T <= 240 windows, same feature specification; the
events-per-second feature keeps its 60-s scale, which standardisation removes), the causal model of seed 20261208 is
retrained with the S5 epochs, and attribution (macro-F1, macro ROC-AUC on the temporal test and the ID split), the
number of learned edges and the gate pass rate are compared with the 60-s model. One seed only (CPU budget)."""
import dataclasses
import os
import time

import numpy as np
import pandas as pd

from causalmal_tracex import e1_features as F
from causalmal_tracex.models import cmt as C
from causalmal_tracex.s5 import metrics as MT
from causalmal_tracex.s5 import verify as V
from causalmal_tracex.s5.common import DERIVED, RES, S4RES, SEED0, WORK, jdump, say
from causalmal_tracex.s5.datasets import load, splits
from causalmal_tracex.s5.train import EPOCHS, pdir


def build_X(window_ms):
    F.WINDOW_MS = int(window_ms)
    spec = F.FeatureSpec.from_json(os.path.join(DERIVED, "e1", "e1_feature_spec.json"))
    inc = pd.read_csv(os.path.join(S4RES, "e1", "d1_incidents.csv"), dtype=str).fillna("")
    oids = dict(zip(inc.incident_id, inc.oids))
    d = load("E1")
    X = np.zeros((len(d.meta), spec.T, spec.d), np.float32)
    L = np.zeros(len(d.meta), int)
    for k, iid in enumerate(d.meta.incident_id):
        ev = F.load_incident_events(oids[iid].split(";"), os.path.join(DERIVED, "e1_events"))
        Xi, _ = F.window_features(ev, spec)
        X[k, :len(Xi)] = Xi
        L[k] = max(len(Xi), 1)
    F.WINDOW_MS = 60_000
    return X, L


def evaluate(m, d, S):
    out = {}
    for name, key in (("ID (calibration split)", "calibration"), ("Temporal test", "test")):
        idx = S[key]
        P = m.predict_proba(idx)
        Y = d.Y[idx]
        W = np.ones((1, len(Y)), np.float32)
        mt = MT.all_metrics(W, "E1", Y, P, tau=m.tau, C=len(d.classes), R_rank=0)
        out[name] = {k: float(v[0]) for k, v in mt.items() if v is not None}
        if key == "test":
            att = V.attributions(m, P)
            g = m.gate(P, m.record_nll(idx), att)
            out[name]["n_attributions"] = len(att)
            out[name]["gate_pass_rate"] = float(np.mean([g[k][0] == "pass" for k in att])) if att else float("nan")
    return out


FIT_LIMIT_S = 420                                                                  # resumable fit within a 540-s chunk


def job_winlen(window_s, log=say):
    t0 = time.time()
    d0 = load("E1")
    S = splits(d0)
    os.makedirs(os.path.join(WORK, "winlen"), exist_ok=True)
    fcache = os.path.join(WORK, "winlen", f"features_{window_s}s.npz")            # features kept across chunks
    if os.path.exists(fcache):
        z = np.load(fcache)
        X, L, t_feat = z["X"], z["L"], float(z["t_feat"])
    else:
        X, L = build_X(window_s * 1000)
        t_feat = time.time() - t0
        np.savez(fcache + ".tmp.npz", X=X, L=L, t_feat=t_feat)
        os.replace(fcache + ".tmp.npz", fcache)
    d = dataclasses.replace(d0, X=X, lengths=L)
    import torch
    torch.manual_seed(SEED0)
    m = C.CausalMalTraceX(d, seed=SEED0, train_envs=d.env[np.r_[S["fit"], S["validation"], S["calibration"]]])
    eh, em = EPOCHS["E1"]
    ck = os.path.join(WORK, "winlen", f"fit_ckpt_{window_s}s.pt")                  # head state saved every epoch
    m.fit(S["fit"], S["validation"], epochs_head=eh, epochs_mech=em, log=lambda s: None, ckpt=ck,
          stop_at=t0 + FIT_LIMIT_S)
    m.calibrate(S["calibration"])
    res = {"window_s": window_s, "seed": SEED0, "feature_build_s": t_feat, "fit_s": m.timing.get("fit_s"),
           "head_fit_s_all_chunks": float(m.timing.get("head_fit_s", float("nan"))),
           "edges": [int(e) for e in m.mech.n_edges()], "best_epoch": int(m.best_epoch), "mean_windows": float(L.mean()),
           "share_trimmed_to_240": float((L >= 240).mean()), **{k: v for k, v in evaluate(m, d, S).items()}}
    os.makedirs(os.path.join(WORK, "winlen"), exist_ok=True)
    jdump(res, os.path.join(WORK, "winlen", f"winlen_{window_s}s.json"))
    log(f"window {window_s}s: test macro-F1 {res['Temporal test']['macro_f1']:.3f}, edges {res['edges']}, "
        f"{time.time() - t0:.0f}s")
    return {"seconds": time.time() - t0}


def job_ref60(log=say):
    """60-s reference: the stored S5 model of seed 20261208 evaluated the same way."""
    from causalmal_tracex.s5.train import load_model
    m = load_model("E1", SEED0, "cmt")
    d = m.d
    S = splits(d)
    res = {"window_s": 60, "seed": SEED0, "edges": [int(e) for e in m.mech.n_edges()], "best_epoch": int(m.best_epoch),
           "mean_windows": float(d.lengths.mean()), "share_trimmed_to_240": float((d.lengths >= 240).mean()),
           **evaluate(m, d, S)}
    os.makedirs(os.path.join(WORK, "winlen"), exist_ok=True)
    jdump(res, os.path.join(WORK, "winlen", "winlen_60s.json"))
    return {"seconds": 0}


def jobs():
    return [{"id": f"winlen_{w}s", "module": "causalmal_tracex.s5.winlen", "fn": "job_winlen", "args": [w], "est": 470}
            for w in (30, 300)] + [{"id": "winlen_60s", "module": "causalmal_tracex.s5.winlen", "fn": "job_ref60", "est": 60}]
