# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S4 dry run: every component of R0-R2 and CausalMal-TraceX on a 5% time-stratified subset of each modality,
with wall-clock timing compared with the S0 CPU timing (v6 denoiser, same size class). Numbers are smoke checks of
the pipeline, labelled 'dry run', never results.

Usage: python -I dryrun.py <derived_dir> <results_dir> <keys_dir> [epochs]
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex.ledger import Ledger  # noqa: E402
from causalmal_tracex.models import baselines as B  # noqa: E402
from causalmal_tracex.models import cmt as C  # noqa: E402
from causalmal_tracex.models.data import load_e1, load_e2, load_e3, time_stratified_subset  # noqa: E402

S0_TIMING = {"E1": {"records": 40000, "epoch_s": 1.34, "params_M": 1.1, "shape": "40,000 x 256"},
             "E2": {"records": 58168, "epoch_s": 0.67, "params_M": 0.2, "shape": "58,168 x 55"},
             "E3": {"records": 3095, "epoch_s": 0.42, "params_M": 5.4, "shape": "3,095 x 2,381"}}
SEED = 20261208


def macro_f1(d, P, idx, tau=None):
    if d.multilabel:
        Y = d.Y[idx]
        cols = [a for a in range(Y.shape[1]) if Y[:, a].sum() > 0]
        if not cols:
            return float("nan")
        t = np.full(Y.shape[1], 0.5) if tau is None else tau
        return float(f1_score(Y[:, cols], (P >= t)[:, cols], average="macro", zero_division=0))
    return float(f1_score(d.Y[idx], P.argmax(1), average="macro", zero_division=0))


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(d, res_dir, ledger, epochs):
    torch.set_num_threads(4)
    say(d.name, "start")
    rng = np.random.default_rng(SEED)
    t_all = time.time()
    sub = time_stratified_subset(d, 0.05, seed=SEED)
    sp = {s: sub[d.split[sub] == s] for s in ("fit", "validation", "calibration", "test")}
    rep = {"modality": d.name, "subset_size": int(len(sub)), "full_size": int(len(d.split)),
           "subset_by_split": {k: int(len(v)) for k, v in sp.items()}, "label": "dry run (5% subset), not a result"}
    tr = sp["fit"]
    # ---------------- R0
    t = time.time()
    r0 = B.fit_r0(d, tr, seed=SEED)
    P = B.predict_r0(d, r0, sp["test"])
    rep["R0"] = {n: {"fit_s": round(s, 3), "macro_f1_dry": macro_f1(d, P[n], sp["test"])} for n, (m, s) in r0.items()}
    rep["R0_seconds"] = time.time() - t
    say(d.name, "R0 done", round(rep["R0_seconds"], 1))
    # ---------------- positives for explanations: first attributed label of the first test records
    a = int(np.argmax(d.Y[tr].sum(0))) if d.multilabel else int(np.bincount(d.Y[tr]).argmax())
    q = sp["test"][:3]
    t = time.time()
    rep["R1"] = {"label": d.classes[a],
                 "TreeSHAP": B.treeshap_groups(d, r0["LightGBM"][0], q, a)}
    tm = B.fit_torch_mlp(d, tr, seed=SEED)
    rep["R1"]["IntegratedGradients"] = B.ig_groups(d, tm, q, a)
    td = time.time()
    rep["R1"]["DiCE"] = B.dice_groups(d, r0["MLP"][0], tr, q[:2], a, seed=SEED)
    rep["R1"]["DiCE_seconds"] = time.time() - td
    rep["R1_seconds"] = time.time() - t
    say(d.name, "R1 done", round(rep["R1_seconds"], 1))
    # ---------------- R2
    t = time.time()
    vr = B.fit_vrex(d, tr, seed=SEED)
    rep["R2"] = {"VREx_fit_s": time.time() - t}
    t2 = time.time()
    nt = B.fit_notears_mb(d, tr, a=a, seed=SEED)
    rep["R2"].update({"NOTEARS_nodes": nt["n_nodes"], "NOTEARS_s": nt["seconds"], "markov_blanket": [int(x) for x in nt["mb"]]})
    t3 = time.time()
    g0 = list(d.node_groups)[0]
    ate, _ = B.tarnet_group_effect(d, tr, g0, a=a, seed=SEED)
    rep["R2"].update({"TARNet_group": g0, "TARNet_ATE_dry": ate, "TARNet_s": time.time() - t3})
    rep["R2_seconds"] = time.time() - t
    say(d.name, "R2 done", round(rep["R2_seconds"], 1))
    # ---------------- CausalMal-TraceX
    t = time.time()
    model = C.CausalMalTraceX(d, seed=SEED)
    hist = model.fit(tr, sp["validation"] if len(sp["validation"]) else tr, epochs=epochs, log=lambda s: None)
    n_params = sum(p.numel() for p in model.params())
    mh = hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in model.params())).hexdigest()
    ledger.append(f"model-{d.name}", mh, "attribute", model_hash=mh, seed=SEED)
    say(d.name, "CMT fitted", round(model.timing["fit_s"], 1))
    model.calibrate(sp["calibration"])
    Pc = model.proba(model.predict_logits(sp["test"]))
    rep["CMT"] = {"params": int(n_params), "params_M": n_params / 1e6, "epochs": epochs, "history": hist,
                  "epoch_s": model.timing["epoch_s"], "fit_s": model.timing["fit_s"], "temperature": model.temp,
                  "macro_f1_dry": macro_f1(d, Pc, sp["test"], model.tau if d.multilabel else None),
                  "edges_kept": int((model.mech.adjacency() > 0).sum()), "graph_levels": len(model.levels)}
    # donor pools: records without the attribution (E2: benign) from the fit split
    if d.multilabel:
        donors = tr[d.Y[tr][:, a] == 0]
    elif d.benign_class >= 0:
        donors = tr[d.Y[tr] == d.benign_class]
    else:
        donors = tr[d.Y[tr] != a]
    # Tian-Pearl terms and monotonicity for (a, best group) on calibration records
    tb = time.time()
    g_any = list(d.node_groups)[0]
    model.bounds = {(a, g_any): model.tian_pearl(sp["calibration"], a, g_any, donors, rng, n_max=20)}
    rep["CMT"]["tian_pearl"] = {f"{d.classes[a]}|{g_any}": model.bounds[(a, g_any)], "seconds": time.time() - tb}
    # wrong calibration attributions -> verification scores C- (equation (18))
    tw = time.time()
    Pcal = model.cal_p
    wrong = []
    cand = []
    for j, i in enumerate(sp["calibration"]):
        if d.multilabel:
            for b in np.flatnonzero(Pcal[j] >= model.tau):
                if d.Y[i, b] == 0:
                    cand.append((i, b))
        else:
            b = int(Pcal[j].argmax())
            if b != d.Y[i]:
                cand.append((i, b))
    for i, b in cand[:24]:                                                        # C- needs every wrong attribution,
        r = model.verify_record(i, b, donors if not d.multilabel else tr[d.Y[tr][:, b] == 0], donors, rng,
                                gate=False)                                       # so the gate does not filter them
        if r.get("s_a") is not None:
            wrong.append((r["s_a"], r["IE_best"]))
    model.wrong_scores = np.array(wrong) if wrong else None
    say(d.name, "wrong calibration scores", len(wrong), round(time.time() - tw, 1))
    rep["CMT"]["wrong_calibration_attributions"] = {"candidates": len(cand), "scored": len(wrong),
                                                    "seconds": time.time() - tw}
    # verify test attributions (K = 10) and time K = 20
    tv = time.time()
    outs = []
    for i in sp["test"][:3]:
        p = model.proba(model.predict_logits(np.array([i])))[0]
        b = int(np.argmax(p / model.tau)) if d.multilabel else int(p.argmax())
        outs.append(model.verify_record(i, b, donors if not d.multilabel else tr[d.Y[tr][:, b] == 0], donors, rng, ledger))
    rep["CMT"]["verifications"] = outs
    rep["CMT"]["gated_s_per_attribution"] = (time.time() - tv) / max(len(outs), 1)
    # full verification cost (gate bypassed, so abstentions on the tiny calibration subsets do not hide it)
    for K in (10, 20):
        C.K_CF = K
        tk = time.time()
        forced = []
        for i in sp["test"][:3]:
            p = model.proba(model.predict_logits(np.array([i])))[0]
            b = int(np.argmax(p / model.tau)) if d.multilabel else int(p.argmax())
            forced.append(model.verify_record(i, b, donors if not d.multilabel else tr[d.Y[tr][:, b] == 0], donors,
                                              rng, gate=False))
        rep["CMT"][f"verify_s_per_attribution_K{K}"] = (time.time() - tk) / max(len(forced), 1)
        rep["CMT"][f"forced_verifications_K{K}"] = forced
    C.K_CF = 10
    rep["CMT_seconds"] = time.time() - t
    # ---------------- timing against S0
    s0 = S0_TIMING[d.name]
    n_fit_full = int((d.split == "fit").sum())
    proj = model.timing["epoch_s"] * n_fit_full / max(len(tr), 1)
    rep["timing_vs_s0"] = {"s0_shape": s0["shape"], "s0_epoch_s": s0["epoch_s"], "s0_params_M": s0["params_M"],
                           "cmt_params_M": n_params / 1e6, "subset_fit_records": int(len(tr)),
                           "subset_epoch_s": model.timing["epoch_s"], "full_fit_records": n_fit_full,
                           "projected_full_epoch_s": proj, "ratio_to_s0_per_record":
                               (model.timing["epoch_s"] / max(len(tr), 1)) / (s0["epoch_s"] / s0["records"])}
    if d.name == "E3":                                                             # block-NOTEARS speed (S3 open item)
        th = time.time()
        for _ in range(100):
            model.mech.acyclicity()
        rep["CMT"]["e3_block_acyclicity_ms"] = (time.time() - th) * 10
    rep["total_s"] = time.time() - t_all
    json.dump(rep, open(os.path.join(res_dir, f"dryrun_{d.name}.json"), "w"), indent=1, default=float)
    return rep


def main():
    derived, res, keys = sys.argv[1:4]
    epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    out = os.path.join(res, "dryrun")
    os.makedirs(out, exist_ok=True)
    ledger = Ledger(os.path.join(out, "dryrun_ledger.jsonl"), os.path.join(keys, "ledger_ed25519.pem"), "CausalMal-TraceX S4 dry run")
    summary = {}
    for loader in (load_e2, load_e3, load_e1):
        d = loader(derived, res)
        t = time.time()
        r = run(d, out, ledger, epochs)
        summary[d.name] = {"total_s": time.time() - t, "timing_vs_s0": r["timing_vs_s0"],
                           "cmt_macro_f1_dry": r["CMT"]["macro_f1_dry"],
                           "verify_K10_s": r["CMT"]["verify_s_per_attribution_K10"],
                           "verify_K20_s": r["CMT"]["verify_s_per_attribution_K20"],
                           "outcomes": [v["outcome"] for v in r["CMT"]["verifications"]]}
        print(d.name, json.dumps(summary[d.name], default=float))
    close = ledger.close_run(os.path.join(out, "dryrun_ledger_close.json"))
    summary["ledger"] = close
    json.dump(summary, open(os.path.join(out, "dryrun_summary.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
