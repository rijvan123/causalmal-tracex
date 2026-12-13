# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""CPU cost on two vCPUs (Fig. 10d). One job per modality, pinned to cores {0, 1} with two PyTorch threads and run
alone (workers = 1): (i) training of the causal model of seed 20261208 with the S5 epochs (head and mechanism/graph
blocks timed separately; the fitted model is discarded, the stored S5 model is not touched); (ii) one-off gate
calibration cost (Tian-Pearl terms); (iii) verification seconds per attribution for K in {2, 5, 10, 20} on a fixed
sample of test attributions (method only, comparators off). Peak resident memory comes from the job runner.
E1 runs as two jobs (training, then calibration and verification) so that each fits one 10-min chunk; the second job
adds the training times of the first to the same output file."""
import json
import os
import time

import numpy as np
import torch

from causalmal_tracex.models import cmt as C
from causalmal_tracex.s5 import verify as V
from causalmal_tracex.s5.common import RES, SEED0, WORK, jdump, say, sid
from causalmal_tracex.s5.train import EPOCHS, build, load_model, pdir

N_ATT = {"E1": 12, "E2": 60, "E3": 60}


def job_cpu(mod, part="all", log=say):
    os.sched_setaffinity(0, {0, 1})
    torch.set_num_threads(2)
    t0 = time.time()
    out = {"modality": mod, "cores": sorted(os.sched_getaffinity(0)), "torch_threads": torch.get_num_threads()}
    pf = os.path.join(WORK, "cpu", f"cpu_{mod}_train.json")
    m, d, S = build(mod, SEED0, "cmt")
    if part in ("all", "train"):
        # (i) training cost
        eh, em = EPOCHS[mod]
        m.fit(S["fit"], S["validation"], epochs_head=eh, epochs_mech=em, log=lambda s: None)
        out.update({"train_head_s": m.timing.get("head_fit_s"), "train_graph_mech_s": m.timing.get("graph_fit_s"),
                    "train_total_s": m.timing.get("fit_s"), "epochs_head": eh, "epochs_mech": em,
                    "train_job_s": time.time() - t0})
        if part == "train":
            os.makedirs(os.path.dirname(pf), exist_ok=True)
            jdump(out, pf)
            log(f"cpu {mod} training: head {out['train_head_s']:.0f}s, mechanisms {out['train_graph_mech_s']:.0f}s")
            return {"seconds": time.time() - t0}
    else:
        out.update({k: v for k, v in json.load(open(pf)).items() if k.startswith("train_") or k.startswith("epochs_")})
    del m
    # (ii) calibration and (iii) verification vs K on the stored model
    m = load_model(mod, SEED0, "cmt")
    pr = np.load(os.path.join(pdir(mod), f"cmt_s{SEED0}.npz"))
    donors = V.Donors(m, pr["fit"])
    te = S["test"]
    Pt = pr["test"]
    att = V.attributions(m, Pt)
    rng = np.random.default_rng(sid("cpu", mod))
    pick = sorted(rng.choice(len(att), min(N_ATT[mod], len(att)), replace=False).tolist())
    att_s = [att[q] for q in pick]
    labels = sorted(set(a for _, a in att_s))
    tabk = None if mod == "E1" else V.Tab(m)
    tb = time.time()
    bounds = V.bounds_e1(m, donors, rng, labels) if mod == "E1" else V.bounds_tab(m, tabk, donors, rng, labels)
    m.bounds = bounds
    out["calibration_bounds_s"] = time.time() - tb
    out["calibration_bounds_labels"] = len(labels)
    X = np.asarray(d.X[te])
    ks = {}
    for K in (2, 5, 10, 20):
        C.K_CF = K
        t = time.time()
        if mod == "E1":
            V.verify_e1(m, X, d.lengths[te], d.env[te], Pt, att_s, donors, rng, K=K, comparators=False)
        else:
            V.verify_tab(m, tabk, X, d.env[te], Pt, att_s, donors, rng, K=K, bounds=bounds, comparators=False)
        ks[K] = (time.time() - t) / max(len(att_s), 1)
        log(f"cpu {mod} K={K}: {ks[K]:.3f} s per attribution")
    out["verify_s_per_attribution"] = {str(k): v for k, v in ks.items()}
    out["n_attributions_timed"] = len(att_s)
    out["seconds"] = time.time() - t0 + (out.get("train_job_s", 0.0) if part == "verify" else 0.0)
    os.makedirs(os.path.join(RES, "cost"), exist_ok=True)
    jdump(out, os.path.join(RES, "cost", f"cpu_cost_{mod}.json"))
    log(f"cpu {mod}: train {out['train_total_s']:.0f}s, bounds {out['calibration_bounds_s']:.0f}s")
    return {"seconds": out["seconds"]}


def jobs():
    M = "causalmal_tracex.s5.cpu_cost"
    return [{"id": f"cpu_{mod}", "module": M, "fn": "job_cpu", "args": [mod], "est": {"E2": 90, "E3": 120}[mod]}
            for mod in ("E2", "E3")] + \
        [{"id": "cpu_E1_train", "module": M, "fn": "job_cpu", "args": ["E1", "train"], "est": 380},
         {"id": "cpu_E1_verify", "module": M, "fn": "job_cpu", "args": ["E1", "verify"], "est": 330,
          "after": ["cpu_E1_train"]}]
