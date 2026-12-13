# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Memorisation and counterfactual quality (equations (21), (22)).

Membership inference. All splits are temporal (fit, then validation, then calibration), so a member/non-member
contrast also contains drift. Primary design: members = the latest |validation| fit records by time, non-members =
validation records (the period right after fit; never trained on). Secondary: random fit records vs calibration
records (more drift; an upper reference). Attack scores: negative attribution loss (every deep model) and, for
CausalMal-TraceX, negative mechanism NLL (likelihood attack). AUC with DeLong CI, advantage max(TPR - FPR), TPR at
FPR = 1%.

Counterfactual quality (up to 200 test attributions per seed; necessity counterfactuals of the three cited groups
with the K = 10 nearest donors): validity (attribution no longer made), MAD-scaled L1 proximity, sparsity (changed
node values), plausibility (conformal p-value of the 5-NN distance to training records against calibration
records) and DCR (distance to the closest training record), with DCR of real test and calibration records and
leave-one-out DCR of training records as reference. Node space: E2 standardised features, E3 block embeddings,
E1 mean and maximum of standardised window features."""
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from causalmal_tracex.s5 import metrics as MT
from causalmal_tracex.s5 import verify as V
from causalmal_tracex.s5.common import SEEDS, WORK, jdump, say, sid
from causalmal_tracex.s5.datasets import splits
from causalmal_tracex.s5.train import load_model, pdir

DEEP = ["cmt", "deep0", "TorchMLP", "VREx"]


def pv_dir():
    p = os.path.join(WORK, "privacy")
    os.makedirs(p, exist_ok=True)
    return p


def time_order(d, idx):
    """Positions of idx sorted by time (stable; ties keep file order)."""
    mt = d.meta.iloc[idx]
    if d.name == "E1":
        key = pd.to_datetime(mt["date"], errors="coerce").to_numpy().astype("datetime64[D]").astype(float)
    elif d.name == "E2":
        key = (mt["year"].astype(float) * 12 + mt["month"].astype(float)).to_numpy()
    else:
        key = pd.to_datetime(mt["appeared"], errors="coerce").to_numpy().astype("datetime64[D]").astype(float)
    return np.argsort(np.nan_to_num(key, nan=-1e18), kind="stable")


def losses(P, Y, multilabel):
    P = np.clip(P.astype(np.float64), 1e-7, 1 - 1e-7)
    if multilabel:
        return -(Y * np.log(P) + (1 - Y) * np.log(1 - P)).mean(1)
    return -np.log(P[np.arange(len(Y)), Y])


def attack(member_score, nonmember_score):
    y = np.r_[np.ones(len(member_score)), np.zeros(len(nonmember_score))]
    s = np.r_[member_score, nonmember_score].astype(np.float64)
    dl = MT.delong(y, s)
    o = np.argsort(-s, kind="stable")
    tpr = np.cumsum(y[o]) / y.sum()
    fpr = np.cumsum(1 - y[o]) / (1 - y).sum()
    ok = fpr <= 0.01
    return {"auc": dl["auc"], "auc_lo": dl["lo"], "auc_hi": dl["hi"], "advantage": float((tpr - fpr).max()),
            "tpr_at_fpr1": float(tpr[ok].max()) if ok.any() else 0.0,
            "n_members": int(len(member_score)), "n_nonmembers": int(len(nonmember_score))}


@torch.no_grad()
def node_mat(m, idx, bs=4096):
    if m.mod == "E1":
        return np.stack([node_vec(m, m.record_state(int(i))) for i in idx])
    out = []
    for s in range(0, len(idx), bs):
        Xt, M, Lb, _, e = m.batch_tensors(np.asarray(idx[s:s + bs]))
        out.append(m.nodes(Xt).reshape(len(Xt), -1).numpy())
    return np.concatenate(out)


def node_vec(m, st):
    Z = st["Z"]
    if m.mod == "E1":
        z = Z[..., 0]
        return torch.cat([z.mean(0), z.max(0).values]).numpy()
    return Z.reshape(-1).numpy()


def job_privacy(mod, seed, n_cf=200, log=say):
    t0 = time.time()
    m = load_model(mod, seed, "cmt")
    d = m.d
    S = splits(d)
    rng = np.random.default_rng(sid("privacy", mod, seed))
    fit, val, cal = S["fit"], S["validation"], S["calibration"]
    late = np.sort(time_order(d, fit)[-len(val):])                               # latest fit records
    designs = {"adjacent (latest fit vs validation)": (late, np.arange(len(val)), "val"),
               "drift reference (random fit vs calibration)":
                   (np.sort(rng.choice(len(fit), min(len(fit), len(cal)), replace=False)), np.arange(len(cal)), "cal")}
    rows = []
    for design, (mem, non, nsplit) in designs.items():
        nidx = val if nsplit == "val" else cal
        for model in DEEP:
            p = os.path.join(pdir(mod), f"{model}_s{seed}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p)
            lf = losses(z["fit"][mem], d.Y[fit[mem]], d.multilabel)
            ln = losses(z[nsplit][non], d.Y[nidx[non]], d.multilabel)
            rows.append({"modality": mod, "seed": seed, "design": design, "model": model, "attack": "loss",
                         **attack(-lf, -ln)})
        nf = m.record_nll(fit[mem])
        nn_ = m.record_nll(nidx[non])
        rows.append({"modality": mod, "seed": seed, "design": design, "model": "cmt", "attack": "mechanism likelihood",
                     **attack(-nf, -nn_)})
    pd.DataFrame(rows).to_csv(os.path.join(pv_dir(), f"mia_{mod}_s{seed}.csv"), index=False)
    # ---------------- counterfactual quality and DCR
    cfq = {}
    pr = np.load(os.path.join(pdir(mod), f"cmt_s{seed}.npz"))
    vf = os.path.join(WORK, "verify", mod, f"cmt_K10_s{seed}.csv.gz")
    if os.path.exists(vf):
        vt = pd.read_csv(vf)
        vt = vt[(vt.split == "test") & vt.s_a.notna()]
        if len(vt) > n_cf:
            vt = vt.sample(n=n_cf, random_state=int(seed % 2**31))
        donors = V.Donors(m, pr["fit"])
        fit_vec = node_mat(m, fit)
        cal_vec = node_mat(m, cal)
        mad = np.median(np.abs(fit_vec - np.median(fit_vec, 0)), 0)
        mad[mad < 1e-6] = 1.0
        nnm = NearestNeighbors(n_neighbors=6).fit(fit_vec)
        dc, _ = nnm.kneighbors(cal_vec, n_neighbors=5)
        cal_nn5 = np.sort(dc[:, 4])
        test_vecs, cf_vecs, valid, prox, spars = [], [], [], [], []
        for r in vt.itertuples():
            i = int(r.record)
            st = m.record_state(i)
            x = node_vec(m, st)
            test_vecs.append(x)
            if mod == "E1":
                vol = V.e1_volume(np.asarray(d.X[i]), d.lengths[i])
                chan = (1 - np.nan_to_num(np.asarray(d.X[i, 0, -4:]))) > 0.5
            else:
                vol = np.log1p(np.abs(np.nan_to_num(np.asarray(d.X[i], np.float64)))).sum()
                chan = None
            dI, _ = donors.nearest(int(r.a), vol, chan, 10)
            if len(dI) == 0:
                continue
            ds = donors.states(dI)
            cited = str(r.cited).split(";")
            pc, Zc = m.nec_rows(st, cited, ds)
            yes = np.asarray(m.yes(pc, int(r.a)), bool)
            valid.append(float((~yes).mean()))
            for q in range(len(Zc)):
                v = node_vec(m, {"Z": Zc[q] if mod == "E1" else Zc[q, 0]})
                cf_vecs.append(v)
                prox.append(float((np.abs(v - x) / mad).sum()))
                spars.append(int((np.abs(v - x) > 1e-6).sum()))
        cf_vecs, test_vecs = np.array(cf_vecs), np.array(test_vecs)
        dcf, _ = nnm.kneighbors(cf_vecs, n_neighbors=5)
        dte, _ = nnm.kneighbors(test_vecs, n_neighbors=5)
        plaus = (1 + len(cal_nn5) - np.searchsorted(cal_nn5, dcf[:, 4], side="left")) / (len(cal_nn5) + 1)
        sub = rng.choice(len(fit_vec), min(len(fit_vec), 2000), replace=False)
        dfit, _ = nnm.kneighbors(fit_vec[sub], n_neighbors=2)
        cfq = {"n_attributions": int(len(valid)), "n_counterfactuals": int(len(cf_vecs)),
               "validity_mean": float(np.mean(valid)), "proximity_median": float(np.median(prox)),
               "sparsity_median": float(np.median(spars)), "n_node_values": int(fit_vec.shape[1]),
               "plausibility_mean": float(np.mean(plaus)), "plausibility_share_above_0.05": float((plaus > 0.05).mean()),
               "dcr_cf_median": float(np.median(dcf[:, 0])), "dcr_test_median": float(np.median(dte[:, 0])),
               "dcr_cal_median": float(np.median(dc[:, 0])), "dcr_train_loo_median": float(np.median(dfit[:, 1])),
               "dcr_cf_share_below_train_loo_p5": float((dcf[:, 0] < np.percentile(dfit[:, 1], 5)).mean())}
        np.savez_compressed(os.path.join(pv_dir(), f"dcr_{mod}_s{seed}.npz"), dcr_cf=dcf[:, 0], dcr_test=dte[:, 0],
                            dcr_cal=dc[:, 0], dcr_train=dfit[:, 1], plaus=plaus, prox=np.array(prox),
                            spars=np.array(spars), valid=np.array(valid))
    jdump({"modality": mod, "seed": seed, **cfq, "seconds": time.time() - t0},
          os.path.join(pv_dir(), f"cfq_{mod}_s{seed}.json"))
    log(f"privacy {mod} s{seed}: " + "; ".join(f"{r['model']}/{r['attack'][:4]}/{r['design'][:4]} AUC {r['auc']:.3f}"
                                               for r in rows) +
        f"; cf validity {cfq.get('validity_mean', float('nan')):.2f}; {time.time() - t0:.0f}s")
    return {"seconds": time.time() - t0}


def jobs():
    return [{"id": f"privacy_{mod}_s{s}", "module": "causalmal_tracex.s5.privacy", "fn": "job_privacy", "args": [mod, s],
             "est": {"E1": 300, "E2": 240, "E3": 120}[mod],
             "after": [f"ver_cmt_{mod}_K10_s{s}", f"r2_{mod}_s{s}"] +
                      ([f"deep0_{mod}_s{s}"] if (mod != "E1" or s in SEEDS[:3]) else [])}      # E1 deep0: 3 seeds
            for s in SEEDS for mod in ("E2", "E3", "E1")]
