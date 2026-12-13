# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""P3: causal-attribution precision on semi-synthetic E1 incidents with known causes (S4 protocol; S4 D4: the
semi-synthetic records are used only among themselves).

Per seed: CausalMal-TraceX is trained on the semi-synthetic fit split (epoch chosen on the semi-synthetic validation
split); for every test record whose injected parent technique a is a head and whose ground truth names activity
groups, each method ranks the 12 activity groups for label a:
  * interventional attribution IE_a(g; x) (equation (10), K = 10 relative-benign semi-synthetic donors), also with the
    complete-DAG and empty-graph mechanisms (graph ablation) and as plain occlusion without the SCM;
  * Integrated Gradients on the same causal head (sum of |attribution| over the group's columns and windows);
  * TreeSHAP on LightGBM (record vector), DiCE on the R0 MLP (100 fixed records, 30-s limit per record),
    TARNet per-record group effects (one network per label and group).
hit@1 = top-ranked group is a true cause; precision@3 = |top-3 ∩ true| / 3; hit@3 = any true cause in the top 3.
Mediated injection (S5 operationalisation): the injected segment's true-cause groups span more than one
tactic-order rank (an upstream group, e.g. process execution, with activity in a downstream group); direct: one rank.
"""
import os
import time

import numpy as np
import pandas as pd
import torch

from causalmal_tracex.models import baselines as B
from causalmal_tracex.models import cmt as C
from causalmal_tracex.models.data import ModalityData
from causalmal_tracex.s5.common import DERIVED, S4RES, SEEDS, WORK, jdump, say, sid
from causalmal_tracex.s5.datasets import load
from causalmal_tracex.s5.train import EPOCHS, mpath, save_model
from causalmal_tracex.s5.verify import e1_volume

P3DIR = os.path.join(WORK, "p3")
FIT_LIMIT_S = 420          # a fit job stops (checkpoint saved) before the 540-s chunk budget; the next chunk resumes

RANK = {"process_execution": 0, "script_command": 1, "process_access_injection": 2, "module_driver_load": 2,
        "service_task": 3, "registry": 3, "file": 3, "wmi_pipes": 3, "logon_privilege": 3, "network": 4,
        "logging_sensor_control": 5, "other": 6}


def ss_data():
    e1 = load("E1")
    gt = pd.read_csv(os.path.join(S4RES, "semisyn", "semisyn_ground_truth.csv")).fillna("")
    Xs, Ls, sp = [], [], []
    for s in ("fit", "validation", "calibration", "test"):
        Xs.append(np.load(os.path.join(DERIVED, "semisyn", f"ss_{s}_X_seq.npy")))
        Ls.append(np.load(os.path.join(DERIVED, "semisyn", f"ss_{s}_lengths.npy")))
        sp += [s] * len(Ls[-1])
    X, L = np.concatenate(Xs), np.maximum(np.concatenate(Ls), 1)
    gt = pd.concat([gt[gt.split == s] for s in ("fit", "validation", "calibration", "test")], ignore_index=True)
    assert len(gt) == len(X) and (gt.split.to_numpy() == np.array(sp)).all()
    heads = e1.classes
    Y = np.array([[int(h in {t.split(".")[0] for t in lab.split(";") if t}) for h in heads] for lab in gt.labels])
    env_of = dict(zip(e1.meta.incident_id, e1.env))
    env = np.array([env_of.get(b, 0) for b in gt.background])
    d = ModalityData("E1", X, L, Y, heads, gt.split.to_numpy(), gt.background.to_numpy(), env, np.zeros(len(X)),
                     e1.node_groups, True, gt, feature_columns=e1.feature_columns)
    return d


def eligible(d):
    gt = d.meta
    te = np.flatnonzero(d.split == "test")
    ok = [i for i in te if gt.parent[i] in d.classes and gt.true_cause_groups[i]]
    return np.array(ok)


def mediated(groups):
    return len({RANK.get(g, 6) for g in groups}) > 1


def rank_metrics(rank, truth):
    t = set(truth)
    return {"hit1": float(rank[0] in t) if rank else 0.0, "prec3": len(set(rank[:3]) & t) / 3.0 if rank else 0.0,
            "hit3": float(bool(set(rank[:3]) & t)) if rank else 0.0}


def ss_donors(m, d, P_fit, fit, a, vol_x, chan_x, vol, chan, K=10):
    neg = fit[(d.Y[fit, a] == 0) & (P_fit[:, a] < m.tau[a])]
    if len(neg) < K:
        neg = fit[d.Y[fit, a] == 0]
    dist = np.abs(vol[neg] - vol_x) + 1e3 * (chan[neg] != chan_x[None, :]).any(1)
    return neg[np.argsort(dist, kind="stable")[:K]]


def ig_seq(m, i, a, steps=32):
    """Integrated Gradients on the causal head for one record (baseline: standardised zero = training mean)."""
    Xt, M, L, _, _ = m.batch_tensors(np.array([i]))
    T = int(L[0])
    x = Xt[:, :T].clone()
    alphas = torch.linspace(0, 1, steps + 1)[1:]
    xs = (alphas[:, None, None] * x).requires_grad_(True)
    lg = m.head(xs, M[:, :T].expand(steps, -1, -1), torch.full((steps,), T))[:, a]
    g = torch.autograd.grad(lg.sum(), xs)[0].mean(0)
    attr = (x[0] * g).abs().detach().numpy()                                       # [T, d]
    return {gname: float(attr[:, cols].sum()) for gname, cols in m.d.node_groups.items()}


# ------------------------------------------------------------------------------------------------------------
# S5 run in checkpointed parts (each inside one 10-min chunk): fit (causal model), var (graph-ablation mechanisms),
# ie<h> (IE, occlusion and IG on a quarter of the eligible records), shap (TreeSHAP), dice<k> (DiCE on 10 of the 100
# fixed records), tarnet<k> (TARNet on a third of the labels). Each part writes WORK/p3/p3_<part>_s<seed>.csv.gz.
N_IE, N_DICE, N_TAR = 4, 10, 3


def _splits(d):
    return (np.flatnonzero(d.split == s) for s in ("fit", "validation", "calibration"))


def _row(seed, gt, i, method, rk, truth, **extra):
    return {"seed": seed, "record": gt.record_id[i], "label": gt.parent[i], "truth": ";".join(truth),
            "mediated": mediated(truth), "n_true": len(truth), "method": method, "ranking": ";".join(rk),
            **rank_metrics(rk, truth), **extra}


def _save_part(rows, part, seed, t0, log, extra=None):
    os.makedirs(os.path.join(WORK, "p3"), exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(WORK, "p3", f"p3_{part}_s{seed}.csv.gz"), index=False)
    info = {"part": part, "seed": seed, "rows": len(rows), "seconds": time.time() - t0, **(extra or {})}
    jdump(info, os.path.join(WORK, "p3", f"p3_{part}_s{seed}.json"))
    log(f"P3 {part} s{seed}: {len(rows)} rows, {time.time() - t0:.0f}s")
    return info


def _ss_model(d, seed, name, graph=None):
    """Load a stored semi-synthetic model (learned graph, or a graph-ablation mechanism with the learned head)."""
    fit, val, cal = _splits(d)
    m = C.CausalMalTraceX(d, seed=seed, train_envs=d.env[np.r_[fit, val, cal]], **({"graph": graph} if graph else {}))
    st = torch.load(mpath("SS", name, seed), weights_only=False)
    m.head.load_state_dict(st["head"])
    if st["enc"] is not None:
        m.enc.load_state_dict(st["enc"])
    m.mech.unfreeze()
    m.mech.load_state_dict(st["mech"])
    m.mech.freeze()
    m.levels = m.mech.topo_levels()
    m.mu_, m.sd_, m.temp, m.tau = st["mu"], st["sd"], st["temp"], st["tau"]
    m.best_epoch = st.get("best_epoch", -1)
    m.head.eval()
    return m


def job_p3_fit(seed, log=say):
    """CausalMal-TraceX on the semi-synthetic fit split (epoch chosen on the semi-synthetic validation split)."""
    t0 = time.time()
    torch.manual_seed(seed)
    d = ss_data()
    fit, val, cal = _splits(d)
    m = C.CausalMalTraceX(d, seed=seed, train_envs=d.env[np.r_[fit, val, cal]])
    os.makedirs(P3DIR, exist_ok=True)
    ck = os.path.join(P3DIR, f"fit_ckpt_s{seed}.pt")                          # resumable across chunks
    m.fit(fit, val, epochs_head=20, epochs_mech=EPOCHS["E1"][1], log=log, ckpt=ck, stop_at=t0 + FIT_LIMIT_S)
    save_model(m, mpath("SS", "cmt", seed))
    log(f"P3 fit s{seed}: best epoch {m.best_epoch}, edges {m.mech.n_edges()}, head {m.timing['head_fit_s']:.0f}s "
        f"(all chunks), this chunk {time.time() - t0:.0f}s")
    return {"seconds": time.time() - t0, "head_fit_s_all_chunks": float(m.timing["head_fit_s"]),
            "best_epoch": int(m.best_epoch), "edges": [int(e) for e in m.mech.n_edges()]}


def job_p3_var(seed, log=say):
    """Graph ablations of the mechanism block (complete DAG, empty graph) with the learned head."""
    t0 = time.time()
    torch.manual_seed(seed)
    d = ss_data()
    fit, val, cal = _splits(d)
    m = _ss_model(d, seed, "cmt")
    for gv in ("full", "empty"):
        mv = C.CausalMalTraceX(d, seed=seed, train_envs=d.env[np.r_[fit, val, cal]], graph=gv)
        mv.head.load_state_dict(m.head.state_dict())
        mv.temp, mv.tau = m.temp, m.tau
        mv.fit(fit, val, epochs_mech=EPOCHS["E1"][1], log=lambda s: None, parts=("mech",))
        mv.head.eval()
        save_model(mv, mpath("SS", f"g_{gv}", seed))
    log(f"P3 var s{seed}: {time.time() - t0:.0f}s")
    return {"seconds": time.time() - t0}


def job_p3_ie(seed, h, log=say):
    """IE (learned, complete and empty graph), occlusion without the SCM and IG for part h of the eligible records."""
    t0 = time.time()
    torch.manual_seed(seed)
    d = ss_data()
    fit, _, _ = _splits(d)
    gt = d.meta
    elig = np.array_split(eligible(d), N_IE)[h]
    m = _ss_model(d, seed, "cmt")
    variants = {"learned": m, "full": _ss_model(d, seed, "g_full", "full"), "empty": _ss_model(d, seed, "g_empty", "empty")}
    P_fit = m.predict_proba(fit)
    vol = np.array([e1_volume(d.X[i], d.lengths[i]) for i in range(len(d.X))])
    chan = np.array([(1 - np.nan_to_num(d.X[i, 0, -4:])) > 0.5 for i in range(len(d.X))])
    G = m.group_names
    rows, st_cache = [], {}
    for i in elig:
        a = d.classes.index(gt.parent[i])
        truth = gt.true_cause_groups[i].split(";")
        dn = ss_donors(m, d, P_fit, fit, a, vol[i], chan[i], vol, chan)
        for vn, mv in variants.items():
            st = mv.record_state(int(i))
            dst = [st_cache.setdefault((vn, int(j)), mv.record_state(int(j))) for j in dn]
            p = mv.predict_proba(np.array([i]))[0]
            pie, _ = mv.nec_rows(st, G, dst)
            ie = p[a] - pie[:, a].reshape(len(G), -1).mean(1)
            rk = [G[q] for q in np.argsort(-ie, kind="stable")]
            rows.append(_row(seed, gt, i, f"IE ({vn} graph)" if vn != "learned" else "IE (CausalMal-TraceX)", rk, truth,
                             p_a=float(p[a])))
            if vn == "learned":
                poc, _ = mv.nec_rows(st, G, dst, prop=False)
                oc = p[a] - poc[:, a].reshape(len(G), -1).mean(1)
                rows.append(_row(seed, gt, i, "Occlusion (no SCM)", [G[q] for q in np.argsort(-oc, kind="stable")], truth))
                ig = ig_seq(mv, i, a)
                rows.append(_row(seed, gt, i, "Integrated Gradients", sorted(ig, key=lambda g: -ig[g]), truth))
    return _save_part(rows, f"ie{h}", seed, t0, log, {"records": int(len(elig))})


def job_p3_shap(seed, log=say):
    t0 = time.time()
    d = ss_data()
    fit, _, _ = _splits(d)
    gt = d.meta
    elig = eligible(d)
    V = B.with_indicators(B.tabular(d, fit))
    import lightgbm as lgb
    import shap
    rows = []
    gc = B.group_columns_tabular(d)
    nfeat = V.shape[1] // 2
    for a in sorted(set(d.classes.index(gt.parent[i]) for i in elig)):
        y = d.Y[fit, a]
        if y.sum() < 2:
            continue
        mdl = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, random_state=seed, verbose=-1,
                                 n_jobs=int(os.environ.get("CMT_NJOBS", "2"))).fit(V, y)
        ia = np.array([i for i in elig if d.classes.index(gt.parent[i]) == a])
        sv = shap.TreeExplainer(mdl).shap_values(B.with_indicators(B.tabular(d, ia)))
        sv = sv[1] if isinstance(sv, list) else sv
        if sv.ndim == 3:
            sv = sv[..., 1]
        for r, i in enumerate(ia):
            imp = {g: np.abs(sv[r, [c for c in cols if c < nfeat]]).sum() for g, cols in gc.items()}
            rows.append(_row(seed, gt, i, "TreeSHAP", sorted(imp, key=lambda g: -imp[g]), gt.true_cause_groups[i].split(";")))
    return _save_part(rows, "shap", seed, t0, log)


def _mlp(d, fit, seed):
    """R0 MLP (one against the rest) on the semi-synthetic fit split, cached per seed (own model, not data)."""
    import pickle
    f = os.path.join(WORK, "p3", f"mlp_s{seed}.pkl")
    if os.path.exists(f):
        return pickle.load(open(f, "rb"))
    V = B.with_indicators(B.tabular(d, fit))
    mlp = B.OneVsRest(B.r0_models(seed)["MLP"]).fit(V, d.Y[fit])
    os.makedirs(os.path.dirname(f), exist_ok=True)
    mlp.make = None                                                   # factory (a lambda) is not needed after fitting
    pickle.dump(mlp, open(f + ".tmp", "wb"))
    os.replace(f + ".tmp", f)
    return mlp


def job_p3_dice(seed, k, log=say):
    """DiCE on the R0 MLP for chunk k of the 100 fixed eligible records (identical across seeds; 30-s limit each)."""
    t0 = time.time()
    d = ss_data()
    fit, _, _ = _splits(d)
    gt = d.meta
    elig = eligible(d)
    sub = np.sort(np.random.default_rng(20261208).choice(elig, size=min(100, len(elig)), replace=False))
    part = np.array_split(sub, N_DICE)[k]
    mlp = _mlp(d, fit, seed)
    rows = []
    for a in sorted(set(d.classes.index(gt.parent[i]) for i in part)):
        ia = np.array([i for i in part if d.classes.index(gt.parent[i]) == a])
        cg = B.dice_groups(d, mlp, fit, ia, a, k=12, seed=seed, time_limit=30)
        for i, rk in zip(ia, cg):
            rk = [g for g in rk if not g.startswith("none")]
            rows.append(_row(seed, gt, i, "DiCE", rk, gt.true_cause_groups[i].split(";"), dice_found=bool(rk)))
    return _save_part(rows, f"dice{k}", seed, t0, log, {"records": int(len(part))})


def job_p3_tarnet(seed, k, log=say):
    """TARNet per-record effect of each group (treatment: group activity above its median) for part k of the labels."""
    t0 = time.time()
    d = ss_data()
    fit, _, _ = _splits(d)
    gt = d.meta
    elig = eligible(d)
    G = list(d.node_groups.keys())
    labels = sorted(set(d.classes.index(gt.parent[i]) for i in elig))
    labels = list(np.array_split(np.array(labels), N_TAR)[k])
    Vall_fit = np.nan_to_num(B.tabular(d, fit))
    gc = B.group_columns_tabular(d)
    rows = []
    for a in labels:
        ia = np.array([i for i in elig if d.classes.index(gt.parent[i]) == a])
        if d.Y[fit, a].sum() < 2:
            continue
        eff = {g: tarnet_ite(d, fit, ia, g, a, gc, Vall_fit, seed) for g in G}
        for r, i in enumerate(ia):
            rows.append(_row(seed, gt, i, "TARNet", sorted(G, key=lambda g: -eff[g][r]), gt.true_cause_groups[i].split(";")))
    return _save_part(rows, f"tarnet{k}", seed, t0, log, {"labels": [int(x) for x in labels]})


def tarnet_ite(d, fit, ia, g, a, gc, Vfit, seed, epochs=60):
    import torch.nn.functional as F
    from sklearn.preprocessing import StandardScaler
    torch.manual_seed(seed)
    cols = gc[g]
    act = np.abs(Vfit[:, cols]).mean(1)
    med = np.median(act)
    T = (act > med).astype(np.float32)
    sc = StandardScaler().fit(np.delete(Vfit, cols, axis=1))
    X = torch.as_tensor(sc.transform(np.delete(Vfit, cols, axis=1)), dtype=torch.float32)
    y = torch.as_tensor(d.Y[fit, a].astype(np.float32))
    Tt = torch.as_tensor(T)
    net = B.TARNet(X.shape[1])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    for _ in range(epochs):
        y0, y1 = net(X)
        loss = F.binary_cross_entropy_with_logits(torch.where(Tt > 0, y1, y0), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    Vq = np.nan_to_num(B.tabular(d, ia))
    with torch.no_grad():
        y0, y1 = net(torch.as_tensor(sc.transform(np.delete(Vq, cols, axis=1)), dtype=torch.float32))
        ite = (torch.sigmoid(y1) - torch.sigmoid(y0)).numpy()
    return ite


def jobs():
    M = "causalmal_tracex.s5.p3"
    J = []
    for s in SEEDS:
        J.append({"id": f"p3_fit_s{s}", "module": M, "fn": "job_p3_fit", "args": [s], "est": 470})
        J.append({"id": f"p3_var_s{s}", "module": M, "fn": "job_p3_var", "args": [s], "est": 240, "after": [f"p3_fit_s{s}"]})
        for h in range(N_IE):
            J.append({"id": f"p3_ie{h}_s{s}", "module": M, "fn": "job_p3_ie", "args": [s, h], "est": 300,
                      "after": [f"p3_fit_s{s}", f"p3_var_s{s}"]})
        J.append({"id": f"p3_shap_s{s}", "module": M, "fn": "job_p3_shap", "args": [s], "est": 200})
        if s in SEEDS[:2]:                    # DiCE: 2 seeds (CPU budget; most records use the full 30-s limit)
            for k in range(N_DICE):
                J.append({"id": f"p3_dice{k}_s{s}", "module": M, "fn": "job_p3_dice", "args": [s, k], "est": 360})
        for k in range(N_TAR):
            J.append({"id": f"p3_tarnet{k}_s{s}", "module": M, "fn": "job_p3_tarnet", "args": [s, k], "est": 300})
    return J
