# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5 training jobs. One causal model per modality and seed is trained on the training period (fit split, epoch
chosen on the validation split, conformal calibration on the calibration split) and then evaluated on the test
periods, D3 (E1) and every intervened test set. Baselines R0 (LightGBM, XGBoost, logistic regression, MLP and the
deep head without causal terms) and R2 (V-REx MLP, NOTEARS Markov-blanket classifier) see the same splits.

Every prediction is stored in WORK/preds/<mod>/<model>_s<seed>.npz (keys: fit, val, cal, test, d3, set:<name>,
and for causal models nll:<key>). Numbers derived from them are 'measured'."""
import os
import pickle
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from causalmal_tracex.models import baselines as B
from causalmal_tracex.models import cmt as C
from causalmal_tracex.s5.common import WORK, say
from causalmal_tracex.s5.datasets import d3, intervened, load, set_names, splits, view

EPOCHS = {"E1": (30, 30), "E2": (40, 40), "E3": (100, 50)}
VARIANTS = {"cmt": {}, "cmt_noinv": {"lam_inv": 0.0}, "cmt_nocf": {"lam_cf": 0.0},
            "deep0": {"lam_inv": 0.0, "lam_cf": 0.0}}
GRAPHS = {"g_full": {"graph": "full"}, "g_empty": {"graph": "empty"}, "g_nolag": {"restrict": ("no_lag",)},
          "g_nocross_channel": {"restrict": ("no_cross_channel",)}, "g_nocross_type": {"restrict": ("no_cross_type",)},
          "g_within_plugin": {"restrict": ("within_plugin",)}}
GRAPHS_OF = {"E1": ["g_full", "g_empty", "g_nolag", "g_nocross_channel", "g_nocross_type"],
             "E2": ["g_full", "g_empty", "g_within_plugin"], "E3": ["g_full", "g_empty"]}


def pdir(mod):
    p = os.path.join(WORK, "preds", mod)
    os.makedirs(p, exist_ok=True)
    return p


def mpath(mod, name, seed):
    p = os.path.join(WORK, "models", mod)
    os.makedirs(p, exist_ok=True)
    return os.path.join(p, f"{name}_s{seed}.pt")


def save_npz(path, **arrs):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **arrs)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------- CausalMal-TraceX
def build(mod, seed, variant="cmt", graph_variant=None):
    d = load(mod)
    S = splits(d)
    kw = dict(VARIANTS.get(variant, {}))
    if graph_variant:
        kw.update(GRAPHS[graph_variant])
    tr_env = d.env[np.r_[S["fit"], S["validation"], S["calibration"]]]
    return C.CausalMalTraceX(d, seed=seed, train_envs=tr_env, **kw), d, S


def save_model(m, path, extra=None):
    st = {"head": m.head.state_dict(), "mech": m.mech.state_dict(), "enc": m.enc.state_dict() if m.enc is not None else None,
          "mu": m.mu_, "sd": m.sd_, "temp": m.temp, "tau": m.tau, "timing": m.timing,
          "history": getattr(m, "history", None), "best_epoch": getattr(m, "best_epoch", -1),
          "graph": m.graph, "restrict": m.restrict, "lam_inv": m.lam_inv, "lam_cf": m.lam_cf}
    if extra:
        st.update(extra)
    torch.save(st, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_model(mod, seed, name="cmt", calibrate=True):
    """Rebuild a stored causal model (name = variant, graph variant, or 'w<omega>': the 'cmt' mechanisms
    re-thresholded at edge threshold omega, graph-sparsity sensitivity) and calibrate it on the calibration split."""
    omega = float(name[1:]) if name.startswith("w") else None
    if omega is not None:
        m = load_model(mod, seed, "cmt", calibrate=False)
        m.mech.unfreeze()
        m.levels = m.mech.finalize(thresh=omega)
        if calibrate:
            m.calibrate(splits(m.d)["calibration"])
        return m
    gv = name if name in GRAPHS else None
    m, d, S = build(mod, seed, "cmt" if gv else name, gv)
    st = torch.load(mpath(mod, name, seed), weights_only=False)
    m.head.load_state_dict(st["head"])
    if st["enc"] is not None:
        m.enc.load_state_dict(st["enc"])
    m.mech.unfreeze()
    m.mech.load_state_dict(st["mech"])
    m.mech.freeze()
    m.levels = m.mech.topo_levels()
    m.mu_, m.sd_, m.temp, m.tau = st["mu"], st["sd"], st["temp"], st["tau"]
    m.timing, m.history, m.best_epoch = st["timing"], st["history"], st["best_epoch"]
    m.head.eval()
    if calibrate:
        m.calibrate(S["calibration"])
    return m


def predict_all(m, d, S, mod, with_nll=True, sets=True, rates=None):
    out = {}
    for k, s in (("fit", "fit"), ("val", "validation"), ("cal", "calibration"), ("test", "test")):
        out[k] = m.predict_proba(S[s]).astype(np.float32)
        if with_nll and k in ("cal", "test"):
            out["nll:" + k] = m.record_nll(S[s]).astype(np.float32)
    if mod == "E1":
        X3, L3, _, _ = d3()
        idx = np.arange(len(X3))
        out["d3"] = m.predict_proba(idx, X3, L3).astype(np.float32)
        if with_nll:
            out["nll:d3"] = m.record_nll(idx, X3, L3).astype(np.float32)
    if sets:
        for name in set_names(mod):
            if rates and float(name.split("@")[1]) not in rates:
                continue
            X, L = intervened(mod, name)
            idx = np.arange(len(X))
            out["set:" + name] = m.predict_proba(idx, X, L).astype(np.float32)
            if with_nll:
                out["nll:set:" + name] = m.record_nll(idx, X, L).astype(np.float32)
    return out


def job_cmt(mod, seed, variant="cmt", log=say):
    """Full causal model (variant 'cmt'), the lambda ablations and the deep head without causal terms ('deep0')."""
    t0 = time.time()
    m, d, S = build(mod, seed, variant)
    eh, em = EPOCHS[mod]
    reuse_mech = variant in ("cmt_noinv", "cmt_nocf") and mod in ("E1", "E2")
    parts = ("head",) if (variant == "deep0" or reuse_mech) else ("head", "mech")
    m.fit(S["fit"], S["validation"], epochs_head=eh, epochs_mech=em, log=lambda s: None, parts=parts)
    if reuse_mech:                      # E1/E2: the mechanism block shares no parameter with the head (identical)
        st = torch.load(mpath(mod, "cmt", seed), weights_only=False)
        m.mech.unfreeze()
        m.mech.load_state_dict(st["mech"])
        m.mech.freeze()
        m.levels = m.mech.topo_levels()
        m.timing["graph_fit_s"] = st["timing"].get("graph_fit_s", float("nan"))
        m.timing["mech_reused_from"] = "cmt"
    save_model(m, mpath(mod, variant, seed))
    with_nll = variant != "deep0"
    if with_nll:
        m.calibrate(S["calibration"])
    out = predict_all(m, d, S, mod, with_nll=with_nll, rates=(0.5,) if variant in ("cmt_noinv", "cmt_nocf") else None)
    out["timing"] = np.array([m.timing.get("head_fit_s", np.nan), m.timing.get("graph_fit_s", np.nan),
                              m.timing.get("fit_s", np.nan), time.time() - t0])
    out["temp"] = np.array([m.temp])
    out["tau"] = np.asarray(m.tau, np.float32)
    save_npz(os.path.join(pdir(mod), f"{variant}_s{seed}.npz"), **out)
    log(f"{mod} {variant} s{seed} best_epoch {m.best_epoch} edges {m.mech.n_edges()} fit {m.timing.get('fit_s', 0):.1f}s "
        f"total {time.time() - t0:.1f}s")
    return {"fit_s": m.timing.get("fit_s"), "head_fit_s": m.timing.get("head_fit_s"),
            "graph_fit_s": m.timing.get("graph_fit_s"), "best_epoch": int(m.best_epoch), "edges": m.mech.n_edges()}


def job_graph(mod, seed, gv, log=say):
    """Graph ablation: same head (from 'cmt'), mechanism block refitted under the alternative graph."""
    t0 = time.time()
    m, d, S = build(mod, seed, "cmt", gv)
    st = torch.load(mpath(mod, "cmt", seed), weights_only=False)
    m.head.load_state_dict(st["head"])
    if st["enc"] is not None:
        m.enc.load_state_dict(st["enc"])
    m.temp, m.tau = st["temp"], st["tau"]
    m.fit(S["fit"], S["validation"], epochs_mech=EPOCHS[mod][1], log=lambda s: None, parts=("mech",))
    m.head.eval()
    save_model(m, mpath(mod, gv, seed))
    m.calibrate(S["calibration"])
    out = {"nll:cal": m.record_nll(S["calibration"]).astype(np.float32),
           "nll:test": m.record_nll(S["test"]).astype(np.float32),
           "timing": np.array([np.nan, m.timing.get("graph_fit_s", np.nan), m.timing.get("fit_s", np.nan), time.time() - t0])}
    save_npz(os.path.join(pdir(mod), f"{gv}_s{seed}.npz"), **out)
    log(f"{mod} {gv} s{seed} edges {m.mech.n_edges()} levels {len(m.levels)} {time.time() - t0:.1f}s")
    return {"edges": m.mech.n_edges(), "levels": len(m.levels), "graph_fit_s": m.timing.get("graph_fit_s")}


# ------------------------------------------------------------------------------------------- baselines
def tab(d, idx):
    return B.with_indicators(B.tabular(d, idx))


def eval_keys(d, S, mod):
    """(key, ModalityData view, index) for every evaluation array of the baselines."""
    keys = [(k, d, S[s]) for k, s in (("fit", "fit"), ("val", "validation"), ("cal", "calibration"), ("test", "test"))]
    if mod == "E1":
        X3, L3, _, _ = d3()
        keys.append(("d3", view(d, X3, L3), np.arange(len(X3))))
    for name in set_names(mod):
        X, L = intervened(mod, name)
        keys.append(("set:" + name, view(d, X, L), np.arange(len(X))))
    return keys


def job_r0(mod, seed, only=None, log=say):
    """R0: LightGBM, XGBoost, logistic regression and MLP on the record vector with missing indicators
    (only: a subset of the four, so that the E3 models fit one per chunk)."""
    t0 = time.time()
    d = load(mod)
    S = splits(d)
    V = tab(d, S["fit"])
    models, timing = {}, {}
    for name, make in B.r0_models(seed).items():
        if only and name not in only:
            continue
        t = time.time()
        models[name] = B.OneVsRest(make).fit(V, d.Y[S["fit"]]) if d.multilabel else B._Remap(make()).fit(V, d.Y[S["fit"]])
        timing[name] = time.time() - t
    if "LightGBM" in models:
        lg = models["LightGBM"]
        with open(mpath(mod, "lgbm", seed).replace(".pt", ".pkl"), "wb") as fh:      # the fitted boosters only
            pickle.dump({"models": lg.models, "prior": lg.prior} if d.multilabel else {"model": lg.m, "present": lg.present}, fh)
    outs = {n: {} for n in models}
    for key, dv, idx in eval_keys(d, S, mod):
        Vk = tab(dv, idx)
        for n, mdl in models.items():
            P = mdl.predict_proba(Vk) if d.multilabel else mdl.predict_proba(Vk, n_classes=len(d.classes))
            outs[n][key] = P.astype(np.float32)
    for n in models:
        outs[n]["timing"] = np.array([timing[n], np.nan, timing[n], time.time() - t0])
        save_npz(os.path.join(pdir(mod), f"{n}_s{seed}.npz"), **outs[n])
    log(f"{mod} R0 s{seed} " + " ".join(f"{n} {t:.1f}s" for n, t in timing.items()) + f" total {time.time() - t0:.1f}s")
    return {"fit_s": timing}


def fit_mlp(d, S, seed, lam_vrex=0.0, epochs=None, batch=None, lr=1e-3):
    """Torch MLP on the R0 record vector (deep correlational baseline for Integrated Gradients and membership tests)
    or V-REx (lam_vrex = 1: variance of per-environment risks per mini-batch); epoch chosen on the validation score,
    ties broken by the lower validation loss (same rule as the causal head)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    epochs = epochs or {"E1": 100, "E2": 40, "E3": 100}[d.name]
    batch = batch or {"E1": 32, "E2": 256, "E3": 128}[d.name]
    Vtr = np.nan_to_num(tab(d, S["fit"]))
    sc = StandardScaler().fit(Vtr)
    net = B.TorchMLP(Vtr.shape[1], len(d.classes))
    opt = torch.optim.Adam(net.parameters(), lr)
    X = torch.as_tensor(sc.transform(Vtr), dtype=torch.float32)
    Y = torch.as_tensor(d.Y[S["fit"]])
    E = torch.as_tensor(d.env[S["fit"]])
    Xv = torch.as_tensor(sc.transform(np.nan_to_num(tab(d, S["validation"]))), dtype=torch.float32)
    Yv = torch.as_tensor(d.Y[S["validation"]])

    def lossf(lg, y):
        return F.binary_cross_entropy_with_logits(lg, y.float(), reduction="none").mean(1) if d.multilabel \
            else F.cross_entropy(lg, y, reduction="none")
    best, state = ((-np.inf, -np.inf), -1), None
    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(X))
        for s in range(0, len(perm), batch):
            b = torch.as_tensor(perm[s:s + batch])
            la = lossf(net(X[b]), Y[b])
            loss = la.mean()
            if lam_vrex > 0:
                eb = E[b]
                r = torch.stack([la[eb == e].mean() for e in torch.unique(eb)])
                if len(r) > 1:
                    loss = loss + lam_vrex * r.var(unbiased=False)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            lgv = net(Xv)
            vl = float(lossf(lgv, Yv).mean())
        vs = C.selection_score(lgv.numpy(), d.Y[S["validation"]], d.multilabel)
        if ep >= 2 and (vs, -vl) > best[0]:                                       # same rule as the causal head
            best, state = ((vs, -vl), ep), [p.detach().clone() for p in net.parameters()]
    with torch.no_grad():
        for p, v in zip(net.parameters(), state):
            p.copy_(v)
    net.eval()
    net.sc, net.best_epoch = sc, best[1]
    return net


@torch.no_grad()
def mlp_proba(net, d, Vraw):
    lg = net(torch.as_tensor(net.sc.transform(np.nan_to_num(Vraw)), dtype=torch.float32)).numpy()
    if d.multilabel:
        return 1 / (1 + np.exp(-lg))
    e = np.exp(lg - lg.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def notears_mb(d, S, seed, time_limit=240):
    """NOTEARS-style discovery over group-summary nodes and one node per class (multi-hot or one-hot), then one
    logistic model per class on the raw features of the groups in that class's Markov blanket (prior if empty);
    multi-class probabilities are normalised one-vs-rest scores."""
    fit = S["fit"]
    V = np.nan_to_num(B.tabular(d, fit))
    gc = B.group_columns_tabular(d)
    G = np.column_stack([np.abs(V[:, c]).mean(1) for c in gc.values()])
    Yoh = d.Y[fit].astype(float) if d.multilabel else np.eye(len(d.classes))[d.Y[fit]]
    present = np.flatnonzero(Yoh.sum(0) >= 2)
    Z = StandardScaler().fit_transform(np.column_stack([G, Yoh[:, present]]))
    t = time.time()
    W = B.notears_linear(Z, time_limit=time_limit)
    secs = time.time() - t
    ng = G.shape[1]
    gnames = list(gc)
    clfs, mbs = {}, {}
    for j, a in enumerate(present):
        mb = [i for i in B.markov_blanket(W, ng + j) if i < ng]
        mbs[int(a)] = [gnames[i] for i in mb]
        if not mb:
            continue
        cols = sorted(c for i in mb for c in gc[gnames[i]])
        sc = StandardScaler().fit(V[:, cols])
        y = Yoh[:, a].astype(int)
        clfs[int(a)] = (cols, sc, LogisticRegression(max_iter=500, C=1.0).fit(sc.transform(V[:, cols]), y))
    prior = Yoh.mean(0)
    return {"W": W, "mb": mbs, "clfs": clfs, "prior": prior, "seconds": secs, "present": present}


def notears_proba(nt, d, dv, idx):
    V = np.nan_to_num(B.tabular(dv, idx))
    P = np.tile(nt["prior"], (len(idx), 1))
    for a, (cols, sc, clf) in nt["clfs"].items():
        P[:, a] = clf.predict_proba(sc.transform(V[:, cols]))[:, 1]
    if not d.multilabel:
        P = P / np.clip(P.sum(1, keepdims=True), 1e-12, None)
    return P


def job_r2(mod, seed, log=say):
    """R2 baselines: V-REx MLP, the plain torch MLP (deep correlational baseline for IG) and NOTEARS-MB."""
    t0 = time.time()
    d = load(mod)
    S = splits(d)
    t = time.time()
    vrex = fit_mlp(d, S, seed, lam_vrex=1.0)
    tv = time.time() - t
    t = time.time()
    mlp = fit_mlp(d, S, seed, lam_vrex=0.0)
    tm = time.time() - t
    torch.save({"vrex": vrex, "mlp": mlp}, mpath(mod, "torch_mlps", seed))
    t = time.time()
    nt = notears_mb(d, S, seed)
    tn = time.time() - t
    with open(mpath(mod, "notears", seed).replace(".pt", ".pkl"), "wb") as fh:
        pickle.dump({"W": nt["W"], "mb": nt["mb"], "seconds": nt["seconds"]}, fh)
    outs = {"VREx": {}, "TorchMLP": {}, "NOTEARS-MB": {}}
    for key, dv, idx in eval_keys(d, S, mod):
        Vk = tab(dv, idx)
        dt = np.float32
        outs["VREx"][key] = mlp_proba(vrex, d, Vk).astype(dt)
        outs["TorchMLP"][key] = mlp_proba(mlp, d, Vk).astype(dt)
        outs["NOTEARS-MB"][key] = notears_proba(nt, d, dv, idx).astype(dt)
    for n, tt in (("VREx", tv), ("TorchMLP", tm), ("NOTEARS-MB", tn)):
        outs[n]["timing"] = np.array([tt, nt["seconds"] if n == "NOTEARS-MB" else np.nan, tt, time.time() - t0])
        save_npz(os.path.join(pdir(mod), f"{n}_s{seed}.npz"), **outs[n])
    log(f"{mod} R2 s{seed} VREx {tv:.1f}s (ep {vrex.best_epoch}) MLP {tm:.1f}s (ep {mlp.best_epoch}) "
        f"NOTEARS {tn:.1f}s total {time.time() - t0:.1f}s")
    return {"vrex_s": tv, "mlp_s": tm, "notears_s": tn, "notears_graph_s": nt["seconds"]}
