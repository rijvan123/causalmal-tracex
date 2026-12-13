# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Baselines (S1 decision D4).
R0 correlational: LightGBM and XGBoost (native missing values + missing indicators), logistic regression, MLP,
   small Transformer over E1 windows.
R1 post-hoc and counterfactual explanations of R0 models: TreeSHAP, Integrated Gradients, DiCE; each returns the
   evidence groups it cites (top 3 by summed absolute attribution, or changed groups for DiCE).
R2 causal and invariant: V-REx, NOTEARS-style discovery with a classifier on the label's Markov blanket, TARNet for
   activity-group effects; the deep SCM without the verification gate is CausalMal-TraceX with the gate off.
Tabular E1 models use the incident vector (mean, max and sum of the window features)."""
import time

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from causalmal_tracex.models.cmt import SeqHead, signed_log


def tabular(d, idx):
    """Incident vector for tabular models + missing indicators (columns with any NaN in the data)."""
    if d.name == "E1":
        X = np.asarray(d.X[idx])
        L = d.lengths[idx]
        V = np.zeros((len(idx), 3 * X.shape[2]), np.float32)
        for r, l_ in enumerate(L):
            w = np.nan_to_num(X[r, :max(l_, 1)])
            V[r] = np.concatenate([w.mean(0), w.max(0), w.sum(0)])
        return V
    return signed_log(np.asarray(d.X[idx], np.float64)).astype(np.float32)


def with_indicators(V):
    return np.hstack([V, np.isnan(V).astype(np.float32)])


class OneVsRest:
    """Multi-label wrapper: one binary model per label with at least 2 positives (constant prior otherwise)."""

    def __init__(self, make):
        self.make, self.models = make, []

    def fit(self, X, Y):
        self.prior = Y.mean(0)
        self.models = [self.make().fit(X, Y[:, a]) if 2 <= Y[:, a].sum() < len(Y) - 1 else None for a in range(Y.shape[1])]
        return self

    def predict_proba(self, X):
        return np.column_stack([m.predict_proba(X)[:, 1] if m is not None else np.full(len(X), self.prior[a])
                                for a, m in enumerate(self.models)])


def r0_models(seed=0, n_jobs=None):
    import os
    n_jobs = n_jobs or int(os.environ.get("CMT_NJOBS", "4"))
    return {
        "LightGBM": lambda: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                               subsample_freq=1, colsample_bytree=0.8, random_state=seed, verbose=-1, n_jobs=n_jobs),
        "XGBoost": lambda: xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8,
                                             colsample_bytree=0.8, random_state=seed, n_jobs=n_jobs, tree_method="hist"),
        "LogReg": lambda: _Pipe(LogisticRegression(max_iter=2000, C=1.0)),
        "MLP": lambda: _Pipe(MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200, early_stopping=True, random_state=seed)),
    }


class _Pipe:
    """Imputation (0 + indicators) and scaling for models without native missing-value handling."""

    def __init__(self, m):
        self.m, self.s = m, StandardScaler()

    def fit(self, X, y):
        self.m.fit(self.s.fit_transform(np.nan_to_num(X)), y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self.s.transform(np.nan_to_num(X)))


def fit_r0(d, idx_tr, seed=0):
    """All R0 tabular models (+ the Transformer for E1); returns {name: (model, seconds)}."""
    V = with_indicators(tabular(d, idx_tr))
    out = {}
    for name, make in r0_models(seed).items():
        t = time.time()
        if d.multilabel:
            m = OneVsRest(make).fit(V, d.Y[idx_tr])
        else:
            y = d.Y[idx_tr]
            m = _Remap(make()).fit(V, y)
        out[name] = (m, time.time() - t)
    if d.name == "E1":
        t = time.time()
        out["Transformer"] = (fit_seq_transformer(d, idx_tr, seed), time.time() - t)
    return out


class _Remap:
    """Classes absent from a small training subset: train on present classes, return full-width probabilities."""

    def __init__(self, m):
        self.m = m

    def fit(self, X, y):
        self.present = np.unique(y)
        self.m.fit(X, np.searchsorted(self.present, y))
        return self

    def predict_proba(self, X, n_classes=None):
        p = self.m.predict_proba(X)
        n = n_classes or int(self.present.max()) + 1
        out = np.zeros((len(X), max(n, int(self.present.max()) + 1)))
        out[:, self.present] = p
        return out


def predict_r0(d, models, idx):
    V = with_indicators(tabular(d, idx))
    res = {}
    for name, (m, _) in models.items():
        if name == "Transformer":
            res[name] = predict_seq_transformer(d, m, idx)
        elif d.multilabel:
            res[name] = m.predict_proba(V)
        else:
            res[name] = m.predict_proba(V, n_classes=len(d.classes))
    return res


# ------------------------------------------------------------------------------------------- Transformer (R0, E1)
def _seq_batch(d, idx, mu, sd):
    X = (np.asarray(d.X[idx], np.float64) - mu) / sd
    M = np.isnan(X)
    return torch.as_tensor(np.nan_to_num(X), dtype=torch.float32), torch.as_tensor(M, dtype=torch.float32), \
        torch.as_tensor(d.lengths[idx])


def fit_seq_transformer(d, idx, seed=0, epochs=5):
    torch.manual_seed(seed)
    rows = np.concatenate([np.asarray(d.X[i, :max(l_, 1)]) for i, l_ in zip(idx, d.lengths[idx])])
    mu, sd = np.nanmean(rows, 0), np.nanstd(rows, 0) + 1e-3
    net = SeqHead(d.X.shape[2], len(d.classes), T=d.X.shape[1])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for s in range(0, len(idx), 16):
            b = rng.permutation(idx)[s:s + 16]
            X, M, L = _seq_batch(d, b, mu, sd)
            loss = F.binary_cross_entropy_with_logits(net(X, M, L), torch.as_tensor(d.Y[b], dtype=torch.float32))
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.mu, net.sd = mu, sd
    return net


@torch.no_grad()
def predict_seq_transformer(d, net, idx):
    net.eval()
    out = []
    for s in range(0, len(idx), 32):
        X, M, L = _seq_batch(d, idx[s:s + 32], net.mu, net.sd)
        out.append(torch.sigmoid(net(X, M, L)).numpy())
    return np.concatenate(out)


# ------------------------------------------------------------------------------------------- R1 explanations
def group_columns_tabular(d):
    """Column indices of each group in the tabular view (E1: mean, max and sum blocks of the group's columns)."""
    if d.name == "E1":
        n = d.X.shape[2]
        return {g: [c + k * n for k in range(3) for c in cols] for g, cols in d.node_groups.items()}
    return d.node_groups


def treeshap_groups(d, lgbm_model, idx, a, k=3):
    import shap
    V = with_indicators(tabular(d, idx))
    m = lgbm_model.models[a] if d.multilabel else lgbm_model.m
    if m is None:
        return [[] for _ in idx]
    sv = shap.TreeExplainer(m).shap_values(V)
    if isinstance(sv, list):
        sv = sv[min(a, len(sv) - 1)] if not d.multilabel else sv[1]
    if sv.ndim == 3:
        sv = sv[..., min(a, sv.shape[2] - 1)]
    gc = group_columns_tabular(d)
    nfeat = V.shape[1] // 2
    out = []
    for r in range(len(idx)):
        imp = {g: np.abs(sv[r, [c for c in cols if c < nfeat]]).sum() for g, cols in gc.items()}
        out.append(sorted(imp, key=lambda g: -imp[g])[:k])
    return out


class TorchMLP(nn.Module):
    def __init__(self, d_in, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_out))

    def forward(self, x):
        return self.net(x)


def fit_torch_mlp(d, idx, seed=0, epochs=20):
    """Differentiable R0 MLP used for Integrated Gradients (same inputs as the sklearn MLP)."""
    torch.manual_seed(seed)
    V = np.nan_to_num(with_indicators(tabular(d, idx)))
    sc = StandardScaler().fit(V)
    net = TorchMLP(V.shape[1], len(d.classes))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    Xt = torch.as_tensor(sc.transform(V), dtype=torch.float32)
    Y = torch.as_tensor(d.Y[idx])
    for _ in range(epochs):
        for s in range(0, len(idx), 256):
            lg = net(Xt[s:s + 256])
            loss = F.binary_cross_entropy_with_logits(lg, Y[s:s + 256].float()) if d.multilabel else F.cross_entropy(lg, Y[s:s + 256])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.sc = sc
    return net


def ig_groups(d, net, idx, a, k=3, steps=32):
    from captum.attr import IntegratedGradients
    V = np.nan_to_num(with_indicators(tabular(d, idx)))
    X = torch.as_tensor(net.sc.transform(V), dtype=torch.float32)
    attr = IntegratedGradients(net).attribute(X, baselines=torch.zeros_like(X), target=int(a), n_steps=steps).detach().numpy()
    gc = group_columns_tabular(d)
    return [sorted(gc, key=lambda g: -np.abs(attr[r, gc[g]]).sum())[:k] for r in range(len(idx))]


class _DiceAdapter:
    """One-against-the-rest view of an R0 model for DiCE: P(not a), P(a) from the model's full-width probabilities."""

    def __init__(self, m, a, n_classes, multilabel):
        self.m, self.a, self.n, self.ml = m, a, n_classes, multilabel

    def predict_proba(self, X):
        V = np.asarray(X, np.float64)
        p = self.m.predict_proba(V) if self.ml else self.m.predict_proba(V, n_classes=self.n)
        pa = np.clip(p[:, self.a], 0.0, 1.0)
        return np.column_stack([1.0 - pa, pa])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def dice_groups(d, model, idx_tr, idx, a, k=3, n_cf=4, seed=0, time_limit=60):
    """DiCE (random method) on the R0 MLP, one label against the rest; cited groups = the k evidence groups whose
    features the counterfactuals change most often. Only original features vary, never the missing indicators.
    Inputs are float64: pandas 3 refuses DiCE's float64 writes into float32 columns. model=None: logistic regression."""
    import signal

    import dice_ml
    import pandas as pd
    Vtr = np.nan_to_num(with_indicators(tabular(d, idx_tr))).astype(np.float64)
    cols = [f"f{j}" for j in range(Vtr.shape[1])]
    ytr = (d.Y[idx_tr][:, a] if d.multilabel else (d.Y[idx_tr] == a)).astype(int)
    if ytr.min() == ytr.max():
        return [[] for _ in idx]
    df = pd.DataFrame(Vtr, columns=cols).assign(y=ytr)
    if model is None:
        from sklearn.pipeline import make_pipeline
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(Vtr, ytr)
    else:
        clf = _DiceAdapter(model, a, len(d.classes), d.multilabel)
    exp = dice_ml.Dice(dice_ml.Data(dataframe=df, continuous_features=cols, outcome_name="y"),
                       dice_ml.Model(model=clf, backend="sklearn"), method="random")
    gc = group_columns_tabular(d)
    out = []
    Vq = np.nan_to_num(with_indicators(tabular(d, idx))).astype(np.float64)

    def _timeout(signum, frame):
        raise TimeoutError("DiCE time limit")
    n_orig = Vtr.shape[1] // 2                                                   # vary features, not indicators
    for r in range(len(idx)):
        try:
            signal.signal(signal.SIGALRM, _timeout)
            signal.alarm(time_limit)
            cf = exp.generate_counterfactuals(pd.DataFrame(Vq[r:r + 1], columns=cols), total_CFs=n_cf,
                                              desired_class="opposite", random_seed=seed, verbose=False,
                                              features_to_vary=cols[:n_orig], sample_size=300)
            signal.alarm(0)
            C = cf.cf_examples_list[0].final_cfs_df[cols].to_numpy(np.float64)
            changed = np.abs(C - Vq[r:r + 1]) > 1e-9
            score = {g: changed[:, cc].sum() for g, cc in gc.items()}
            out.append([g for g in sorted(score, key=lambda g: -score[g])[:k] if score[g] > 0])
        except Exception as exc:                                                 # noqa: BLE001 - none found in time
            signal.alarm(0)
            out.append([f"none ({type(exc).__name__})"])
    return out


# ------------------------------------------------------------------------------------------- R2 causal baselines
def fit_vrex(d, idx, seed=0, lam=1.0, epochs=20):
    """V-REx (Krueger et al.): MLP with the variance of per-environment risks as a penalty."""
    torch.manual_seed(seed)
    V = np.nan_to_num(with_indicators(tabular(d, idx)))
    sc = StandardScaler().fit(V)
    net = TorchMLP(V.shape[1], len(d.classes))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X = torch.as_tensor(sc.transform(V), dtype=torch.float32)
    Y = torch.as_tensor(d.Y[idx])
    E = torch.as_tensor(d.env[idx])
    for _ in range(epochs):
        lg = net(X)
        la = F.binary_cross_entropy_with_logits(lg, Y.float(), reduction="none").mean(1) if d.multilabel \
            else F.cross_entropy(lg, Y, reduction="none")
        r = torch.stack([la[E == e].mean() for e in torch.unique(E)])
        loss = la.mean() + lam * (r.var(unbiased=False) if len(r) > 1 else 0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    net.sc = sc
    return net


def notears_linear(X, lam=0.05, max_iter=10, h_tol=1e-6, w_thresh=0.3, rho_max=1e12, lbfgs_iter=300, time_limit=240):
    """Linear NOTEARS (Zheng et al. 2018) with an augmented Lagrangian, L-BFGS-B, on standardised data. Budgeted:
    at most max_iter dual steps, rho <= rho_max, lbfgs_iter inner iterations and time_limit seconds (stated in the
    record; the unbudgeted run did not finish in 7 minutes on 56 nodes)."""
    t_start = time.time()
    import scipy.linalg as sla
    import scipy.optimize as sopt
    n, d = X.shape

    def _adj(w):
        return (w[:d * d] - w[d * d:]).reshape(d, d)

    def _f(w, rho, alpha):
        W = _adj(w)
        R = X - X @ W
        loss = 0.5 / n * (R ** 2).sum()
        G_loss = -1.0 / n * X.T @ R
        E = sla.expm(W * W)
        h = np.trace(E) - d
        G_h = E.T * W * 2
        obj = loss + 0.5 * rho * h * h + alpha * h + lam * w.sum()
        g = G_loss + (rho * h + alpha) * G_h
        return obj, np.concatenate([g + lam, -g + lam], axis=None)
    w = np.zeros(2 * d * d)
    rho, alpha, h = 1.0, 0.0, np.inf
    bnds = [(0, 0) if i == j else (0, None) for _ in range(2) for i in range(d) for j in range(d)]
    for _ in range(max_iter):
        while rho < rho_max:
            sol = sopt.minimize(_f, w, args=(rho, alpha), method="L-BFGS-B", jac=True, bounds=bnds,
                                options={"maxiter": lbfgs_iter})
            w_new = sol.x
            h_new = np.trace(sla.expm(_adj(w_new) ** 2)) - d
            if h_new > 0.25 * h:
                rho *= 10
            else:
                break
        w, h = w_new, h_new
        alpha += rho * h
        if h <= h_tol or rho >= rho_max or time.time() - t_start > time_limit:
            break
    W = _adj(w)
    W[np.abs(W) < w_thresh] = 0
    return W


def markov_blanket(W, target):
    pa = set(np.flatnonzero(W[:, target]))
    ch = set(np.flatnonzero(W[target, :]))
    sp = {p for c in ch for p in np.flatnonzero(W[:, c])} - {target}
    return sorted(pa | ch | sp)


def fit_notears_mb(d, idx, a=0, max_nodes=60, seed=0):
    """Causal discovery + classifier on the label's Markov blanket (binary target a)."""
    V = np.nan_to_num(tabular(d, idx))
    if V.shape[1] > max_nodes:                                                   # E1/E3: group summary nodes
        gc = group_columns_tabular(d)
        V = np.column_stack([np.abs(V[:, c]).mean(1) for c in gc.values()])
    y = (d.Y[idx][:, a] if d.multilabel else (d.Y[idx] == a)).astype(float)
    Z = StandardScaler().fit_transform(np.column_stack([V, y]))
    t = time.time()
    W = notears_linear(Z)
    mb = markov_blanket(W, Z.shape[1] - 1)
    return {"W": W, "mb": mb, "seconds": time.time() - t, "n_nodes": Z.shape[1]}


class TARNet(nn.Module):
    """TARNet (Shalit et al. 2017): shared representation, one outcome head per treatment arm."""

    def __init__(self, d_in, h=64):
        super().__init__()
        self.rep = nn.Sequential(nn.Linear(d_in, h), nn.ELU(), nn.Linear(h, h), nn.ELU())
        self.h0, self.h1 = nn.Linear(h, 1), nn.Linear(h, 1)

    def forward(self, x):
        r = self.rep(x)
        return self.h0(r).squeeze(-1), self.h1(r).squeeze(-1)


def tarnet_group_effect(d, idx, g, a=0, epochs=30, seed=0):
    """Effect of activity group g (treatment: group active above its median) on attribution a; covariates are the
    other groups' features. Returns the average and per-record effects."""
    torch.manual_seed(seed)
    V = np.nan_to_num(tabular(d, idx))
    gc = group_columns_tabular(d)
    cols = gc[g]
    act = np.abs(V[:, cols]).mean(1)
    T = (act > np.median(act)).astype(np.float32)
    Xc = StandardScaler().fit_transform(np.delete(V, cols, axis=1))
    y = (d.Y[idx][:, a] if d.multilabel else (d.Y[idx] == a)).astype(np.float32)
    net = TARNet(Xc.shape[1])
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    X, Tt, Y = (torch.as_tensor(v, dtype=torch.float32) for v in (Xc, T, y))
    for _ in range(epochs):
        y0, y1 = net(X)
        lg = torch.where(Tt > 0, y1, y0)
        loss = F.binary_cross_entropy_with_logits(lg, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        y0, y1 = net(X)
        ite = (torch.sigmoid(y1) - torch.sigmoid(y0)).numpy()
    return float(ite.mean()), ite
