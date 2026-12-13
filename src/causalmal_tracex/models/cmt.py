# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""CausalMal-TraceX (S3 model, Algorithm 2) for one modality — S5 version.

Nodes: E1 window features (72, with lag-one parents from the previous window), E2 the 55 memory features, E3 nine
EMBER feature-group embeddings (16-d each, block nodes). Mechanisms are location-scale MLPs
x_j = mu_j(pa_j, e) + sigma_j(pa_j, e) u_j (equation (5)) whose first-layer weight norms form the adjacency W; the
graph is learned NOTEARS-style (h(W) = tr(exp(W o W)) - d, augmented Lagrangian) under priors GP1-GP5 (forbidden
edges, soft penalty weights) and thresholded at 0.3 of the largest weight (S2). Heads: E1 two-layer Transformer
(multi-label techniques), E2/E3 MLP (family). Loss (14) = mechanism NLL + attribution loss + lambda_inv V-REx
variance across environments + lambda_cf Bernoulli/categorical KL to nuisance counterfactuals (no gradient into the
mechanisms). Verification: IE (10), K counterfactuals by abduction-action-prediction, PN, PS, Inv (12),
Tian-Pearl bounds (13), score s_a = max_g min(PN, PS, Inv) (18), conformal p-values (16), gate (19), ledger writes.

Changes from the S4 harness (same mathematics; listed in the S5 record):
  * mechanism forward pass as one matrix product (the S4 three-operand einsum was ~200x slower on CPU) and,
    during counterfactual prediction, only the nodes of the current topological level are evaluated;
  * E1 mechanism likelihood evaluated on valid (non-padding) windows only (identical value);
  * loss (14) minimised in two blocks: attribution block (heads, E3 block encoders) and mechanism block. For E1
    and E2 the blocks share no parameters, so this equals joint minimisation; for E3 the encoders are trained with
    the head and frozen before the mechanisms are fitted (avoids the degenerate solution in which the likelihood
    term shrinks the embeddings). Epoch of the attribution block chosen on validation loss;
  * K necessity, sufficiency and invariance counterfactuals and the IE of every group are computed in batches
    (one propagation per kind instead of K);
  * E1 invariance counterfactuals regenerate the non-cited activity nodes level by level (equation (9)); S4 used
    one pass per window. Recording nodes (flags, absence) are never regenerated (GP4). E2/E3 invariance
    counterfactuals now include the 10% nuisance loss of equation (12) as E1 already did;
  * conformal class sets pool families with fewer than 9 calibration records (decision D4) — S4 kept them
    separate, which made every set contain them;
  * graph modes for the ablations: learned (default), full (complete DAG in prior order), empty (no edges),
    and edge restrictions (no lag, no cross-channel, no cross-event-type for E1; within-plugin for E2).
"""
import hashlib
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ALPHA, ALPHA_V, ALPHA_OOD, K_CF, TOP_G = 0.10, 0.05, 0.01, 10, 3
MIN_CLASS, MIN_WRONG, MIN_OOD = 9, 19, 99                       # S3 D4 minimum calibration sizes
THRESH = 0.3                                                    # S2 edge threshold (relative)
TP_MAX_VIOL = 0.02                                              # monotonicity tolerance (S4)
POOL = -1                                                       # pooled pseudo-class for small families (D4)


class Partial(Exception):
    """A resumable fit stopped at its time limit after saving a checkpoint; the next chunk resumes from it."""


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


# ------------------------------------------------------------------------------------------------ mechanisms
class Mechanisms(nn.Module):
    """Location-scale MLP mechanisms for n nodes of width k with optional lag-one parents and environment input."""

    def __init__(self, n, k=1, lag=False, n_env=1, hidden=16, allowed=None, penalty=None):
        super().__init__()
        self.n, self.k, self.lag, self.hidden = n, k, lag, hidden
        n_in = 2 * n if lag else n
        self.n_in = n_in
        self.W1 = nn.Parameter(torch.randn(n, n_in, k, hidden) * 0.05)
        self.b1 = nn.Parameter(torch.zeros(n, hidden))
        self.env = nn.Parameter(torch.zeros(n_env, n, hidden))                     # GP5: e -> evidence only
        self.W2 = nn.Parameter(torch.randn(n, hidden, 2 * k) * 0.05)
        self.b2 = nn.Parameter(torch.zeros(n, 2 * k))
        a = torch.ones(n, n_in) if allowed is None else torch.as_tensor(allowed, dtype=torch.float32).clone()
        a[:, :n] = a[:, :n] * (1 - torch.eye(n))                                    # no self-loops in a slice
        self.register_buffer("allowed", a)
        self.register_buffer("penalty", torch.ones(n, n_in) if penalty is None else torch.as_tensor(penalty, dtype=torch.float32))
        self.register_buffer("edge_mask", torch.ones(n, n_in))
        self._frozen, self._cache = False, {}
        self.levels = [np.arange(n)]

    def freeze(self):
        """Inference mode: cache masked, re-laid-out weights per node subset (cleared on every call)."""
        self._frozen, self._cache = True, {}

    def unfreeze(self):
        self._frozen, self._cache = False, {}

    def adjacency(self):
        """A[j, i] = ||W1[j, i]|| for allowed edges: edge i -> j."""
        return torch.sqrt((self.W1 ** 2).sum((2, 3)) + 1e-12) * self.allowed * self.edge_mask

    def acyclicity(self):
        A = self.adjacency()[:, :self.n]
        return torch.trace(torch.matrix_exp(A * A)) - self.n

    def _weights(self, nodes):
        key = None if nodes is None else nodes.tobytes()
        if self._frozen and key in self._cache:
            return self._cache[key]
        Wm = self.W1 * (self.allowed * self.edge_mask)[:, :, None, None]           # [n, n_in, k, h]
        sl = slice(None) if nodes is None else torch.as_tensor(nodes, dtype=torch.long)
        Wm = Wm[sl]
        nn_ = Wm.shape[0]
        Wf = Wm.permute(1, 2, 0, 3).reshape(self.n_in * self.k, nn_ * self.hidden)
        out = (Wf, self.b1[sl], self.env[:, sl], self.W2[sl], self.b2[sl], nn_)
        if self._frozen:
            out = tuple(o.detach() if torch.is_tensor(o) else o for o in out)
            self._cache[key] = out
        return out

    def forward(self, Z, Zlag=None, e=None, nodes=None):
        """Z [B, n, k] (Zlag same shape) -> mu, log_sigma [B, n', k] for all nodes or the given node subset."""
        inp = torch.cat([Z, Zlag], 1) if self.lag else Z
        B = inp.shape[0]
        Wf, b1, env, W2, b2, nn_ = self._weights(nodes)
        h = (inp.reshape(B, -1) @ Wf).reshape(B, nn_, self.hidden) + b1
        if e is not None:
            h = h + env[e]
        h = F.elu(h)
        out = torch.bmm(h.transpose(0, 1), W2).transpose(0, 1) + b2                # [B, n', 2k]
        return out[..., :self.k], out[..., self.k:].clamp(-4.0, 3.0)

    def nll(self, Z, obs, Zlag=None, e=None):
        mu, ls = self(Z, Zlag, e)
        r = ((Z - mu) / ls.exp()) ** 2 / 2 + ls + 0.5 * math.log(2 * math.pi)
        return (r * obs).sum((1, 2)) / obs.sum((1, 2)).clamp(min=1)

    def finalize(self, thresh=THRESH, keep_all=False):
        """Keep edges with weight >= thresh x max; then break remaining same-slice cycles at the weakest edge."""
        with torch.no_grad():
            self.edge_mask.fill_(1.0)
            A = self.adjacency()
            keep = torch.ones_like(A) if keep_all else (A >= thresh * A.max()).float()
            self.edge_mask.copy_(keep)
            S = (self.adjacency()[:, :self.n] > 0).cpu().numpy()
            W = self.adjacency()[:, :self.n].cpu().numpy()
            while True:
                cyc = _find_cycle(S)
                if not cyc:
                    break
                j, i = min(((cyc[t + 1], cyc[t]) for t in range(len(cyc) - 1)), key=lambda e: W[e[0], e[1]])
                S[j, i] = False
                self.edge_mask[j, i] = 0.0
        self.freeze()
        return self.topo_levels()

    def topo_levels(self):
        S = (self.adjacency()[:, :self.n] > 0).detach().cpu().numpy()        # S[j, i]: i -> j
        level = np.zeros(self.n, int)
        for _ in range(self.n + 1):
            new = np.array([max([level[i] + 1 for i in np.flatnonzero(S[j])], default=0) for j in range(self.n)])
            if (new == level).all():
                break
            level = new
        self.levels = [np.flatnonzero(level == v) for v in range(level.max() + 1)]
        self.levels = [l_ for l_ in self.levels if len(l_)]
        return self.levels

    def descendants(self, nodes):
        S = (self.adjacency() > 0).detach().cpu().numpy()                     # includes lag edges (i - n)
        n = self.n
        reach = set(int(x) for x in nodes)
        frontier = list(reach)
        while frontier:
            i = frontier.pop()
            kids = set(np.flatnonzero(S[:, i]).tolist())
            if self.lag:
                kids |= set(np.flatnonzero(S[:, n + i]).tolist())
            for j in kids - reach:
                reach.add(j)
                frontier.append(j)
        return sorted(reach - set(int(x) for x in nodes))

    def n_edges(self):
        with torch.no_grad():
            A = self.adjacency()
            return int((A[:, :self.n] > 0).sum()), int((A[:, self.n:] > 0).sum()) if self.lag else 0


def _find_cycle(S):
    n = len(S)
    color = [0] * n
    stack = []

    def dfs(v):
        color[v] = 1
        stack.append(v)
        for w in np.flatnonzero(S[:, v]):                                   # v -> w
            if color[w] == 1:
                return stack[stack.index(w):] + [w]
            if color[w] == 0:
                c = dfs(w)
                if c:
                    return c
        color[v] = 2
        stack.pop()
        return None
    import sys
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    for v in range(n):
        if color[v] == 0:
            c = dfs(v)
            if c:
                return c
    return None


# ------------------------------------------------------------------------------------------------ heads
class SeqHead(nn.Module):
    """E1: two-layer Transformer over windows (input: standardised features and missing mask)."""

    def __init__(self, d, n_out, dm=64, T=240):
        super().__init__()
        self.inp = nn.Linear(2 * d, dm)
        self.pos = nn.Parameter(torch.zeros(T, dm))
        layer = nn.TransformerEncoderLayer(dm, 4, 128, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.out = nn.Linear(dm, n_out)

    def forward(self, X, M, L):
        B, T, _ = X.shape
        pad = torch.arange(T, device=X.device)[None, :] >= L[:, None]
        h = self.enc(self.inp(torch.cat([X, M], -1)) + self.pos[:T], src_key_padding_mask=pad)
        h = (h * (~pad)[..., None]).sum(1) / (~pad).sum(1, keepdim=True).clamp(min=1)
        return self.out(h)


class MLPHead(nn.Module):
    def __init__(self, d_in, n_out):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 64), nn.ReLU(),
                                 nn.Linear(64, n_out))

    def forward(self, X, M, L=None):
        return self.net(torch.cat([X.flatten(1), M.flatten(1)], -1))


# ------------------------------------------------------------------------------------------------ the model
class CausalMalTraceX:
    """One modality: preprocessing, graph + mechanisms + head, calibration and the verification gate."""

    def __init__(self, data, seed=0, lam_inv=1.0, lam_cf=0.5, lam_sparse=1e-3, beta_mech=0.5, k_e3=16,
                 graph="learned", restrict=None, hidden=16, train_envs=None):
        self.d, self.seed = data, seed
        self.lam_inv, self.lam_cf, self.lam_sparse, self.beta = lam_inv, lam_cf, lam_sparse, beta_mech
        self.graph, self.restrict = graph, restrict
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.mod = data.name
        self.n_env = int(data.env.max()) + 1
        self.train_envs = sorted(set(int(v) for v in (train_envs if train_envs is not None else data.env)))
        self.k = k_e3 if self.mod == "E3" else 1
        self.multilabel = data.multilabel
        self.n_out = len(data.classes)
        self.group_names = list(data.node_groups)
        if self.mod == "E3":
            self.n_nodes = len(self.group_names)                                    # block nodes
            self.enc = nn.ModuleList([nn.Linear(len(data.node_groups[g]), self.k) for g in self.group_names])
            self.node_of_group = {g: [i] for i, g in enumerate(self.group_names)}
        else:
            self.n_nodes = data.X.shape[-1]
            self.enc = None
            self.node_of_group = {g: list(v) for g, v in data.node_groups.items()}
        allowed, penalty = self.priors()
        self.mech = Mechanisms(self.n_nodes, self.k, lag=(self.mod == "E1"), n_env=self.n_env, allowed=allowed,
                               penalty=penalty, hidden=hidden)
        if self.mod == "E1":
            self.head = SeqHead(self.n_nodes, self.n_out, T=data.X.shape[1])
        else:
            self.head = MLPHead(2 * self.n_nodes * self.k, self.n_out)
        self.temp = 1.0
        self.tau = np.full(self.n_out, 0.5)
        self.timing = {}
        self.rec_nodes = np.arange(self.n_nodes - 11, self.n_nodes) if self.mod == "E1" else np.array([], int)
        self.act_nodes = np.setdiff1d(np.arange(self.n_nodes), self.rec_nodes)

    # -------------------------------------------------------------------------------------------- priors GP1-GP5
    def node_rank(self):
        """Soft tactic-order rank of each node (GP2/GP3), used for penalties and the 'full' ablation order."""
        rank = np.full(self.n_nodes, 6)
        if self.mod == "E1":
            order = {"process_execution": 0, "script_command": 1, "process_access_injection": 2, "module_driver_load": 2,
                     "service_task": 3, "registry": 3, "file": 3, "wmi_pipes": 3, "logon_privilege": 3, "network": 4,
                     "logging_sensor_control": 5, "other": 6}
            for g, cols in self.d.node_groups.items():
                rank[cols] = order.get(g, 6)
            rank[self.n_nodes - 11:] = 7
        return rank

    def priors(self):
        n = self.n_nodes
        lag = self.mod == "E1"
        allowed = np.ones((n, 2 * n if lag else n))
        penalty = np.ones_like(allowed)
        if self.mod == "E1":
            n_act = n - 11                                                          # 7 flags + 4 absence at the end
            rec = set(range(n_act, n))
            absence = set(range(n - 4, n))
            for j in range(n):
                for i in rec:
                    if j not in rec:
                        allowed[j, i] = 0                                           # GP4: recording never causes activity
                        allowed[j, n + i] = 0
                if j in absence:
                    allowed[j, :] = 0                                               # collection setting: exogenous
            col_rank = self.node_rank()
            for j in range(n_act):
                for i in range(n_act):
                    penalty[j, i] = 0.5 if col_rank[i] < col_rank[j] else (2.0 if col_rank[i] > col_rank[j] else 1.0)
            penalty[:, n:] = 0.5                                                    # GP1: lag-one edges go forward
        # ------------------------------------------------ ablation graphs and edge restrictions
        if self.graph == "empty":
            allowed[:] = 0
        elif self.graph == "full":
            r = self.node_rank()
            order = np.lexsort((np.arange(n), r))                                   # prior order, then index
            pos = np.empty(n, int)
            pos[order] = np.arange(n)
            full = (pos[None, :] < pos[:, None]).astype(float)                      # i -> j iff i precedes j
            allowed[:, :n] = allowed[:, :n] * full
        if self.restrict and self.mod == "E1":
            spec_cols = self.col_channel()
            if "no_lag" in self.restrict:
                allowed[:, n:] = 0
            if "no_cross_channel" in self.restrict:
                same = spec_cols[None, :] == spec_cols[:, None]
                allowed[:, :n] = allowed[:, :n] * same
                allowed[:, n:] = allowed[:, n:] * same
            if "no_cross_type" in self.restrict:
                cnt = spec_cols >= 0
                kill = cnt[None, :] & cnt[:, None]
                allowed[:, :n] = allowed[:, :n] * ~kill
        if self.restrict and self.mod == "E2" and "within_plugin" in self.restrict:
            grp = np.full(n, -1)
            for gi, (g, cols) in enumerate(self.d.node_groups.items()):
                grp[cols] = gi
            allowed[:, :n] = allowed[:, :n] * (grp[None, :] == grp[:, None])
        return allowed, penalty

    def col_channel(self):
        """E1: channel of each count column (0-3); field statistics -2; recording columns -3."""
        ch = np.full(self.n_nodes, -2)
        cols = self.d.feature_columns if hasattr(self.d, "feature_columns") and self.d.feature_columns else None
        if cols:
            for j, c in enumerate(cols):
                if c.startswith("cnt_"):
                    ch[j] = ("Security", "System", "Sysmon", "PowerShell").index(c.split("_")[1])
        ch[self.n_nodes - 11:] = -3
        return ch

    # -------------------------------------------------------------------------------------------- preprocessing
    def fit_scaler(self, idx):
        X = self.d.X
        if self.mod == "E1":
            L = self.d.lengths[idx]
            rows = np.concatenate([np.asarray(X[i, :max(l, 1)]) for i, l in zip(idx, L)])
            self.mu_, self.sd_ = np.nanmean(rows, 0), np.nanstd(rows, 0) + 1e-3
        else:
            Z = signed_log(np.asarray(X[idx], np.float64))
            self.mu_, self.sd_ = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-3

    def transform(self, X):
        X = np.asarray(X, np.float64)
        Z = (X if self.mod == "E1" else signed_log(X)) - self.mu_
        Z = Z / self.sd_
        M = np.isnan(Z)
        return np.nan_to_num(Z).astype(np.float32), M.astype(np.float32)

    def nodes(self, Xt):
        """Standardised features -> node tensor [B, n, k] (E3: group encoders; others: scalars)."""
        if self.mod == "E3":
            return torch.stack([self.enc[i](Xt[:, self.d.node_groups[g]]) for i, g in enumerate(self.group_names)], 1)
        return Xt.unsqueeze(-1)

    def group_mask(self, M):
        """E3: share of missing features per block node [B, 9]."""
        return torch.stack([M[:, self.d.node_groups[g]].mean(1) for g in self.group_names], 1)

    def head_input(self, Z, M, Mg=None):
        if self.mod == "E3":
            Mg = self.group_mask(M) if Mg is None else Mg
            return Z.flatten(1), Mg.repeat_interleave(self.k, 1)
        return Z.squeeze(-1), M

    # -------------------------------------------------------------------------------------------- data access
    def batch_tensors(self, idx, X=None, L=None):
        """Records idx of the data (or rows of an external array X with lengths L, e.g. an intervened test set)."""
        if X is None:
            Xr = np.asarray(self.d.X[idx])
            Lr = self.d.lengths[idx]
            Y = torch.as_tensor(self.d.Y[idx])
            e = torch.as_tensor(self.d.env[idx])
        else:
            Xr, Lr = np.asarray(X[idx]), (L[idx] if L is not None else np.ones(len(idx), int))
            Y, e = None, None
        Xt, M = self.transform(Xr)
        return torch.from_numpy(Xt), torch.from_numpy(M), torch.as_tensor(np.asarray(Lr)), Y, e

    def params(self):
        return self.head_params() + list(self.mech.parameters())

    def head_params(self):
        ps = list(self.head.parameters())
        if self.enc is not None:
            ps += list(self.enc.parameters())
        return ps

    def logits(self, Z, M, L=None, Mg=None):
        if self.mod == "E1":
            return self.head(Z.squeeze(-1), M, L)
        a, b = self.head_input(Z, M, Mg)
        return self.head(a, b)

    def att_loss(self, lg, y):
        if self.multilabel:
            return F.binary_cross_entropy_with_logits(lg, y.float(), reduction="none").mean(1)
        return F.cross_entropy(lg, y, reduction="none")

    def mech_nll(self, Z, M, L, e):
        """Per-record mechanism NLL (equation (6)); E1 on valid windows only."""
        if self.mod == "E1":
            B, T, n, _ = Z.shape
            valid = torch.arange(T)[None, :] < L[:, None]
            Zl = torch.cat([torch.zeros_like(Z[:, :1]), Z[:, :-1]], 1)
            obs = (1.0 - M).unsqueeze(-1)
            ee = e[:, None].expand(B, T)
            v = valid.reshape(-1)
            nll_v = self.mech.nll(Z.reshape(B * T, n, 1)[v], obs.reshape(B * T, n, 1)[v],
                                  Zl.reshape(B * T, n, 1)[v], ee.reshape(-1)[v])
            out = torch.zeros(B * T)
            out[v] = nll_v
            return out.reshape(B, T).sum(1) / valid.sum(1).clamp(min=1)
        obs = torch.ones_like(Z) if self.mod == "E3" else (1.0 - M.unsqueeze(-1))
        return self.mech.nll(Z, obs, None, e)

    def nuisance(self, Xt, M, rate):
        """Environment/nuisance counterfactual for L_cf: MCAR loss of activity cells (no gradient into the
        mechanisms)."""
        drop = (torch.rand_like(Xt) < rate).float()
        if self.mod == "E1":
            drop[..., -11:] = 0.0
        return Xt * (1 - drop), torch.clamp(M + drop, 0, 1)

    # -------------------------------------------------------------------------------------------- training
    def fit(self, idx_fit, idx_val, epochs_head=30, epochs_mech=30, batch=None, lr=1e-3, log=print,
            parts=("head", "mech"), min_epoch=3, ckpt=None, stop_at=None, mech_reserve_s=150):
        """ckpt/stop_at (optional, S5 resumable chunks): the head state is saved after every epoch; when the next
        epoch (or the mechanism block, given mech_reserve_s) would end after stop_at, Partial is raised and a
        later call with the same ckpt resumes bit-for-bit (optimizer and random-number states included)."""
        t0 = time.time()
        self.fit_scaler(idx_fit)
        self.idx_fit = np.asarray(idx_fit)
        batch = batch or (16 if self.mod == "E1" else 256)
        self.history = {"head": [], "mech": []}
        if "head" in parts:
            th = time.time()
            prev = self._fit_head(idx_fit, idx_val, epochs_head, batch, lr, log, min_epoch, ckpt=ckpt, stop_at=stop_at)
            self.timing["head_fit_s"] = time.time() - th + (prev or 0.0)
            if stop_at is not None and "mech" in parts and time.time() + mech_reserve_s > stop_at:
                raise Partial("head finished; mechanism block in the next chunk")
        if "mech" in parts:
            tm = time.time()
            self._fit_mech(idx_fit, epochs_mech, batch, lr, log)
            self.timing["graph_fit_s"] = time.time() - tm
        self.levels = self.mech.finalize(keep_all=(self.graph == "full"))
        if "head" in parts:
            self.fit_temperature(idx_val)
        self.timing["fit_s"] = time.time() - t0
        return self.history

    def _fit_head(self, idx_fit, idx_val, epochs, batch, lr, log, min_epoch, ckpt=None, stop_at=None):
        """Attribution block: L_att + lambda_inv V-REx + lambda_cf L_cf; epoch chosen on the validation score
        (macro-F1 for E2/E3, mean average precision for E1), ties broken by the lower validation loss (S5).
        Returns the head seconds spent in earlier chunks (0 without a checkpoint)."""
        torch.manual_seed(self.seed)
        opt = torch.optim.Adam(self.head_params(), lr=lr)
        rng = np.random.default_rng(self.seed)
        best, best_state = ((-float("inf"), -float("inf")), -1), None
        start, prev_s = 0, 0.0
        if ckpt is not None and os.path.exists(ckpt):
            st = torch.load(ckpt, weights_only=False)
            with torch.no_grad():
                for p, v in zip(self.head_params(), st["params"]):
                    p.copy_(v)
            opt.load_state_dict(st["opt"])
            rng.bit_generator.state = st["rng"]
            torch.set_rng_state(st["torch_rng"])
            best, best_state, start, prev_s = st["best"], st["best_state"], st["next_epoch"], st["seconds"]
            self.history["head"] = st["history"]
            log(f"[{self.mod}] head resumed at epoch {start} ({prev_s:.0f}s in earlier chunks)")
        t_chunk = time.time()
        for ep in range(start, epochs):
            if stop_at is not None and ep > start:
                ep_s = max(h["seconds"] for h in self.history["head"][start:])
                if time.time() + 1.2 * ep_s > stop_at:
                    raise Partial(f"head stopped before epoch {ep} of {epochs}; checkpoint {ckpt}")
            te = time.time()
            self.head.train()
            perm = rng.permutation(idx_fit)
            tot = 0.0
            for s in range(0, len(perm), batch):
                b = perm[s:s + batch]
                Xt, M, L, y, e = self.batch_tensors(b)
                Z = self.nodes(Xt)
                lg = self.logits(Z, M, L)
                la = self.att_loss(lg, y)
                risks = torch.stack([la[e == v].mean() for v in torch.unique(e)])
                vrex = risks.var(unbiased=False) if len(risks) > 1 else torch.zeros(())
                kl = torch.zeros(())
                if self.lam_cf > 0:
                    X2, M2 = self.nuisance(Xt, M, 0.2)
                    lg2 = self.logits(self.nodes(X2), M2, L)
                    lg_ref = lg.detach()
                    if self.multilabel:
                        p, q = torch.sigmoid(lg_ref).clamp(1e-5, 1 - 1e-5), torch.sigmoid(lg2).clamp(1e-5, 1 - 1e-5)
                        kl = (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).sum(1).mean()
                    else:
                        kl = F.kl_div(F.log_softmax(lg2, 1), F.softmax(lg_ref, 1), reduction="batchmean")
                loss = la.mean() + self.lam_inv * vrex + self.lam_cf * kl
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.head_params(), 5.0)
                opt.step()
                tot += loss.item() * len(b)
            vl, vs = self.val_loss(idx_val, score=True)
            self.history["head"].append({"epoch": ep, "train_loss": tot / len(perm), "val_loss": vl, "val_score": vs,
                                         "seconds": time.time() - te})
            if ep >= min_epoch - 1 and (vs, -vl) > best[0]:                      # S5: validation score, then loss
                best = ((vs, -vl), ep)
                best_state = [p.detach().clone() for p in self.head_params()]
            log(f"[{self.mod}] head epoch {ep} loss {tot / len(perm):.4f} val {vl:.4f} {time.time() - te:.1f}s")
            if ckpt is not None:
                tmp = ckpt + ".tmp"
                torch.save({"params": [p.detach().clone() for p in self.head_params()], "opt": opt.state_dict(),
                            "rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(), "best": best,
                            "best_state": best_state, "next_epoch": ep + 1, "history": self.history["head"],
                            "seconds": prev_s + time.time() - t_chunk}, tmp)
                os.replace(tmp, ckpt)
        if best_state is not None:
            with torch.no_grad():
                for p, v in zip(self.head_params(), best_state):
                    p.copy_(v)
        self.best_epoch = best[1]
        self.head.eval()
        return prev_s

    @torch.no_grad()
    def val_loss(self, idx, score=False):
        """Validation attribution loss; with score=True also the selection score: macro-F1 over the classes
        present (multi-class) or mean average precision over labels with a positive (multi-label)."""
        self.head.eval()
        out, lgs = [], []
        for s in range(0, len(idx), 64 if self.mod == "E1" else 4096):
            Xt, M, L, y, e = self.batch_tensors(idx[s:s + (64 if self.mod == "E1" else 4096)])
            lg = self.logits(self.nodes(Xt), M, L)
            out.append(self.att_loss(lg, y))
            lgs.append(lg)
        vl = float(torch.cat(out).mean())
        if not score:
            return vl
        return vl, selection_score(torch.cat(lgs).numpy(), self.d.Y[idx], self.multilabel)

    def _fit_mech(self, idx_fit, epochs, batch, lr, log):
        """Mechanism block: beta NLL + augmented-Lagrangian acyclicity + weighted sparsity (equations (6), (7))."""
        torch.manual_seed(self.seed + 1)
        self.mech.unfreeze()
        opt = torch.optim.Adam(self.mech.parameters(), lr=lr)
        rng = np.random.default_rng(self.seed + 1)
        rho, alpha_l, h_prev = 1.0, 0.0, float("inf")
        use_h = self.graph == "learned"
        for ep in range(epochs):
            te = time.time()
            perm = rng.permutation(idx_fit)
            tot = 0.0
            for s in range(0, len(perm), batch):
                b = perm[s:s + batch]
                Xt, M, L, y, e = self.batch_tensors(b)
                with torch.no_grad():
                    Z = self.nodes(Xt)                                               # E3: frozen encoders
                nll = self.mech_nll(Z, M, L, e)
                loss = self.beta * nll.mean()
                if use_h:
                    h = self.mech.acyclicity()
                    loss = loss + alpha_l * h + rho / 2 * h * h + self.lam_sparse * (self.mech.adjacency() * self.mech.penalty).sum()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.mech.parameters(), 5.0)
                opt.step()
                tot += loss.item() * len(b)
            with torch.no_grad():
                hv = float(self.mech.acyclicity())
            if use_h:
                alpha_l += rho * hv
                if hv > 0.25 * h_prev:
                    rho = min(rho * 5, 1e4)
                h_prev = hv
            self.history["mech"].append({"epoch": ep, "loss": tot / len(perm), "h": hv, "seconds": time.time() - te})
            log(f"[{self.mod}] mech epoch {ep} loss {tot / len(perm):.4f} h(W) {hv:.4f} {time.time() - te:.1f}s")

    # -------------------------------------------------------------------------------------------- calibration
    @torch.no_grad()
    def predict_logits(self, idx, X=None, L=None):
        self.head.eval()
        out = []
        bs = 64 if self.mod == "E1" else 4096
        for s in range(0, len(idx), bs):
            Xt, M, Lb, _, _ = self.batch_tensors(idx[s:s + bs], X, L)
            out.append(self.logits(self.nodes(Xt), M, Lb))
        return torch.cat(out).numpy() if out else np.zeros((0, self.n_out))

    def proba(self, lg):
        lg = lg / self.temp
        if self.multilabel:
            return 1 / (1 + np.exp(-lg))
        e = np.exp(lg - lg.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    def predict_proba(self, idx, X=None, L=None):
        return self.proba(self.predict_logits(np.asarray(idx), X, L))

    def fit_temperature(self, idx_val):
        """Equation (15): T_c minimises the validation NLL; per-label thresholds (E1) maximise validation F1."""
        lg = self.predict_logits(idx_val)
        y = self.d.Y[idx_val]
        best = (1e18, 1.0)
        for T in np.exp(np.linspace(np.log(0.25), np.log(8), 60)):
            if self.multilabel:
                p = np.clip(1 / (1 + np.exp(-lg / T)), 1e-6, 1 - 1e-6)
                nll = -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()
            else:
                z = lg / T
                z = z - z.max(1, keepdims=True)
                nll = -(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean()
            best = min(best, (nll, T))
        self.temp = float(best[1])
        if self.multilabel:
            self.tau = tune_thresholds(self.proba(lg), y)

    def calibrate(self, idx_cal):
        """Algorithm 2 line 3: class scores (Mondrian by label, small families pooled), OOD scores."""
        self.cal_idx = np.asarray(idx_cal)
        self.cal_p = self.predict_proba(self.cal_idx)
        self.cal_y = self.d.Y[self.cal_idx]
        self.cal_nll = self.record_nll(self.cal_idx)
        if not self.multilabel:
            cnt = np.bincount(self.cal_y, minlength=self.n_out)
            self.pooled = np.flatnonzero(cnt < MIN_CLASS)                           # D4: pooled as one class
        return self

    @torch.no_grad()
    def record_nll(self, idx, X=None, L=None):
        out = []
        bs = 32 if self.mod == "E1" else 4096
        for s in range(0, len(idx), bs):
            Xt, M, Lb, _, e = self.batch_tensors(idx[s:s + bs], X, L)
            if e is None:
                e = torch.zeros(len(Xt), dtype=torch.long)
            out.append(self.mech_nll(self.nodes(Xt), M, Lb, e).numpy())
        return np.concatenate(out) if out else np.zeros(0)

    # ---------------------------------------------------------------------- conformal sets (equation (16))
    def pvals_binary(self, P):
        """Mondrian p-values for y in {0, 1} of every technique: P [N, A] -> (pv0, pv1) [N, A]."""
        pv0, pv1 = np.ones_like(P), np.ones_like(P)
        for a in range(self.n_out):
            for yv, pv in ((0, pv0), (1, pv1)):
                cal = self.cal_p[self.cal_y[:, a] == yv, a]
                sc = np.sort(1 - cal if yv == 1 else cal)
                s = 1 - P[:, a] if yv == 1 else P[:, a]
                pv[:, a] = (1 + len(sc) - np.searchsorted(sc, s, side="left")) / (len(sc) + 1)
        return pv0, pv1

    def class_space(self, P):
        """Probabilities over the conformal classes: unpooled families + one pooled pseudo-class (D4)."""
        keep = np.setdiff1d(np.arange(self.n_out), self.pooled)
        Q = P[:, keep]
        if len(self.pooled):
            Q = np.column_stack([Q, P[:, self.pooled].sum(1)])
        return Q, keep

    def to_cspace(self, y):
        keep = np.setdiff1d(np.arange(self.n_out), self.pooled)
        pos = {int(c): i for i, c in enumerate(keep)}
        return np.array([pos.get(int(v), len(keep)) for v in np.atleast_1d(y)])

    def pvals_class(self, P):
        """Mondrian p-values of every conformal class for records P [N, C] -> [N, C']."""
        Q, keep = self.class_space(P)
        Qc, _ = self.class_space(self.cal_p)
        yc = self.to_cspace(self.cal_y)
        pv = np.ones_like(Q)
        for c in range(Q.shape[1]):
            sc = np.sort(1 - Qc[yc == c, c])
            pv[:, c] = (1 + len(sc) - np.searchsorted(sc, 1 - Q[:, c], side="left")) / (len(sc) + 1)
        return pv

    def p_ood(self, nll):
        nll = np.atleast_1d(nll)
        if len(self.cal_nll) < MIN_OOD:
            return np.ones(len(nll))                                                # D4: check needs 99 records
        sc = np.sort(self.cal_nll)
        return (1 + len(sc) - np.searchsorted(sc, nll, side="left")) / (len(sc) + 1)

    def gate(self, P, nll, attributions):
        """Equation (19) gate per (record row r, label a): 'pass' or 'abstain' with the reason.
        attributions: list of (r, a). Returns dict (r, a) -> (status, p_ood, set)."""
        pood = self.p_ood(nll)
        out = {}
        if self.multilabel:
            pv0, pv1 = self.pvals_binary(P)
            for r, a in attributions:
                st = {y for y, pv in ((0, pv0[r, a]), (1, pv1[r, a])) if pv > ALPHA}
                ok = st == {1}
                out[(r, a)] = ("abstain" if (pood[r] <= ALPHA_OOD or not ok) else "pass", float(pood[r]), sorted(st))
        else:
            pv = self.pvals_class(P)
            for r, a in attributions:
                ac = int(self.to_cspace([a])[0])
                st = set(np.flatnonzero(pv[r] > ALPHA).tolist())
                ok = (st == {ac}) and a not in self.pooled
                out[(r, a)] = ("abstain" if (pood[r] <= ALPHA_OOD or not ok) else "pass", float(pood[r]), sorted(st))
        return out

    # -------------------------------------------------------------------------------------------- counterfactuals
    @torch.no_grad()
    def record_state(self, i, X=None, L=None, env=None):
        """Factual node tensor of one record: E1 [T_i, n, 1]; tabular [1, n, k]; mask (E1 [T_i, n]; E2 [1, n];
        E3 group mask [1, 9]); environment; abducted noise U (same shape as Z)."""
        Xt, M, Lb, _, e = self.batch_tensors(np.array([i]), X, L)
        e = int(e[0]) if e is not None else int(env if env is not None else 0)
        if self.mod == "E1":
            T = max(int(Lb[0]), 1)
            Z, Mr = Xt[0, :T].unsqueeze(-1), M[0, :T]
        else:
            Z = self.nodes(Xt)
            Mr = self.group_mask(M) if self.mod == "E3" else M
        U = self.abduct(Z, torch.full((len(Z),), e))
        return {"Z": Z, "M": Mr, "e": e, "U": U}

    @torch.no_grad()
    def abduct(self, Z, E):
        """Equation (6): u = (x - mu(pa)) / sigma(pa) for every node (E1: windows as rows, lag from row t - 1)."""
        if self.mod == "E1":
            Zl = torch.cat([torch.zeros_like(Z[:1]), Z[:-1]], 0)
            mu, ls = self.mech(Z, Zl, E)
        else:
            mu, ls = self.mech(Z, None, E)
        return (Z - mu) / ls.exp()

    @torch.no_grad()
    def propagate(self, Zc, U, E, upd):
        """Prediction step for a batch of counterfactual rows: Zc, U [R, T, n, k]; E [R]; upd [R, n] (bool) nodes
        regenerated from their abducted noise in topological order (E1 window by window, lag from t - 1)."""
        R, T = Zc.shape[:2]
        if not upd.any():
            return Zc
        lv_need = [(lv, upd[:, lv]) for lv in self.levels if upd[:, lv].any()]
        for t in range(T):
            Zl = (Zc[:, t - 1] if t > 0 else torch.zeros_like(Zc[:, 0])) if self.mod == "E1" else None
            for lv, m in lv_need:
                mu, ls = self.mech(Zc[:, t], Zl, E, nodes=lv)
                new = mu + ls.exp() * U[:, t, lv]
                Zc[:, t, lv] = torch.where(m.unsqueeze(-1), new, Zc[:, t, lv])
        return Zc

    @torch.no_grad()
    def head_rows(self, Zc, Mc, Lc=None):
        """Attribution probabilities of counterfactual rows: E1 Zc [R, T, n, 1], Mc [R, T, n], Lc [R];
        tabular Zc [R, 1, n, k], Mc [R, n] (E2) or [R, 9] (E3 group mask)."""
        self.head.eval()
        out = []
        bs = 256 if self.mod == "E1" else 8192
        for s in range(0, len(Zc), bs):
            if self.mod == "E1":
                lg = self.head(Zc[s:s + bs].squeeze(-1), Mc[s:s + bs], Lc[s:s + bs])
            elif self.mod == "E3":
                a, b = self.head_input(Zc[s:s + bs, 0], None, Mc[s:s + bs])
                lg = self.head(a, b)
            else:
                lg = self.head(Zc[s:s + bs, 0].squeeze(-1), Mc[s:s + bs])
            out.append(lg)
        return self.proba(torch.cat(out).numpy())

    def _align(self, Z, T):
        """Cyclic window alignment of an E1 trace to T windows (S4 donor alignment)."""
        reps = int(np.ceil(T / len(Z)))
        return Z.repeat(reps, 1, 1)[:T]

    def _desc_mask(self, nodes):
        m = np.zeros(self.n_nodes, bool)
        m[self.mech.descendants(nodes)] = True
        return m

    @torch.no_grad()
    def nec_rows(self, st, groups, donor_states, prop=True, node_sets=None):
        """x^cf(g, b_k) for every group g in groups and donor k: rows ordered (g, k). prop=False: plain substitution
        without the SCM (occlusion; used by the CoShaRE-style comparator)."""
        Z, U = st["Z"], st["U"]
        node_sets = node_sets if node_sets is not None else [self.node_of_group[g] for g in groups]
        K, G = len(donor_states), len(node_sets)
        Zc = Z.unsqueeze(0).repeat(G * K, *([1] * Z.dim())).clone()
        if self.mod != "E1":
            Zc = Zc.reshape(G * K, 1, self.n_nodes, self.k)
            Uc = U.reshape(1, 1, self.n_nodes, self.k).expand(G * K, -1, -1, -1)
        else:
            Uc = U.unsqueeze(0).expand(G * K, -1, -1, -1)
        upd = np.zeros((G * K, self.n_nodes), bool)
        for gi, nodes in enumerate(node_sets):
            dm = self._desc_mask(nodes)
            for k, D in enumerate(donor_states):
                r = gi * K + k
                if self.mod == "E1":
                    Zc[r][:, nodes] = self._align(D["Z"], len(Z))[:, nodes]
                else:
                    Zc[r, 0, nodes] = D["Z"].reshape(self.n_nodes, self.k)[nodes]
                upd[r] = dm
        E = torch.full((G * K,), st["e"])
        if prop:
            Zc = self.propagate(Zc, Uc, E, torch.as_tensor(upd))
        Mc = st["M"].unsqueeze(0).expand(G * K, *st["M"].shape) if self.mod == "E1" else st["M"].expand(G * K, -1)
        Lc = torch.full((G * K,), len(Z)) if self.mod == "E1" else None
        return self.head_rows(Zc, Mc, Lc), Zc

    @torch.no_grad()
    def suf_rows(self, st, groups, donor_states, prop=True, node_sets=None):
        """z_k^cf(g, x_g): the record's group values inserted into donor traces z_k; rows ordered (g, k).
        node_sets: explicit node lists instead of groups (e.g. the union mask of the CoShaRE-style comparator)."""
        K = len(donor_states)
        node_sets = node_sets if node_sets is not None else [self.node_of_group[g] for g in groups]
        G = len(node_sets)
        if self.mod == "E1":
            Tm = max(len(D["Z"]) for D in donor_states)
            Zc = torch.zeros(G * K, Tm, self.n_nodes, 1)
            Uc = torch.zeros(G * K, Tm, self.n_nodes, 1)
            Mc = torch.ones(G * K, Tm, self.n_nodes)
            Lc = torch.zeros(G * K, dtype=torch.long)
        else:
            Zc = torch.zeros(G * K, 1, self.n_nodes, self.k)
            Uc = torch.zeros(G * K, 1, self.n_nodes, self.k)
            Mc = torch.zeros(G * K, *st["M"].shape[1:])
            Lc = None
        E = torch.zeros(G * K, dtype=torch.long)
        upd = np.zeros((G * K, self.n_nodes), bool)
        for gi, nodes in enumerate(node_sets):
            dm = self._desc_mask(nodes)
            for k, D in enumerate(donor_states):
                r = gi * K + k
                if self.mod == "E1":
                    Td = len(D["Z"])
                    Zc[r, :Td] = D["Z"]
                    Zc[r, :Td][:, nodes] = self._align(st["Z"], Td)[:, nodes]
                    Uc[r, :Td] = D["U"]
                    Mc[r, :Td] = D["M"]
                    Lc[r] = Td
                else:
                    Zc[r, 0] = D["Z"].reshape(self.n_nodes, self.k)
                    Zc[r, 0, nodes] = st["Z"].reshape(self.n_nodes, self.k)[nodes]
                    Uc[r, 0] = D["U"].reshape(self.n_nodes, self.k)
                    Mc[r] = D["M"][0]
                E[r] = D["e"]
                upd[r] = dm
        if prop:
            Zc = self.propagate(Zc, Uc, E, torch.as_tensor(upd))
        return self.head_rows(Zc, Mc, Lc), Zc

    @torch.no_grad()
    def inv_rows(self, st, groups, K, rng, drop_rate=0.1, node_sets=None):
        """tau_nu(x^cf(e, e'_k)): other training environment, non-cited activity nodes regenerated level by level,
        then 10% nuisance loss outside g (never on recording nodes); rows ordered (g, k)."""
        node_sets = node_sets if node_sets is not None else [self.node_of_group[g] for g in groups]
        G = len(node_sets)
        Z, U = st["Z"], st["U"]
        envs = [v for v in self.train_envs if v != st["e"]] or [st["e"]]
        e_alt = rng.choice(envs, size=G * K)
        if self.mod == "E1":
            Zc = Z.unsqueeze(0).repeat(G * K, 1, 1, 1).clone()
            Uc = U.unsqueeze(0).expand(G * K, -1, -1, -1)
            Mc = st["M"].unsqueeze(0).repeat(G * K, 1, 1).clone()
            Lc = torch.full((G * K,), len(Z))
        else:
            Zc = Z.reshape(1, 1, self.n_nodes, self.k).repeat(G * K, 1, 1, 1).clone()
            Uc = U.reshape(1, 1, self.n_nodes, self.k).expand(G * K, -1, -1, -1)
            Mc = st["M"].repeat(G * K, 1).clone()
            Lc = None
        upd = np.zeros((G * K, self.n_nodes), bool)
        drops = []
        for gi, nds in enumerate(node_sets):
            nodes = set(nds)
            others = np.array([j for j in self.act_nodes if j not in nodes], int)
            for k in range(K):
                r = gi * K + k
                upd[r, others] = True
                drops.append((r, others))
        Zc = self.propagate(Zc, Uc, torch.as_tensor(e_alt), torch.as_tensor(upd))
        for r, others in drops:                                                       # nuisance tau_nu outside g
            if self.mod == "E1":
                dm = np.zeros((Zc.shape[1], self.n_nodes), bool)
                dm[:, others] = rng.random((Zc.shape[1], len(others))) < drop_rate
                dmt = torch.as_tensor(dm)
                Zc[r][dmt] = 0.0
                Mc[r] = torch.clamp(Mc[r] + dmt.float(), 0, 1)
            else:
                dn = others[rng.random(len(others)) < drop_rate]
                if len(dn):
                    Zc[r, 0, dn] = 0.0
                    Mc[r, dn] = 1.0
        return self.head_rows(Zc, Mc, Lc), Zc

    def yes(self, p, a):
        return (p[..., a] >= self.tau[a]) if self.multilabel else (p.argmax(-1) == a)

    # -------------------------------------------------------------------------------------------- verification
    def verify(self, st, p, a, donor_states_ie, donor_states_nec, donor_states_suf, rng, K=None, cited=None,
               keep_cf=False, union=False):
        """Algorithm 2 lines 8-16 for attribution a of one record state st with factual probabilities p:
        IE over all groups (10), cited groups (top 3, or given), PN, PS, Inv (12), bounds (13), s_a (18)."""
        K = K or K_CF
        out = {}
        if cited is None:
            pie, _ = self.nec_rows(st, self.group_names, donor_states_ie[:K])
            pie = pie[..., a].reshape(len(self.group_names), -1)
            ie = {g: float(p[a] - pie[gi].mean()) for gi, g in enumerate(self.group_names)}
            cited = sorted(ie, key=lambda g: -ie[g])[:TOP_G]
            out["IE"] = ie
        else:
            ie = None
        pn, Zn = self.nec_rows(st, cited, donor_states_nec[:K])
        ps, Zs = self.suf_rows(st, cited, donor_states_suf[:K])
        pi, Zi = self.inv_rows(st, cited, K, rng)
        G = len(cited)
        yn = self.yes(pn, a).reshape(G, K)
        ys = self.yes(ps, a).reshape(G, K)
        yi = self.yes(pi, a).reshape(G, K)
        scores = {}
        for gi, g in enumerate(cited):
            PN, PS, Inv = float(1 - yn[gi].mean()), float(ys[gi].mean()), float(yi[gi].mean())
            raw = (PN, PS)
            bnd = self.bounds.get((a, g)) if hasattr(self, "bounds") else None
            used_lb = False
            if bnd and (bnd["monotonicity_violation"] > TP_MAX_VIOL or not (bnd["pn_lb"] <= PN <= bnd["pn_ub"])):
                PN, used_lb = bnd["pn_lb"], True
            if bnd and (bnd["monotonicity_violation"] > TP_MAX_VIOL or not (bnd["ps_lb"] <= PS <= bnd["ps_ub"])):
                PS, used_lb = bnd["ps_lb"], True
            iev = ie[g] if ie is not None else float(p[a] - pn[gi * K:(gi + 1) * K, a].mean())
            scores[g] = {"IE": iev, "PN": PN, "PS": PS, "Inv": Inv, "s": min(PN, PS, Inv), "PN_raw": raw[0],
                         "PS_raw": raw[1], "bounds_used": used_lb,
                         "validity_nec": float(yn[gi].mean() < 1) if False else float((~yn[gi]).mean())}
        gbest = max(scores, key=lambda g: (scores[g]["s"], scores[g]["IE"]))
        out.update({"cited": cited, "scores": scores, "s_a": scores[gbest]["s"], "IE_best": scores[gbest]["IE"],
                    "g_best": gbest})
        if union:                                                                   # S5 sensitivity: cited set as one cause
            un = sorted(set(j for g in cited for j in self.node_of_group[g]))
            pu, _ = self.nec_rows(st, None, donor_states_nec[:K], node_sets=[un])
            su, _ = self.suf_rows(st, None, donor_states_suf[:K], node_sets=[un])
            iu, _ = self.inv_rows(st, None, K, rng, node_sets=[un])
            PNu, PSu, Iu = float(1 - self.yes(pu, a).mean()), float(self.yes(su, a).mean()), float(self.yes(iu, a).mean())
            out["union"] = {"PN": PNu, "PS": PSu, "Inv": Iu, "s": min(PNu, PSu, Iu),
                            "IE": float(p[a] - pu[:, a].mean())}
        if keep_cf:
            out["cf"] = {"nec": Zn, "suf": Zs, "inv": Zi, "p_nec": pn, "p_suf": ps, "p_inv": pi}
        return out

    def p_verify(self, s_a, ie_a):
        """Equation (18) p-value against wrong calibration attributions, ties broken by IE (D2)."""
        wrong = getattr(self, "wrong_scores", None)
        if wrong is None or len(wrong) < MIN_WRONG:
            return None
        ws, wi = wrong[:, 0], wrong[:, 1]
        ge = (ws > s_a) | ((ws == s_a) & (wi >= ie_a))
        return float((1 + ge.sum()) / (len(ws) + 1))

    def group_activity(self, Z, nodes):
        return float(Z[..., nodes, :].abs().mean()) if self.mod != "E1" else float(Z[:, nodes].abs().mean())

    def tian_pearl(self, states, a, g, donor_states, rng):
        """Population terms of equation (13) for (a, g) on calibration record states and the monotonicity check.
        State c of g: group activity above the median of donor activity; y_c' from one necessity counterfactual per
        record (donor values); y_c from inserting the group of a positive record into each record."""
        nodes = self.node_of_group[g]
        P = np.array([s["p"] for s in states])
        y = np.asarray(self.yes(P, a), bool)
        thr = np.median([self.group_activity(D["Z"], nodes) for D in donor_states])
        c = np.array([self.group_activity(s["Z"], nodes) > thr for s in states])
        pos = [s for s, yy in zip(states, y) if yy]
        y_cp, y_c, viol = [], [], []
        for j, s in enumerate(states):
            D = donor_states[int(rng.integers(len(donor_states)))]
            pc, _ = self.nec_rows(s, [g], [D])
            y_cp.append(bool(self.yes(pc[0], a)))
            if not y[j]:
                viol.append(y_cp[-1])                                               # removing g creates a: violation
            if pos:
                src = pos[int(rng.integers(len(pos)))]
                ps, _ = self.suf_rows(src, [g], [s])
                y_c.append(bool(self.yes(ps[0], a)))
        Py, Pycp = y.mean(), np.mean(y_cp)
        Pyc = np.mean(y_c) if y_c else Py
        Pcy, Pcpyp = (c & y).mean(), (~c & ~y).mean()
        pn_lb = max(0.0, (Py - Pycp) / Pcy) if Pcy > 0 else 0.0
        pn_ub = min(1.0, ((1 - Pycp) - Pcpyp) / Pcy) if Pcy > 0 else 1.0
        ps_lb = max(0.0, (Pyc - Py) / Pcpyp) if Pcpyp > 0 else 0.0
        ps_ub = min(1.0, (Pyc - Pcy) / Pcpyp) if Pcpyp > 0 else 1.0
        return {"P_y": float(Py), "P_y_cprime": float(Pycp), "P_y_c": float(Pyc), "P_c_y": float(Pcy),
                "P_cprime_yprime": float(Pcpyp), "pn_lb": float(pn_lb), "pn_ub": float(max(pn_ub, pn_lb)),
                "ps_lb": float(ps_lb), "ps_ub": float(max(ps_ub, ps_lb)),
                "monotonicity_violation": float(np.mean(viol)) if viol else 0.0, "n": len(states)}

    def model_hash(self):
        return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in self.params())).hexdigest()


def selection_score(lg, y, multilabel):
    """Epoch-selection score on validation data (S5): mean AP (multi-label) or macro-F1 over present classes."""
    from sklearn.metrics import average_precision_score, f1_score
    if multilabel:
        cols = [a for a in range(y.shape[1]) if 0 < y[:, a].sum()]
        return float(np.mean([average_precision_score(y[:, a], lg[:, a]) for a in cols])) if cols else 0.0
    return float(f1_score(y, lg.argmax(1), labels=np.unique(y), average="macro", zero_division=0))


def tune_thresholds(P, Y, grid=np.linspace(0.05, 0.95, 19)):
    """Per-label thresholds maximising validation F1 (0.5 for labels without validation positives)."""
    tau = np.full(P.shape[1], 0.5)
    for a in range(P.shape[1]):
        if Y[:, a].sum() == 0:
            continue
        f1s = [(2 * ((P[:, a] >= t) & (Y[:, a] == 1)).sum() / max(((P[:, a] >= t).sum() + Y[:, a].sum()), 1), -abs(t - 0.5), t)
               for t in grid]
        tau[a] = max(f1s)[2]
    return tau
