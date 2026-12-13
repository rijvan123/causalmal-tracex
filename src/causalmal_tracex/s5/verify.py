# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5 counterfactual verification (Algorithm 2, equations (9)-(19)) at scale, with the two comparators of S1 D1.

* Attributions: E1 every technique with p_a >= tau_a; E2 the predicted family when it is not 'benign'; E3 the
  predicted family. An attribution is correct if a is in the true label set (E1) or equals the true family.
* Donors (S4 D2): fit-split records that are negative for a (true label and model prediction); E1 also without
  clearing or logging-change events and with the same collected channels; ranked by distance in record volume.
  The K nearest serve as baselines b for IE and PN, the next K as sufficiency donors z_k.
* C- = scores (s_a, IE) of wrong calibration attributions that pass the abstention filter (conformal p-values
  computed leave-one-out on the calibration split); 'gate off' uses every wrong calibration attribution.
* Tian-Pearl terms per (a, g) on calibration records (E2: a random sample of 1,000) and the monotonicity check.
* Comparators: Transcend-style credibility rejection (conformal p-value of the attributed label; verified when it is
  above the threshold that admits at most 5% of wrong calibration attributions) and a CoShaRE-style mask (three
  groups ranked by occlusion on the head, sufficiency share of the masked evidence filled from donors, no SCM, same
  p-value rule against wrong calibration attributions).
Tabular modalities (E2, E3) are verified in batches of records; E1 record by record (variable trace length)."""
import os
import pickle
import time

import numpy as np
import pandas as pd
import torch

from causalmal_tracex.models import cmt as C
from causalmal_tracex.s5.common import DERIVED, sid

PHI = 0.05


# ------------------------------------------------------------------------------------------------ attributions
def attributions(m, P):
    """(row, label) pairs of the attributions the model makes on probability rows P."""
    if m.multilabel:
        r, a = np.nonzero(P >= m.tau[None, :])
        return list(zip(r.tolist(), a.tolist()))
    am = P.argmax(1)
    keep = am != m.d.benign_class if m.d.benign_class >= 0 else np.ones(len(am), bool)
    return [(int(r), int(am[r])) for r in np.flatnonzero(keep)]


def correct(m, Y, att):
    if m.multilabel:
        return np.array([bool(Y[r, a]) for r, a in att])
    return np.array([int(Y[r]) == a for r, a in att])


# ------------------------------------------------------------------------------------------------ conformal (LOO)
def gate_loo(m, att):
    """Abstention filter for calibration attributions with leave-one-out conformal p-values (the record's own
    score is removed from its stratum), so wrong calibration attributions are filtered as test ones are."""
    P, Y = m.cal_p, m.cal_y
    n = len(P)
    nll = m.cal_nll
    out = []
    for r, a in att:
        if n - 1 >= C.MIN_OOD:
            others = np.delete(nll, r)
            pood = (1 + (others >= nll[r]).sum()) / (len(others) + 1)
        else:
            pood = 1.0
        if m.multilabel:
            st = set()
            for yv in (0, 1):
                msk = Y[:, a] == yv
                msk[r] = False
                cal = P[msk, a]
                sc = 1 - cal if yv == 1 else cal
                s = 1 - P[r, a] if yv == 1 else P[r, a]
                pv = (1 + (sc >= s).sum()) / (len(sc) + 1)
                if pv > C.ALPHA:
                    st.add(yv)
            ok = st == {1}
        else:
            Q, keep = m.class_space(P)
            yc = m.to_cspace(Y)
            ac = int(m.to_cspace([a])[0])
            st = set()
            for c in range(Q.shape[1]):
                msk = yc == c
                msk[r] = False
                sc = 1 - Q[msk, c]
                pv = (1 + (sc >= 1 - Q[r, c]).sum()) / (len(sc) + 1)
                if pv > C.ALPHA:
                    st.add(c)
            ok = st == {ac} and a not in m.pooled
        out.append((not ok) or pood <= C.ALPHA_OOD)
    return np.array(out, bool)                                                  # True = abstain


def credibility(m, P, att, loo=False):
    """Transcend-style credibility: conformal p-value of the attributed label (LOO on calibration rows)."""
    if not len(att):
        return np.zeros(0)
    rows = np.array([r for r, _ in att])
    labs = np.array([a for _, a in att])
    if m.multilabel:
        cal_sc = {a: np.sort(1 - m.cal_p[m.cal_y[:, a] == 1, a]) for a in np.unique(labs)}
        s = 1 - P[rows, labs]
        cls, own = labs, (m.cal_y[rows, labs] == 1) if loo else np.zeros(len(rows), bool)
    else:
        Qc, _ = m.class_space(m.cal_p)
        yc = m.to_cspace(m.cal_y)
        Q, _ = m.class_space(P[rows])
        cls = m.to_cspace(labs)
        cal_sc = {c: np.sort(1 - Qc[yc == c, c]) for c in np.unique(cls)}
        s = 1 - Q[np.arange(len(rows)), cls]
        own = (yc[rows] == cls) if loo else np.zeros(len(rows), bool)
    out = np.empty(len(rows))
    for j in range(len(rows)):
        sc = cal_sc[cls[j]]
        ge = len(sc) - np.searchsorted(sc, s[j], side="left") - int(own[j])  # LOO: drop the record's own score
        out[j] = (1 + ge) / (len(sc) - int(own[j]) + 1)
    return out


def pval(wrong, s, ie):
    """Equation (18) p-value of score s (tie-break ie) against wrong calibration scores [n, 2]; None if n < 19."""
    if wrong is None or len(wrong) < C.MIN_WRONG:
        return np.full(len(s), np.nan)
    ws, wi = wrong[:, 0], wrong[:, 1]
    ge = (ws[None, :] > s[:, None]) | ((ws[None, :] == s[:, None]) & (wi[None, :] >= ie[:, None]))
    return (1 + ge.sum(1)) / (len(ws) + 1)


# ------------------------------------------------------------------------------------------------ donor pools
class Donors:
    """Fit-split donor pools and their states for one model."""

    def __init__(self, m, P_fit):
        d = m.d
        self.m = m
        self.fit = np.flatnonzero(d.split == "fit")
        X = d.X
        if d.name == "E1":
            tm = pd.read_csv(os.path.join(DERIVED, "e1", "e1_trace_meta.csv")).set_index("incident_id")
            ids = d.meta.incident_id.to_numpy()[self.fit]
            af = (tm.loc[ids, ["n_clearing_1102", "n_clearing_104", "n_logging_cfg"]].sum(1).to_numpy() == 0)
            self.ok = af
            self.chan = np.array([1 - np.nan_to_num(np.asarray(X[i, 0, -4:])) for i in self.fit]) > 0.5
            self.vol = np.array([e1_volume(np.asarray(X[i]), d.lengths[i]) for i in self.fit])
        else:
            self.ok = np.ones(len(self.fit), bool)
            self.vol = np.log1p(np.abs(np.nan_to_num(np.asarray(X[self.fit], np.float64)))).sum(1)
        self.Y = d.Y[self.fit]
        self.yes = np.asarray(m.yes(P_fit, slice(None))) if m.multilabel else P_fit.argmax(1)
        self._states = {}

    def pool(self, a):
        if self.m.multilabel:
            neg = (self.Y[:, a] == 0) & (self.yes[:, a] == 0)
        elif self.m.d.benign_class >= 0:
            neg = (self.Y == self.m.d.benign_class) & (self.yes == self.m.d.benign_class)
        else:
            neg = (self.Y != a) & (self.yes != a)
        return np.flatnonzero(neg & self.ok)

    def nearest(self, a, vol, chan=None, K=10):
        """Positions (into fit) of the 2K donors closest in volume (E1: same channels first)."""
        p = self.pool(a)
        dist = np.abs(self.vol[p] - vol)
        if chan is not None:
            dist = dist + 1e3 * (self.chan[p] != chan[None, :]).any(1)
        o = p[np.argsort(dist, kind="stable")]
        return o[:K], o[K:2 * K]

    def states(self, pos):
        out = []
        for q in pos:
            q = int(q)
            if q not in self._states:
                self._states[q] = self.m.record_state(int(self.fit[q]))
            out.append(self._states[q])
        return out


def e1_volume(X, L):
    L = max(int(L), 1)
    return float(np.log1p(np.expm1(np.clip(np.nan_to_num(X[:L, :37]), 0, 30)).sum()))


# ------------------------------------------------------------------------------------------------ Tian-Pearl (13)
@torch.no_grad()
def bounds_e1(m, donors, rng, labels, chunk=10):
    """Tian-Pearl terms for every (a, g) of the given labels on all calibration records (E1). y_c' from one
    necessity counterfactual per record with a donor negative for every head (shared by all labels); y_c from
    inserting the group of a random positive calibration record into each record (one positive per chunk)."""
    cal = m.cal_idx
    states = [m.record_state(int(i)) for i in cal]
    P = m.cal_p
    G = m.group_names
    allneg = np.flatnonzero((donors.Y.sum(1) == 0) & (donors.yes.sum(1) == 0) & donors.ok)
    dpos = rng.choice(allneg, size=len(cal), replace=True)
    dsts = donors.states(dpos)
    pcp = np.stack([m.nec_rows(s, G, [dsts[j]])[0] for j, s in enumerate(states)])      # [N, G, C]
    act = {g: np.array([m.group_activity(s["Z"], m.node_of_group[g]) for s in states]) for g in G}
    dact = {g: np.median([m.group_activity(D["Z"], m.node_of_group[g]) for D in donors.states(allneg[:60])]) for g in G}
    out = {}
    for a in labels:
        y = P[:, a] >= m.tau[a]
        ycp = pcp[:, :, a] >= m.tau[a]
        pos = np.flatnonzero(y)
        yc = None
        if len(pos):
            yc = np.zeros((len(cal), len(G)), bool)
            for s0 in range(0, len(cal), chunk):
                blk = list(range(s0, min(s0 + chunk, len(cal))))
                src = states[int(rng.choice(pos))]
                ps, _ = m.suf_rows(src, G, [states[j] for j in blk])
                yc[blk] = (ps[:, a] >= m.tau[a]).reshape(len(G), len(blk)).T
        for gi, g in enumerate(G):
            c = act[g] > dact[g]
            out[(int(a), g)] = tp_terms(y, c, ycp[:, gi], yc[:, gi] if yc is not None else None)
    return out


def tp_terms(y, c, ycp, yc):
    Py, Pycp = y.mean(), ycp.mean()
    Pyc = yc.mean() if yc is not None else Py
    Pcy, Pcpyp = (c & y).mean(), (~c & ~y).mean()
    viol = ycp[~y].mean() if (~y).any() else 0.0
    clip = lambda v: float(min(1.0, max(0.0, v)))                              # noqa: E731 - estimates outside [0, 1]
    pn_lb = clip((Py - Pycp) / Pcy) if Pcy > 0 else 0.0
    pn_ub = clip(((1 - Pycp) - Pcpyp) / Pcy) if Pcy > 0 else 1.0
    ps_lb = clip((Pyc - Py) / Pcpyp) if Pcpyp > 0 else 0.0
    ps_ub = clip((Pyc - Pcy) / Pcpyp) if Pcpyp > 0 else 1.0
    return {"P_y": float(Py), "P_y_cprime": float(Pycp), "P_y_c": float(Pyc), "P_c_y": float(Pcy),
            "P_cprime_yprime": float(Pcpyp), "pn_lb": float(pn_lb), "pn_ub": float(max(pn_ub, pn_lb)),
            "ps_lb": float(ps_lb), "ps_ub": float(max(ps_ub, ps_lb)), "monotonicity_violation": float(viol),
            "n": int(len(y))}


# ------------------------------------------------------------------------------------------------ tabular batch
class Tab:
    """Batched counterfactual rows for E2/E3 (one node vector per record)."""

    def __init__(self, m):
        self.m = m
        n = m.n_nodes
        self.G = m.group_names
        self.gmask = torch.zeros(len(self.G), n, dtype=torch.bool)
        self.dmask = torch.zeros(len(self.G), n, dtype=torch.bool)
        for gi, g in enumerate(self.G):
            self.gmask[gi, m.node_of_group[g]] = True
            self.dmask[gi] = torch.as_tensor(m._desc_mask(m.node_of_group[g]))
        self.act = torch.zeros(n, dtype=torch.bool)
        self.act[m.act_nodes] = True
        self.envs = np.array(m.train_envs)

    def desc_of(self, nodes):
        """Descendant mask of explicit node masks [B, G, n] (union of the groups' descendants, minus the nodes)."""
        out = torch.zeros_like(nodes)
        for gi in range(len(self.G)):
            inside = (nodes & self.gmask[gi]).any(-1)                               # group gi (partly) in the mask
            out |= inside[..., None] & self.dmask[gi]
        return out & ~nodes

    @torch.no_grad()
    def states(self, X, E):
        m = self.m
        Xt, M = m.transform(X)
        Xt, M = torch.from_numpy(Xt), torch.from_numpy(M)
        Z = m.nodes(Xt)
        Mr = m.group_mask(M) if m.mod == "E3" else M
        U = m.abduct(Z, torch.as_tensor(E))
        return Z, U, Mr, torch.as_tensor(E)

    @torch.no_grad()
    def _run(self, Zc, Uc, Ec, upd, Mc, prop=True):
        R = Zc.shape[0]
        Zc = Zc.reshape(R, 1, *Zc.shape[1:]).clone()
        if prop and upd.any():
            Zc = self.m.propagate(Zc, Uc.reshape(R, 1, *Uc.shape[1:]), Ec, upd)
        return self.m.head_rows(Zc, Mc)

    @torch.no_grad()
    def replace(self, Z, U, E, M, gidx, Zd, prop=True, nodes=None):
        """x^cf(g, b_k): rows [B, G, K, C] for groups gidx [B, G] (or explicit node masks) and donors Zd [B, K, n, k]."""
        B, K = Zd.shape[:2]
        gm = self.gmask[gidx] if nodes is None else nodes                         # [B, G, n]
        G = gm.shape[1]
        Zc = torch.where(gm[:, :, None, :, None], Zd[:, None], Z[:, None, None])     # [B, G, K, n, k]
        dm = (self.dmask[gidx] if nodes is None else self.desc_of(nodes))[:, :, None, :].expand(B, G, K, -1)
        Uc = U[:, None, None].expand(B, G, K, *U.shape[1:])
        Ec = E[:, None, None].expand(B, G, K)
        Mc = M[:, None, None].expand(B, G, K, *M.shape[1:])
        R = B * G * K
        p = self._run(Zc.reshape(R, *Z.shape[1:]), Uc.reshape(R, *U.shape[1:]), Ec.reshape(R), dm.reshape(R, -1),
                      Mc.reshape(R, *M.shape[1:]), prop)
        return p.reshape(B, G, K, -1)

    @torch.no_grad()
    def insert(self, Z, gidx, Zs, Us, Es, Ms, prop=True, nodes=None):
        """z_k^cf(g, x_g): the record's group values inserted into donors z_k: rows [B, G, K, C]."""
        B, K = Zs.shape[:2]
        gm = self.gmask[gidx] if nodes is None else nodes
        G = gm.shape[1]
        Zc = torch.where(gm[:, :, None, :, None], Z[:, None, None], Zs[:, None])
        dm = (self.dmask[gidx] if nodes is None else self.desc_of(nodes))[:, :, None, :].expand(B, G, K, -1)
        Uc = Us[:, None].expand(B, G, K, *Us.shape[2:])
        Ec = Es[:, None].expand(B, G, K)
        Mc = Ms[:, None].expand(B, G, K, *Ms.shape[2:])
        R = B * G * K
        p = self._run(Zc.reshape(R, *Z.shape[1:]), Uc.reshape(R, *Us.shape[2:]), Ec.reshape(R), dm.reshape(R, -1),
                      Mc.reshape(R, *Ms.shape[2:]), prop)
        return p.reshape(B, G, K, -1)

    @torch.no_grad()
    def invariance(self, Z, U, E, M, gidx, K, rng, drop_rate=0.1, nodes=None):
        B = Z.shape[0]
        gm = self.gmask[gidx] if nodes is None else nodes
        G = gm.shape[1]
        upd = (self.act[None, None, :] & ~gm)[:, :, None, :].expand(B, G, K, -1)
        e_alt = np.empty((B, G, K), int)
        for b in range(B):
            choices = self.envs[self.envs != int(E[b])]
            e_alt[b] = rng.choice(choices if len(choices) else self.envs, size=(G, K))
        Zc = Z[:, None, None].expand(B, G, K, *Z.shape[1:]).clone()
        Uc = U[:, None, None].expand(B, G, K, *U.shape[1:])
        Mc = M[:, None, None].expand(B, G, K, *M.shape[1:]).clone()
        R = B * G * K
        Zr = Zc.reshape(R, 1, *Z.shape[1:])
        Zr = self.m.propagate(Zr, Uc.reshape(R, 1, *U.shape[1:]), torch.as_tensor(e_alt.reshape(R)), upd.reshape(R, -1))
        drop = torch.as_tensor(rng.random((R, self.m.n_nodes)) < drop_rate) & upd.reshape(R, -1)
        Zr[:, 0][drop] = 0.0
        Mr = Mc.reshape(R, *M.shape[1:])
        Mr[drop] = 1.0
        return self.m.head_rows(Zr, Mr).reshape(B, G, K, -1)


def yes_arr(m, p, a):
    """p [..., C], a broadcastable label index -> bool."""
    if m.multilabel:
        return np.take_along_axis(p, a[..., None], -1)[..., 0] >= m.tau[a]
    return p.argmax(-1) == a


def verify_tab(m, tabk, X, E, P, att, donors, rng, K=10, bounds=None, chunk=256, comparators=True):
    """Batched verification of attributions att (row, label) of records X (raw) with probabilities P."""
    t0 = time.time()
    rows = np.array([r for r, _ in att], int)
    labs = np.array([a for _, a in att], int)
    G = len(tabk.G)
    vol = np.log1p(np.abs(np.nan_to_num(np.asarray(X, np.float64)))).sum(1)
    # donor states of the whole fit split (cached once per model)
    if not hasattr(donors, "tab_states"):
        Xf = np.asarray(donors.m.d.X[donors.fit])
        donors.tab_states = tabk.states(Xf, donors.m.d.env[donors.fit])
    Zf, Uf, Mf, Ef = donors.tab_states
    res = {k: [] for k in ("IE_all", "cited", "PN", "PS", "Inv", "PN_raw", "PS_raw", "bounds_used", "s_a", "IE_best",
                           "g_best", "occ_cited", "s_mask", "occ_best", "s_union", "PN_union", "PS_union", "Inv_union",
                           "IE_union")}
    pools = {}
    for s in range(0, len(att), chunk):
        r_ = rows[s:s + chunk]
        a_ = labs[s:s + chunk]
        B = len(r_)
        Z, U, M, Eb = tabk.states(np.asarray(X[r_]), E[r_])
        dI, dS = [], []
        for j in range(B):
            if a_[j] not in pools:
                pools[a_[j]] = donors.pool(a_[j])
            p_ = pools[a_[j]]
            o = p_[np.argsort(np.abs(donors.vol[p_] - vol[r_[j]]), kind="stable")]
            if len(o) < 2 * K:                                                    # small pools: sample with replacement
                o = np.r_[o, rng.choice(p_, size=2 * K - len(o))]
            dI.append(o[:K])
            dS.append(o[K:2 * K])
        dI, dS = np.array(dI), np.array(dS)
        Zd = Zf[torch.as_tensor(dI)]
        pa = P[r_, a_]
        allg = torch.arange(G)[None, :].expand(B, G)
        pie = tabk.replace(Z, U, Eb, M, allg, Zd)                          # [B, G, K, C]
        ie = pa[:, None] - pie[np.arange(B), :, :, a_].mean(-1) if not m.multilabel else \
            pa[:, None] - np.take_along_axis(pie, a_[:, None, None, None], -1)[..., 0].mean(-1)
        cited = np.argsort(-ie, 1, kind="stable")[:, :C.TOP_G]
        ct = torch.as_tensor(cited)
        pn = tabk.replace(Z, U, Eb, M, ct, Zd)
        ps = tabk.insert(Z, ct, Zf[torch.as_tensor(dS)], Uf[torch.as_tensor(dS)], Ef[torch.as_tensor(dS)],
                         Mf[torch.as_tensor(dS)])
        pi = tabk.invariance(Z, U, Eb, M, ct, K, rng)
        A = a_[:, None, None]
        PN = 1 - yes_arr(m, pn, A).mean(-1)
        PS = yes_arr(m, ps, A).mean(-1)
        INV = yes_arr(m, pi, A).mean(-1)
        PNr, PSr = PN.copy(), PS.copy()
        used = np.zeros_like(PN, bool)
        if bounds:
            for j in range(B):
                for q in range(C.TOP_G):
                    bd = bounds.get((int(a_[j]), tabk.G[cited[j, q]]))
                    if not bd:
                        continue
                    if bd["monotonicity_violation"] > C.TP_MAX_VIOL or not (bd["pn_lb"] <= PN[j, q] <= bd["pn_ub"]):
                        PN[j, q], used[j, q] = bd["pn_lb"], True
                    if bd["monotonicity_violation"] > C.TP_MAX_VIOL or not (bd["ps_lb"] <= PS[j, q] <= bd["ps_ub"]):
                        PS[j, q], used[j, q] = bd["ps_lb"], True
        sg = np.minimum(np.minimum(PN, PS), INV)
        iec = np.take_along_axis(ie, cited, 1)
        best = np.lexsort((iec, sg), axis=1)[:, -1]                                # max s, ties by IE (D2)
        res["IE_all"].append(ie)
        res["cited"].append(cited)
        for k, v in (("PN", PN), ("PS", PS), ("Inv", INV), ("PN_raw", PNr), ("PS_raw", PSr), ("bounds_used", used)):
            res[k].append(v)
        res["s_a"].append(sg[np.arange(B), best])
        res["IE_best"].append(iec[np.arange(B), best])
        res["g_best"].append(cited[np.arange(B), best])
        un = tabk.gmask[ct].any(1, keepdim=True)                                    # [B, 1, n] cited set as one cause
        pnu = tabk.replace(Z, U, Eb, M, None, Zd, nodes=un)
        psu = tabk.insert(Z, None, Zf[torch.as_tensor(dS)], Uf[torch.as_tensor(dS)], Ef[torch.as_tensor(dS)],
                          Mf[torch.as_tensor(dS)], nodes=un)
        piu = tabk.invariance(Z, U, Eb, M, None, K, rng, nodes=un)
        A1 = a_[:, None, None]
        su = np.minimum(np.minimum(1 - yes_arr(m, pnu, A1).mean(-1), yes_arr(m, psu, A1).mean(-1)),
                        yes_arr(m, piu, A1).mean(-1))[:, 0]
        res["s_union"].append(su)
        res["PN_union"].append(1 - yes_arr(m, pnu, A1).mean(-1)[:, 0])
        res["PS_union"].append(yes_arr(m, psu, A1).mean(-1)[:, 0])
        res["Inv_union"].append(yes_arr(m, piu, A1).mean(-1)[:, 0])
        res["IE_union"].append(pa - (np.take_along_axis(pnu, a_[:, None, None, None], -1)[..., 0].mean(-1)[:, 0]
                                     if m.multilabel else pnu[np.arange(B), 0, :, a_].mean(-1)))
        if comparators:                                                             # CoShaRE-style mask, no SCM
            pocc = tabk.replace(Z, U, Eb, M, allg, Zd, prop=False)
            occ = pa[:, None] - np.take_along_axis(pocc, a_[:, None, None, None], -1)[..., 0].mean(-1) if m.multilabel \
                else pa[:, None] - pocc[np.arange(B), :, :, a_].mean(-1)
            oc = np.argsort(-occ, 1, kind="stable")[:, :C.TOP_G]
            nodes = tabk.gmask[torch.as_tensor(oc)].any(1, keepdim=True)            # [B, 1, n] union mask
            pm = tabk.insert(Z, None, Zf[torch.as_tensor(dS)], Uf[torch.as_tensor(dS)], Ef[torch.as_tensor(dS)],
                             Mf[torch.as_tensor(dS)], prop=False, nodes=nodes)                 # no SCM: no propagation
            res["s_mask"].append(yes_arr(m, pm, A[:, :1]).mean(-1)[:, 0])
            res["occ_cited"].append(oc)
            res["occ_best"].append(np.take_along_axis(occ, oc, 1).sum(1))
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in res.items()}
    out["seconds"] = time.time() - t0
    return out


@torch.no_grad()
def bounds_tab(m, tabk, donors, rng, labels, n_max=1000):
    """Tian-Pearl terms for every (a, g) of the given labels on (a sample of) calibration records (E2/E3)."""
    cal = m.cal_idx
    sel = np.arange(len(cal)) if len(cal) <= n_max else np.sort(rng.choice(len(cal), n_max, replace=False))
    X = np.asarray(m.d.X[cal[sel]])
    Z, U, M, E = tabk.states(X, m.d.env[cal[sel]])
    P = m.cal_p[sel]
    Zf, Uf, Mf, Ef = donors.tab_states if hasattr(donors, "tab_states") else tabk.states(np.asarray(m.d.X[donors.fit]), m.d.env[donors.fit])
    donors.tab_states = (Zf, Uf, Mf, Ef)
    G = len(tabk.G)
    out = {}
    B = len(sel)
    allg = torch.arange(G)[None, :].expand(B, G)
    for a in labels:
        pool = donors.pool(a)
        y = (P.argmax(1) == a) if not m.multilabel else P[:, a] >= m.tau[a]
        if not len(pool) or y.sum() == 0:
            continue
        dq = torch.as_tensor(rng.choice(pool, size=(B, 1)))
        pn = tabk.replace(Z, U, E, M, allg, Zf[dq])[:, :, 0]            # [B, G, C]
        ycp = (pn.argmax(-1) == a) if not m.multilabel else pn[..., a] >= m.tau[a]
        posr = np.flatnonzero(y)
        src = torch.as_tensor(rng.choice(posr, size=B))
        # insert the group of a positive record (src) into every record: record = donor slot
        ps = tabk.insert(Z[src], allg, Z[:, None], U[:, None], E[:, None], M[:, None])[:, :, 0]
        yc = (ps.argmax(-1) == a) if not m.multilabel else ps[..., a] >= m.tau[a]
        for gi, g in enumerate(tabk.G):
            act = Z[:, gi].abs().mean(-1).numpy() if m.mod == "E3" else Z[:, m.node_of_group[g]].abs().mean((1, 2)).numpy()
            dact = Zf[torch.as_tensor(pool[:200])]
            dact = dact[:, gi].abs().mean(-1).numpy() if m.mod == "E3" else dact[:, m.node_of_group[g]].abs().mean((1, 2)).numpy()
            c = act > np.median(dact)
            out[(int(a), g)] = tp_terms(y, c, ycp[:, gi], yc[:, gi])
    return out


# ------------------------------------------------------------------------------------------------ E1 per record
def verify_e1(m, X, L, E, P, att, donors, rng, K=10, keep_cf=False, comparators=True, log=None, ckpt=None):
    """E1 verification record by record (one record state per record, shared by its attributions).
    ckpt (optional, S5 resumable chunks): results and the generator state are saved after every record, and a later
    call with the same ckpt skips the finished records, so the resumed run equals an uninterrupted one."""
    t0 = time.time()
    out, done_r, prev = [], set(), 0.0
    if ckpt is not None and os.path.exists(ckpt):
        with open(ckpt, "rb") as fh:
            sv = pickle.load(fh)
        out, done_r, prev = sv["out"], set(sv["done"]), sv["seconds"]
        rng.bit_generator.state = sv["rng"]
        if log:
            log(f"E1 verify resumed: {len(done_r)} records done earlier ({prev:.0f}s)")
    by_rec = {}
    for q, (r, a) in enumerate(att):
        by_rec.setdefault(r, []).append((q, a))
    for n_done, (r, lst) in enumerate(by_rec.items()):
        if r in done_r:
            continue
        st = m.record_state(int(r), X, L, env=int(E[r]))
        chan = (1 - np.nan_to_num(np.asarray(X[r, 0, -4:]))) > 0.5
        vol = e1_volume(np.asarray(X[r]), L[r])
        for q, a in lst:
            dI, dS = donors.nearest(a, vol, chan, K)
            if len(dI) < K or len(dS) < K:
                out.append((q, None))
                continue
            sI, sS = donors.states(dI), donors.states(dS)
            v = m.verify(st, P[r], a, sI, sI, sS, rng, K=K, keep_cf=keep_cf, union=True)
            if comparators:
                pocc, _ = m.nec_rows(st, m.group_names, sI, prop=False)
                occ = P[r, a] - pocc[:, a].reshape(len(m.group_names), K).mean(1)
                oc = np.argsort(-occ, kind="stable")[:C.TOP_G]
                nodes = sorted(set(j for g in oc for j in m.node_of_group[m.group_names[g]]))
                pm, _ = m.suf_rows(st, None, sS, prop=False, node_sets=[nodes])
                v["s_mask"] = float((pm[:, a] >= m.tau[a]).mean())
                v["occ_cited"] = [m.group_names[g] for g in oc]
                v["occ_best"] = float(occ[oc].sum())
            out.append((q, v))
        if ckpt is not None:
            done_r.add(r)
            with open(ckpt + ".tmp", "wb") as fh:
                pickle.dump({"out": out, "done": sorted(done_r), "rng": rng.bit_generator.state,
                             "seconds": prev + time.time() - t0}, fh)
            os.replace(ckpt + ".tmp", ckpt)
        if log and n_done % 50 == 0:
            log(f"E1 verify {n_done}/{len(by_rec)} records {time.time() - t0:.0f}s")
    out.sort(key=lambda t: t[0])
    return [v for _, v in out], prev + time.time() - t0
