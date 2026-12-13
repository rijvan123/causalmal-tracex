# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Conformal coverage analysis (P4) from stored probabilities: Mondrian split-conformal sets (equation (16)) with
families of fewer than 9 calibration records pooled (D4), coverage against nominal 1 - alpha, set size, within-period
check on two group-aware halves of the calibration split (swapped), shortfall per test period and d_TV between the
calibration and period score distributions (equation (17))."""
import numpy as np

MIN_CLASS = 9


def class_space(P, pooled):
    keep = np.setdiff1d(np.arange(P.shape[1]), pooled)
    Q = P[:, keep]
    if len(pooled):
        Q = np.column_stack([Q, P[:, pooled].sum(1)])
    return Q, keep


def to_cspace(y, keep):
    pos = {int(c): i for i, c in enumerate(keep)}
    return np.array([pos.get(int(v), len(keep)) for v in np.atleast_1d(y)])


def sets_multiclass(Pc, yc, P, alpha):
    """Conformal sets (bool [N, C']) and the class-space truth mapping for test rows."""
    pooled = np.flatnonzero(np.bincount(yc, minlength=Pc.shape[1]) < MIN_CLASS)
    Qc, keep = class_space(Pc, pooled)
    ycs = to_cspace(yc, keep)
    Q, _ = class_space(P, pooled)
    S = np.zeros(Q.shape, bool)
    for c in range(Q.shape[1]):
        sc = np.sort(1 - Qc[ycs == c, c])
        pv = (1 + len(sc) - np.searchsorted(sc, 1 - Q[:, c], side="left")) / (len(sc) + 1)
        S[:, c] = pv > alpha
    return S, keep, Q, Qc, ycs


def coverage_multiclass(Pc, yc, P, y, alpha):
    S, keep, Q, Qc, ycs = sets_multiclass(Pc, yc, P, alpha)
    yt = to_cspace(y, keep)
    cov = S[np.arange(len(y)), yt]
    return cov, S.sum(1), (1 - Q[np.arange(len(y)), yt]), (1 - Qc[np.arange(len(yc)), ycs])


def coverage_multilabel(Pc, Yc, P, Y, alpha):
    """Binary Mondrian sets per label; coverage over (record, label) pairs; set size per pair (0-2)."""
    cov = np.zeros(Y.shape, bool)
    size = np.zeros(Y.shape, int)
    sc_t = np.zeros(Y.shape)
    sc_c = np.zeros(Yc.shape)
    for a in range(Y.shape[1]):
        for yv in (0, 1):
            cal = Pc[Yc[:, a] == yv, a]
            sc = np.sort(1 - cal if yv == 1 else cal)
            s = 1 - P[:, a] if yv == 1 else P[:, a]
            pv = (1 + len(sc) - np.searchsorted(sc, s, side="left")) / (len(sc) + 1)
            inset = pv > alpha
            size[:, a] += inset
            cov[:, a] |= inset & (Y[:, a] == yv)
        sc_t[:, a] = np.where(Y[:, a] == 1, 1 - P[:, a], P[:, a])
        sc_c[:, a] = np.where(Yc[:, a] == 1, 1 - Pc[:, a], Pc[:, a])
    return cov, size, sc_t, sc_c


def d_tv(a, b, bins=20):
    """Total-variation distance between two score samples on [0, 1] (histograms with 20 bins)."""
    ha, _ = np.histogram(np.clip(a, 0, 1), bins=bins, range=(0, 1))
    hb, _ = np.histogram(np.clip(b, 0, 1), bins=bins, range=(0, 1))
    if ha.sum() == 0 or hb.sum() == 0:
        return np.nan
    return 0.5 * np.abs(ha / ha.sum() - hb / hb.sum()).sum()


def group_halves(groups, seed):
    g = np.unique(groups.astype(str))
    rng = np.random.default_rng(seed)
    rng.shuffle(g)
    A = set(g[: len(g) // 2])
    return np.array([x in A for x in groups.astype(str)])
