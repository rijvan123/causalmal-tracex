# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Vectorised attribution metrics under a group-aware (cluster) bootstrap with seed averaging (S5).

W [R, n] holds resample counts per record (row 0 of a bootstrap matrix can be all ones = point estimate). Every
metric is computed for all R resamples at once from weighted confusion counts or weighted ranks:
macro-F1 (classes / labels present in the evaluated set), weighted F1, accuracy, MCC, macro ROC-AUC, macro PR-AUC,
macro TPR at FPR = 1% and 0.1% (one-vs-rest), ECE (15 bins) and top-3 accuracy (multi-class).
Statistics: Clopper-Pearson, exact Wilcoxon signed-rank with rank-biserial r, exact McNemar, Holm, DeLong."""
import numpy as np
from scipy import stats


def boot_weights(groups, R, seed, include_point=True):
    """[R(+1), n] cluster-bootstrap counts (resampling whole groups); first row = ones if include_point."""
    rng = np.random.default_rng(seed)
    g, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    G = len(g)
    cnt = np.zeros((R, G), np.float32)
    for r in range(R):
        np.add.at(cnt[r], rng.integers(0, G, G), 1.0)
    W = cnt[:, inv]
    if include_point:
        W = np.vstack([np.ones((1, len(inv)), np.float32), W])
    return W


def _f1_from_counts(tp, pred, true, present):
    den = pred + true
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    f1 = np.where(present[None, :] & (true > 0), f1, np.nan)
    return f1


def multiclass_counts(W, y, yhat, C):
    Ty = np.eye(C, dtype=np.float32)[y]
    Tp = np.eye(C, dtype=np.float32)[yhat]
    return W @ (Ty * Tp), W @ Tp, W @ Ty


def macro_f1_mc(W, y, yhat, C, classes=None):
    tp, pred, true = multiclass_counts(W, y, yhat, C)
    present = np.zeros(C, bool)
    present[np.unique(y) if classes is None else classes] = True
    f1 = _f1_from_counts(tp, pred, true, present)
    return np.nanmean(f1, 1), f1


def macro_f1_ml(W, Y, Yhat):
    tp, pred, true = W @ (Y * Yhat).astype(np.float32), W @ Yhat.astype(np.float32), W @ Y.astype(np.float32)
    present = Y.sum(0) > 0
    f1 = _f1_from_counts(tp, pred, true, present)
    return np.nanmean(f1, 1), f1


def weighted_f1_mc(W, y, yhat, C):
    tp, pred, true = multiclass_counts(W, y, yhat, C)
    den = pred + true
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return (f1 * true).sum(1) / np.maximum(true.sum(1), 1e-12)


def accuracy_mc(W, y, yhat):
    return (W @ (y == yhat).astype(np.float32)) / W.sum(1)


def mcc_mc(W, y, yhat, C):
    cm = (W @ np.eye(C * C, dtype=np.float32)[y * C + yhat]).reshape(-1, C, C)
    t, p = cm.sum(2), cm.sum(1)
    c, s = np.trace(cm, axis1=1, axis2=2), cm.sum((1, 2))
    num = c * s - (t * p).sum(1)
    den = np.sqrt((s ** 2 - (p * p).sum(1)) * (s ** 2 - (t * t).sum(1)))
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0)


def mcc_ml(W, Y, Yhat):
    Y, Yh = Y.astype(np.float32), Yhat.astype(np.float32)
    tp, fp = W @ (Y * Yh), W @ ((1 - Y) * Yh)
    fn, tn = W @ (Y * (1 - Yh)), W @ ((1 - Y) * (1 - Yh))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    m = np.where(den > 0, (tp * tn - fp * fn) / np.maximum(den, 1e-12), 0.0)
    m = np.where((Y.sum(0) > 0)[None, :], m, np.nan)
    return np.nanmean(m, 1)


def rank_metrics_binary(W, y, s, fprs=(0.01, 0.001), chunk=200):
    """Weighted ROC-AUC, average precision and TPR at the given FPRs for all resamples. y in {0,1}."""
    o = np.argsort(-s, kind="stable")
    ys, ss = y[o].astype(np.float32), s[o]
    # tie blocks: identical scores share one threshold; after sorting, a block is contiguous, so the cumulative
    # counts at each block's last position equal the cumulative sums of the per-block counts
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
    out = {"auc": [], "ap": []}
    for f in fprs:
        out[f"tpr@{f}"] = []
    for s0 in range(0, W.shape[0], chunk):
        Wc = W[s0:s0 + chunk][:, o]
        # weights are integer counts, so float32 cumulative sums are exact (< 2**24)
        tp = np.cumsum(Wc * ys, 1)[:, ends]
        fp = np.cumsum(Wc * (1 - ys), 1)[:, ends]
        TP, FP = tp[:, -1:], fp[:, -1:]
        tpr, fpr = tp / np.maximum(TP, 1e-12), fp / np.maximum(FP, 1e-12)
        tpr0 = np.hstack([np.zeros((len(Wc), 1)), tpr])
        fpr0 = np.hstack([np.zeros((len(Wc), 1)), fpr])
        auc = (np.diff(fpr0, axis=1) * (tpr0[:, 1:] + tpr0[:, :-1]) / 2).sum(1)
        prec = tp / np.maximum(tp + fp, 1e-12)
        ap = (np.diff(tpr0, axis=1) * prec).sum(1)
        ok = (TP[:, 0] > 0) & (FP[:, 0] > 0)
        out["auc"].append(np.where(ok, auc, np.nan))
        out["ap"].append(np.where(TP[:, 0] > 0, ap, np.nan))
        for f in fprs:
            t = np.where(fpr <= f + 1e-12, tpr, 0.0).max(1)
            out[f"tpr@{f}"].append(np.where(ok, t, np.nan))
    return {k: np.concatenate(v) for k, v in out.items()}


def macro_rank(W, Ybin, S, labels=None):
    """Macro average over labels (columns) of the binary rank metrics; labels with positives and negatives."""
    cols = [a for a in (range(Ybin.shape[1]) if labels is None else labels) if 0 < Ybin[:, a].sum() < len(Ybin)]
    acc = {}
    for a in cols:
        r = rank_metrics_binary(W, Ybin[:, a], S[:, a])
        for k, v in r.items():
            acc.setdefault(k, []).append(v)
    return {k: np.nanmean(np.vstack(v), 0) for k, v in acc.items()}


def ece(W, conf, correct, bins=15):
    b = np.minimum((conf * bins).astype(int), bins - 1)
    B = np.eye(bins, dtype=np.float32)[b]
    n = W @ B
    acc = (W @ (B * correct[:, None].astype(np.float32))) / np.maximum(n, 1e-12)
    cf = (W @ (B * conf[:, None].astype(np.float32))) / np.maximum(n, 1e-12)
    return (n * np.abs(acc - cf)).sum(1) / np.maximum(n.sum(1), 1e-12)


def all_metrics(W, mod, Y, P, tau=None, C=None, R_rank=200):
    """Dictionary metric -> [R] for one model on one evaluated set. Rank metrics (ROC-AUC, PR-AUC, TPR at fixed
    FPR) use the first R_rank + 1 rows of W (their CIs from 200 resamples); the other rows are NaN."""
    out = {}
    Wr = W[:R_rank + 1]

    def pad(v):
        if v is None:
            return None
        return np.r_[v, np.full(len(W) - len(v), np.nan)]
    if mod == "E1":
        Yhat = (P >= (0.5 if tau is None else tau)[None, :] if tau is not None else P >= 0.5).astype(np.int8)
        out["macro_f1"], _ = macro_f1_ml(W, Y, Yhat)
        out["mcc"] = mcc_ml(W, Y, Yhat)
        r = macro_rank(Wr, Y, P)
        out.update({"roc_auc": pad(r.get("auc")), "pr_auc": pad(r.get("ap")), "tpr_fpr1": pad(r.get("tpr@0.01")),
                    "tpr_fpr01": pad(r.get("tpr@0.001"))})
        conf = P.ravel()
        out["ece"] = ece(np.repeat(W, P.shape[1], axis=1), conf, Y.ravel() == 1)
        out["far"] = 1 - (W @ (Y * Yhat).sum(1).astype(np.float32)) / np.maximum(W @ Yhat.sum(1).astype(np.float32), 1e-12)
    else:
        yhat = P.argmax(1)
        C = C or P.shape[1]
        out["macro_f1"], _ = macro_f1_mc(W, Y, yhat, C)
        out["weighted_f1"] = weighted_f1_mc(W, Y, yhat, C)
        out["accuracy"] = accuracy_mc(W, Y, yhat)
        out["mcc"] = mcc_mc(W, Y, yhat, C)
        Ybin = np.eye(C, dtype=np.int8)[Y]
        r = macro_rank(Wr, Ybin, P, labels=np.unique(Y))
        out.update({"roc_auc": pad(r.get("auc")), "pr_auc": pad(r.get("ap")), "tpr_fpr1": pad(r.get("tpr@0.01")),
                    "tpr_fpr01": pad(r.get("tpr@0.001"))})
        out["ece"] = ece(W, P.max(1), yhat == Y)
        top3 = (np.argsort(-P, 1)[:, :3] == Y[:, None]).any(1)
        out["top3"] = (W @ top3.astype(np.float32)) / W.sum(1)
    return out


# ------------------------------------------------------------------------------------------- statistics
def ci(x, level=0.95):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    return float(np.quantile(x, (1 - level) / 2)), float(np.quantile(x, 1 - (1 - level) / 2))


def boot_p_greater(diff):
    """One-sided bootstrap p-value for H1: diff > 0 (diff = resampled differences)."""
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    return float((1 + (d <= 0).sum()) / (len(d) + 1)) if len(d) else np.nan


def boot_p_two(diff):
    d = np.asarray(diff, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (len(d) + 1), (1 + (d >= 0).sum()) / (len(d) + 1))))


def clopper_pearson(k, n, level=0.95, side="two"):
    if n == 0:
        return np.nan, np.nan
    a = 1 - level
    if side == "two":
        lo = stats.beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
        hi = stats.beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    elif side == "upper":                                                        # one-sided upper bound
        lo, hi = 0.0, (stats.beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0)
    else:
        lo, hi = (stats.beta.ppf(a, k, n - k + 1) if k > 0 else 0.0), 1.0
    return float(lo), float(hi)


def wilcoxon(x, y):
    """Exact two-sided Wilcoxon signed-rank test on paired values; effect size = matched-pairs rank-biserial r."""
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[np.isfinite(d) & (d != 0)]
    if len(d) == 0:
        return {"n": 0, "W": np.nan, "p": 1.0, "r_rb": 0.0}
    res = stats.wilcoxon(d, method="exact" if len(d) <= 50 else "auto")
    rk = stats.rankdata(np.abs(d))
    rpos, rneg = rk[d > 0].sum(), rk[d < 0].sum()
    return {"n": int(len(d)), "W": float(res.statistic), "p": float(res.pvalue), "r_rb": float((rpos - rneg) / rk.sum())}


def mcnemar(a, b):
    """Exact McNemar test on paired binary outcomes (a, b); returns b01, b10, p (two-sided binomial)."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    p = float(stats.binomtest(min(n01, n10), n, 0.5).pvalue) if n else 1.0
    return {"a_only": n10, "b_only": n01, "p": p, "odds_ratio": (n10 + 0.5) / (n01 + 0.5)}


def holm(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (m - k) * p[i]))
        adj[i] = run
    return adj


def delong(y, s1, s2=None):
    """Paired DeLong test (two correlated AUCs) or the DeLong CI of one AUC; returns dict."""
    y = np.asarray(y).astype(bool)

    def comps(s):
        pos, neg = s[y], s[~y]
        m, n = len(pos), len(neg)
        allv = np.r_[pos, neg]
        r = stats.rankdata(allv)
        rp, rn = stats.rankdata(pos), stats.rankdata(neg)
        auc = (r[:m].sum() - m * (m + 1) / 2) / (m * n)
        v10 = (r[:m] - rp) / n
        v01 = 1 - (r[m:] - rn) / m
        return auc, v10, v01
    a1, v10a, v01a = comps(np.asarray(s1, float))
    m, n = y.sum(), (~y).sum()
    if s2 is None:
        var = np.var(v10a, ddof=1) / m + np.var(v01a, ddof=1) / n
        se = np.sqrt(var)
        return {"auc": a1, "lo": a1 - 1.96 * se, "hi": a1 + 1.96 * se, "se": se}
    a2, v10b, v01b = comps(np.asarray(s2, float))
    s10 = np.cov(np.vstack([v10a, v10b]))
    s01 = np.cov(np.vstack([v01a, v01b]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (a1 - a2) / np.sqrt(max(var, 1e-18))
    return {"auc1": a1, "auc2": a2, "diff": a1 - a2, "z": z, "p": float(2 * stats.norm.sf(abs(z)))}
