# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5 verification analysis (P4, P5, Figs. 8c-d and 9d, Table 3 verification columns). Every value is 'measured'.

Counts per test period and seed: attributions, abstentions (gate), passed attributions, wrong / correct among them,
verified, verified-and-wrong. FVR = verified wrong / verified (Clopper-Pearson 95%), FPR_v = verified wrong / wrong
passed, TPR_v = verified correct / correct passed, pi_w = wrong passed / passed, recall condition
TPR_v >= pi_w (1 - phi) / (1 - pi_w) (Supplementary Equation (S13)). Methods: gate (locked design), gate off (C- from
all wrong calibration attributions, no abstention), cited set as one cause (union; with and without gate), CoShaRE-
style mask and Transcend-style credibility (comparators, no abstention). P5 decisions are taken per seed (the seeds
share records, so pooled counts are not independent); falsified in a period if the lower CP bound exceeds 0.05."""
import os

import numpy as np
import pandas as pd

from causalmal_tracex.models import cmt as C
from causalmal_tracex.s5 import conformal as CF
from causalmal_tracex.s5 import metrics as MT
from causalmal_tracex.s5 import verify as V
from causalmal_tracex.s5.common import RES, SEEDS, WORK, say
from causalmal_tracex.s5.datasets import PERIODS, load, periods, splits
from causalmal_tracex.s5.train import load_model, pdir

PHI = 0.05
METHODS = {"gate": ("verified_gate", True), "gate off": ("verified_off", False),
           "union, gate": ("verified_union_gate", True), "union, gate off": ("verified_union_off", False),
           "CoShaRE-style mask": ("verified_mask", False), "Transcend-style credibility": ("verified_transcend", False)}


def vdir_res(*p):
    q = os.path.join(RES, "verification", *p)
    os.makedirs(q, exist_ok=True)
    return q


def load_ver(mod, variant="cmt", K=10, seeds=SEEDS):
    fr = []
    for s in seeds:
        f = os.path.join(WORK, "verify", mod, f"{variant}_K{K}_s{s}.csv.gz")
        if os.path.exists(f):
            fr.append(pd.read_csv(f, low_memory=False))
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def counts(df, vcol, gated):
    n_att = len(df)
    ab = df.abstain.to_numpy(bool) if gated else np.zeros(n_att, bool)
    ps = df[~ab]
    cor = ps.correct.to_numpy(bool)
    ver = ps[vcol].fillna(False).to_numpy(bool)
    n_pass, n_w, n_c = len(ps), int((~cor).sum()), int(cor.sum())
    n_v, n_vw, n_vc = int(ver.sum()), int((ver & ~cor).sum()), int((ver & cor).sum())
    lo, hi = MT.clopper_pearson(n_vw, n_v)
    pi_w = n_w / n_pass if n_pass else np.nan
    tpr = n_vc / n_c if n_c else np.nan
    need = pi_w * (1 - PHI) / (1 - pi_w) if (pi_w == pi_w and pi_w < 1) else np.inf
    return {"n_attributions": n_att, "n_abstained": int(ab.sum()), "abstention_rate": ab.mean() if n_att else np.nan,
            "n_passed": n_pass, "n_wrong_passed": n_w, "n_correct_passed": n_c, "n_verified": n_v,
            "n_verified_wrong": n_vw, "FVR": n_vw / n_v if n_v else np.nan, "FVR_lo": lo, "FVR_hi": hi,
            "verification_precision": n_vc / n_v if n_v else np.nan,
            "FPR_v": n_vw / n_w if n_w else np.nan, "TPR_v": tpr, "pi_w": pi_w,
            "FAR_passed": pi_w, "TPR_v_needed": need, "recall_condition_met": bool(tpr == tpr and tpr >= need),
            "P5_falsified": bool(n_v and lo > PHI), "P5_supported": bool(n_v and n_vw / n_v <= PHI)}


def p5_table(mod, variant="cmt", K=10):
    df = load_ver(mod, variant, K)
    if not len(df):
        return pd.DataFrame()
    te = df[df.split == "test"]
    rows = []
    for s, g in te.groupby("seed"):
        for per in ["all periods"] + PERIODS[mod]:
            gp = g if per == "all periods" else g[g.period.astype(str) == per]
            for name, (col, gated) in METHODS.items():
                rows.append({"modality": mod, "variant": variant, "K": K, "seed": s, "period": per, "method": name,
                             **counts(gp, col, gated), "source": "measured"})
    return pd.DataFrame(rows)


def p5_summary(t):
    """Per modality, period and method: median over seeds and the number of seeds falsifying / supporting P5."""
    out = []
    for (mod, per, mth), g in t.groupby(["modality", "period", "method"], sort=False):
        out.append({"modality": mod, "period": per, "method": mth, "seeds": len(g),
                    "attributions_median": g.n_attributions.median(), "abstention_rate_median": g.abstention_rate.median(),
                    "verified_median": g.n_verified.median(), "FVR_median": g.FVR.median(),
                    "FVR_lo_min": g.FVR_lo.min(), "FVR_hi_max": g.FVR_hi.max(), "FPR_v_median": g.FPR_v.median(),
                    "TPR_v_median": g.TPR_v.median(), "pi_w_median": g.pi_w.median(),
                    "TPR_v_needed_median": g.TPR_v_needed.median(), "seeds_recall_condition_met": int(g.recall_condition_met.sum()),
                    "seeds_with_verified": int((g.n_verified > 0).sum()), "seeds_P5_falsified": int(g.P5_falsified.sum()),
                    "seeds_P5_supported": int(g.P5_supported.sum()), "source": "measured"})
    return pd.DataFrame(out)


# ------------------------------------------------------------------------------------------------- P4 coverage
def p4_table(mod, alpha=0.10):
    d = load(mod)
    S = splits(d)
    per = periods(d)
    rows = []
    for s in SEEDS:
        f = os.path.join(pdir(mod), f"cmt_s{s}.npz")
        if not os.path.exists(f):
            continue
        z = np.load(f)
        Pc, Pt = z["cal"].astype(np.float64), z["test"].astype(np.float64)
        Yc, Yt = d.Y[S["calibration"]], d.Y[S["test"]]
        cov_fn = CF.coverage_multilabel if d.multilabel else CF.coverage_multiclass
        # within period: two group-aware halves of the calibration split, swapped
        h = CF.group_halves(d.groups_id[S["calibration"]], seed=s)
        cv, sz = [], []
        for A, B in ((h, ~h), (~h, h)):
            cov, size, _, _ = cov_fn(Pc[A], Yc[A], Pc[B], Yc[B], alpha)
            cv.append(cov.ravel())
            sz.append(size.ravel())
        cv, sz = np.concatenate(cv), np.concatenate(sz)
        k, n = int(cv.sum()), len(cv)
        lo, _ = MT.clopper_pearson(k, n, side="lower")
        _, hi = MT.clopper_pearson(k, n, side="upper")
        rows.append({"modality": mod, "seed": s, "setting": "within period (calibration halves, swapped)",
                     "unit": "(record, label) pairs" if d.multilabel else "records", "n": n, "coverage": k / n,
                     "cp_lower_95": lo, "cp_upper_95": hi, "set_size_mean": float(sz.mean()), "shortfall": max(0.0, 0.9 - k / n),
                     "d_tv": np.nan, "P4_falsified": bool(hi < 1 - alpha), "P4_supported": bool(k / n >= 1 - alpha or hi >= 1 - alpha),
                     "source": "measured"})
        cov, size, sc_t, sc_c = cov_fn(Pc, Yc, Pt, Yt, alpha)
        pt = per[S["test"]]
        for p in ["all periods"] + PERIODS[mod]:
            m = np.ones(len(pt), bool) if p == "all periods" else (pt == p)
            if not m.any():
                continue
            c = cov[m].ravel()
            k, n = int(c.sum()), len(c)
            lo, _ = MT.clopper_pearson(k, n, side="lower")
            _, hi = MT.clopper_pearson(k, n, side="upper")
            rows.append({"modality": mod, "seed": s, "setting": f"temporal test, {p}",
                         "unit": "(record, label) pairs" if d.multilabel else "records", "n": n, "coverage": k / n,
                         "cp_lower_95": lo, "cp_upper_95": hi, "set_size_mean": float(size[m].mean()),
                         "shortfall": max(0.0, (1 - alpha) - k / n), "d_tv": CF.d_tv(sc_c.ravel(), sc_t[m].ravel()),
                         "P4_falsified": np.nan, "P4_supported": np.nan, "source": "measured"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------- conformal-level sweep (Fig. 9d)
def alpha_sweep(mod, seed, alphas=(0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)):
    """Abstention rate, FAR among passed attributions and FVR (C- re-filtered with the LOO gate at that level) as the
    conformal level of the gate changes (OOD check fixed)."""
    df = load_ver(mod, "cmt", 10, [seed])
    if not len(df):
        return pd.DataFrame()
    m = load_model(mod, seed, "cmt")
    z = np.load(os.path.join(pdir(mod), f"cmt_s{seed}.npz"))
    cal, te = df[df.split == "cal"], df[df.split == "test"]
    att_c = list(zip(cal.row.astype(int), cal.a.astype(int)))
    att_t = list(zip(te.row.astype(int), te.a.astype(int)))
    Pt = z["test"]
    nll = z["nll:test"]
    a0 = C.ALPHA
    rows = []
    try:
        for al in alphas:
            C.ALPHA = al
            ab_c = V.gate_loo(m, att_c)
            g = m.gate(Pt, nll, att_t)
            ab_t = np.array([g[k][0] == "abstain" for k in att_t])
            ok_c = cal.s_a.notna().to_numpy() & ~cal.correct.to_numpy(bool) & ~ab_c
            Cm = cal[ok_c][["s_a", "IE_best"]].to_numpy(float)
            okt = te.s_a.notna().to_numpy()
            pv = np.full(len(te), np.nan)
            pv[okt] = V.pval(Cm, te.s_a.to_numpy(float)[okt], te.IE_best.to_numpy(float)[okt])
            ver = (~ab_t) & (pv <= C.ALPHA_V)
            cor = te.correct.to_numpy(bool)
            n_v, n_vw = int(ver.sum()), int((ver & ~cor).sum())
            lo, hi = MT.clopper_pearson(n_vw, n_v)
            rows.append({"modality": mod, "seed": seed, "alpha": al, "n_attributions": len(te),
                         "abstention_rate": ab_t.mean(), "FAR_passed": (~cor[~ab_t]).mean() if (~ab_t).any() else np.nan,
                         "n_C_minus": len(Cm), "n_verified": n_v, "FVR": n_vw / n_v if n_v else np.nan, "FVR_lo": lo,
                         "FVR_hi": hi, "source": "measured"})
    finally:
        C.ALPHA = a0
    return pd.DataFrame(rows)


def _common_seeds(mod, runs):
    """Seeds that have every (variant, K) run, so each sweep point averages the same seeds."""
    have = [{s for s in SEEDS if os.path.exists(os.path.join(WORK, "verify", mod, f"{v}_K{K}_s{s}.csv.gz"))}
            for v, K in runs]
    return sorted(set.intersection(*have)) if have else []


def k_sweep(mod):
    rows = []
    seeds = _common_seeds(mod, [("cmt", K) for K in (2, 5, 10, 20)])
    for K in (2, 5, 10, 20):
        df = load_ver(mod, "cmt", K, seeds)
        if not len(df):
            continue
        te = df[df.split == "test"]
        for s, g in te.groupby("seed"):
            for name in ("gate", "gate off"):
                col, gated = METHODS[name]
                rows.append({"modality": mod, "K": K, "seed": s, "method": name, **counts(g, col, gated),
                             "s_a_mean": g.s_a.mean(), "PN_mean": g.PN.mean(), "PS_mean": g.PS.mean(),
                             "Inv_mean": g.Inv.mean(), "source": "measured"})
    return pd.DataFrame(rows)


def omega_sweep(mod):
    rows = []
    seeds = _common_seeds(mod, [(w, 10) for w in ("w0.1", "w0.2", "cmt", "w0.5")])
    for w in ("w0.1", "w0.2", "cmt", "w0.5"):
        df = load_ver(mod, w, 10, seeds)
        if not len(df):
            continue
        te = df[df.split == "test"]
        for s, g in te.groupby("seed"):
            for name in ("gate", "gate off"):
                col, gated = METHODS[name]
                rows.append({"modality": mod, "edge_threshold": 0.3 if w == "cmt" else float(w[1:]), "seed": s,
                             "method": name, **counts(g, col, gated), "s_a_mean": g.s_a.mean(),
                             "bounds_used_share": g.bounds_used.mean(), "source": "measured"})
    return pd.DataFrame(rows)


def variant_table(mod, variants):
    rows = []
    for v in variants:
        df = load_ver(mod, v, 10)
        if not len(df):
            continue
        te = df[df.split == "test"]
        for s, g in te.groupby("seed"):
            for name in METHODS:
                col, gated = METHODS[name]
                if name.startswith(("CoShaRE", "Transcend")) and v != "cmt":
                    continue
                rows.append({"modality": mod, "variant": v, "seed": s, "method": name, **counts(g, col, gated),
                             "PN_mean": g.PN.mean(), "PS_mean": g.PS.mean(), "Inv_mean": g.Inv.mean(),
                             "cf_validity_mean": g.PN_raw.mean(), "bounds_used_share": g.bounds_used.mean(),
                             "source": "measured"})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------- risk-coverage (Fig. 8d)
def risk_coverage(mod, seeds=SEEDS):
    """Accept the attributions with the highest score first; risk = share wrong among accepted (FVR of the accepted
    set), coverage = share accepted. Scores: s_a (IE tie-break), union score, CoShaRE-style mask score,
    Transcend-style credibility and the model's own probability p_a. AURC = mean risk over coverage."""
    df = load_ver(mod, "cmt", 10, seeds)
    if not len(df):
        return pd.DataFrame(), pd.DataFrame()
    te = df[(df.split == "test")]
    curves, summ = [], []
    scores = {"s_a (CausalMal-TraceX)": ("s_a", "IE_best"), "union score": ("s_union", "IE_union"),
              "CoShaRE-style mask": ("s_mask", "occ_best"), "Transcend-style credibility": ("credibility", None),
              "model probability p_a": ("p_a", None)}
    grid = np.linspace(0.01, 1.0, 100)
    for s, g in te.groupby("seed"):
        wrong = ~g.correct.to_numpy(bool)
        for name, (c1, c2) in scores.items():
            x = g[c1].to_numpy(float)
            x = np.where(np.isfinite(x), x, -np.inf)
            t = g[c2].to_numpy(float) if c2 else np.zeros(len(g))
            o = np.lexsort((-np.nan_to_num(t), -x))
            cw = np.cumsum(wrong[o]) / np.arange(1, len(o) + 1)
            cov = np.arange(1, len(o) + 1) / len(o)
            r = np.interp(grid, cov, cw)
            for gx, rx in zip(grid, r):
                curves.append({"modality": mod, "seed": s, "score": name, "coverage": gx, "risk": rx})
            summ.append({"modality": mod, "seed": s, "score": name, "n": len(g), "AURC": float(np.mean(r)),
                         "risk_at_full_coverage": float(cw[-1]), "risk_at_10pct": float(np.interp(0.1, cov, cw)),
                         "source": "measured"})
    return pd.DataFrame(curves), pd.DataFrame(summ)


def run_all(log=say):
    from causalmal_tracex.s5.train import GRAPHS_OF
    out = vdir_res()
    P5, P5s, P4, A, K, W, VT, RC, RCs = [], [], [], [], [], [], [], [], []
    for mod in ("E1", "E2", "E3"):
        t = p5_table(mod)
        if len(t):
            P5.append(t)
            P5s.append(p5_summary(t))
        P4.append(p4_table(mod))
        for s in SEEDS[:2]:
            A.append(alpha_sweep(mod, s))
        K.append(k_sweep(mod))
        W.append(omega_sweep(mod))
        VT.append(variant_table(mod, ["cmt", "cmt_noinv", "cmt_nocf"] + GRAPHS_OF[mod]))
        c, s_ = risk_coverage(mod)
        RC.append(c)
        RCs.append(s_)
        log(f"verification analysis {mod} done")
    for name, L in (("P5_false_verification_by_seed_period_method", P5), ("P5_summary", P5s),
                    ("P4_coverage", P4), ("gate_alpha_sweep", A), ("K_sweep", K), ("edge_threshold_sweep", W),
                    ("verification_by_variant", VT), ("risk_coverage_curves", RC), ("risk_coverage_summary", RCs)):
        L = [x for x in L if len(x)]
        if L:
            pd.concat(L, ignore_index=True).to_csv(os.path.join(out, f"{name}.csv"), index=False)
