# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Paired tests of P1 and P2, AUT, base-rate PR-AUC, Wilcoxon across seeds and periods, DeLong and McNemar.

Uses the bootstrap arrays of analysis.attribution_tables (WORK/boot_<mod>.npz: metric -> [5 seeds, R + 1]; row 0 =
point estimate, rows 1..R = cluster-bootstrap resamples, the same resample weights for every model on a set). Seed
averaging: the seed mean of each resample. Best baselines are chosen on validation macro-F1 (seed mean): P1 among
R0, P2 among R0 and R2. ID = calibration split (training period; not used for fitting or model selection).
P1 settings: temporal (ID vs temporal test), cross-source (E1: ID vs D3), nuisance and anti-forensic interventions
(clean vs intervened copies of the same records, averaged over settings and rates); one-sided paired bootstrap,
Holm over all (setting, modality) tests. P2: ID non-inferiority (margin 0.02), superiority under temporal and
cross-source shift and in AUT."""
import json
import os

import numpy as np
import pandas as pd

from causalmal_tracex.s5 import metrics as MT
from causalmal_tracex.s5.analysis import R0, R2, Preds, label
from causalmal_tracex.s5.common import RES, S4RES, SEEDS, WORK, say
from causalmal_tracex.s5.datasets import PERIODS, family_of, load, periods, set_index, set_names, splits

DELTA = 0.02


def boot(mod):
    z = np.load(os.path.join(WORK, f"boot_{mod}.npz"))
    out = {}
    for k in z.files:
        s, m, met = k.split("||")
        out[(s, m, met)] = z[k]
    return out


def seedmean(B, s, m, met="macro_f1"):
    return np.nanmean(B[(s, m, met)], 0)                                           # [R + 1]


def val_f1(mod, models):
    from causalmal_tracex.s5.analysis import _mf1
    pr = Preds(mod, models)
    d, S = pr.d, pr.S
    Y = d.Y[S["validation"]]
    W = np.ones((1, len(Y)), np.float32)
    out = {}
    for m in pr.models:
        out[m] = float(np.mean([_mf1(mod, W, Y, pr.get(m, s, "val"), pr.tau.get((m, s)))[0] for s in pr.seeds_of[m]]))
    return out


def aut(vals):
    """AUT (equation (23)): trapezoid mean of a metric over consecutive test periods."""
    v = np.asarray(vals, float)
    return np.mean((v[1:] + v[:-1]) / 2, axis=0)


def p1_p2(mod, log=say):
    B = boot(mod)
    models = sorted({m for (_, m, _) in B})
    vf = val_f1(mod, models)
    best_r0 = max([m for m in R0 if m in vf], key=lambda m: vf[m])
    best_bl = max([m for m in R0 + R2 if m in vf], key=lambda m: vf[m])
    ID = "ID (calibration split)"
    rows1, rows2 = [], []
    shifts = [("temporal", "Temporal test (all periods)")] + ([("cross-source", "Cross-source D3")] if mod == "E1" else [])
    names = set_names(mod)
    fam_sets = {"nuisance": [n for n in names if family_of(n) == "nuisance"],
                "anti-forensic": [n for n in names if family_of(n) != "nuisance"]}

    def drop(m, setting):
        if setting in ("temporal", "cross-source"):
            sh = dict(shifts)[setting]
            return seedmean(B, ID, m) - seedmean(B, sh, m)
        sets = [n for n in fam_sets[setting] if (n, m, "macro_f1") in B]
        if not sets:
            return None
        return seedmean(B, "clean@set_index", m) - np.mean([seedmean(B, n, m) for n in sets], 0)
    for setting in [s for s, _ in shifts] + ["nuisance", "anti-forensic"]:
        dc, dr = drop("cmt", setting), drop(best_r0, setting)
        if dc is None or dr is None:
            continue
        D = dr - dc
        lo, hi = MT.ci(D[1:])
        rows1.append({"modality": mod, "setting": setting, "best_R0": label(best_r0, mod),
                      "drop_best_R0": dr[0], "drop_CMT": dc[0], "D": D[0], "D_lo": lo, "D_hi": hi,
                      "p_one_sided": MT.boot_p_greater(D[1:]), "R": len(D) - 1,
                      "n_sets": len(fam_sets.get(setting, [1])), "source": "measured"})
    # P2: in distribution, under shift, AUT
    cm = {s: seedmean(B, s, "cmt") for s in [ID] + [x for _, x in shifts]}
    bl = {s: seedmean(B, s, best_bl) for s in cm}
    for s in cm:
        diff = cm[s] - bl[s]
        lo, hi = MT.ci(diff[1:])
        if s == ID:
            verdict = "non-inferior" if lo > -DELTA else ("falsified" if hi < -DELTA else "inconclusive")
        else:
            verdict = "superior" if lo > 0 else ("falsified" if hi < 0 else "inconclusive")
        rows2.append({"modality": mod, "setting": s, "best_baseline": label(best_bl, mod), "CMT": cm[s][0],
                      "baseline": bl[s][0], "diff": diff[0], "diff_lo": lo, "diff_hi": hi,
                      "p_two_sided": MT.boot_p_two(diff[1:]), "verdict": verdict, "source": "measured"})
    pers = [f"period {p}" for p in PERIODS[mod] if (f"period {p}", "cmt", "macro_f1") in B]
    if len(pers) >= 2:
        ac = aut([seedmean(B, p, "cmt") for p in pers])
        ab = aut([seedmean(B, p, best_bl) for p in pers])
        diff = ac - ab
        lo, hi = MT.ci(diff[1:])
        rows2.append({"modality": mod, "setting": "AUT over test periods", "best_baseline": label(best_bl, mod),
                      "CMT": ac[0], "baseline": ab[0], "diff": diff[0], "diff_lo": lo, "diff_hi": hi,
                      "p_two_sided": MT.boot_p_two(diff[1:]),
                      "verdict": "superior" if lo > 0 else ("falsified" if hi < 0 else "inconclusive"), "source": "measured"})
    sel = pd.DataFrame([{"modality": mod, "model": m, "label": label(m, mod), "validation_macro_f1": v,
                         "best_R0": m == best_r0, "best_R0_R2": m == best_bl, "source": "measured"} for m, v in vf.items()])
    return pd.DataFrame(rows1), pd.DataFrame(rows2), sel


def aut_table(mod):
    B = boot(mod)
    models = sorted({m for (_, m, _) in B})
    pers = [f"period {p}" for p in PERIODS[mod]]
    rows = []
    for m in models:
        if not all((p, m, "macro_f1") in B for p in pers):
            continue
        a = aut([seedmean(B, p, m) for p in pers])
        lo, hi = MT.ci(a[1:])
        rows.append({"modality": mod, "model": m, "label": label(m, mod), "AUT_macro_f1": a[0], "ci_lo": lo, "ci_hi": hi,
                     **{f"F1 {p}": seedmean(B, p, m)[0] for p in pers}, "source": "measured"})
    return pd.DataFrame(rows)


def wilcoxon_seed_period(mod, best_bl):
    """CMT vs best baseline over (seed, period) pairs: exact Wilcoxon signed-rank with rank-biserial r."""
    B = boot(mod)
    pers = [f"period {p}" for p in PERIODS[mod]]
    a, b = [], []
    for p in pers:
        if (p, "cmt", "macro_f1") in B and (p, best_bl, "macro_f1") in B:
            a += list(B[(p, "cmt", "macro_f1")][:, 0])
            b += list(B[(p, best_bl, "macro_f1")][:, 0])
    w = MT.wilcoxon(a, b)
    return {"modality": mod, "comparison": f"CausalMal-TraceX vs {label(best_bl, mod)}", "pairs": len(a),
            "median_diff": float(np.median(np.array(a) - np.array(b))) if a else np.nan, **w, "source": "measured"}


def base_rate(mod, models):
    """PR-AUC on realistic base-rate streams (S4 splits): E2 malicious vs benign (score 1 - P(benign)); E1 each head
    technique vs the rest (score P(technique)), macro over techniques. Mean over 20 streams and 5 seeds; interval =
    2.5-97.5 percentiles over streams (seed means)."""
    pr = Preds(mod, models)
    d, S = pr.d, pr.S
    te = S["test"]
    rows = []
    if mod == "E2":
        st = json.load(open(os.path.join(S4RES, "splits", "e2_base_rate_streams.json")))
        rid = d.meta.record_id.to_numpy()[te]
        pos = {r: i for i, r in enumerate(rid)}
        ymal = (d.meta.malicious.to_numpy()[te] == 1).astype(int) if "malicious" in d.meta else (d.Y[te] != d.benign_class).astype(int)
        for pi, v in st.items():
            idxs = [np.array([pos[r] for r in s if r in pos]) for s in v["streams"]]
            for m in pr.models:
                ap = np.array([[MT.rank_metrics_binary(np.ones((1, len(ix)), np.float32), ymal[ix],
                                                       1 - pr.get(m, s, "test")[ix, d.benign_class])["ap"][0]
                                for ix in idxs] for s in pr.seeds_of[m]])
                sm = ap.mean(0)
                rows.append({"modality": mod, "target": "malicious vs benign", "base_rate": float(pi), "model": m,
                             "label": label(m, mod), "pr_auc": float(ap.mean()), "lo": float(np.percentile(sm, 2.5)),
                             "hi": float(np.percentile(sm, 97.5)), "streams": len(idxs),
                             "n_pos": int(v["n_pos_target"]), "source": "measured"})
    elif mod == "E1":
        st = json.load(open(os.path.join(S4RES, "splits", "e1_base_rate_streams.json")))
        iid = d.meta.incident_id.to_numpy()[te]
        pos = {r: i for i, r in enumerate(iid)}
        cls = list(d.classes)
        for pi in ("0.01", "0.05", "0.1"):
            keys = [k for k in st if k.endswith("@" + pi) and k.split("@")[0] in cls]
            for m in pr.models:
                per_stream = []
                for k in keys:
                    t = cls.index(k.split("@")[0])
                    idxs = [np.array([pos[r] for r in s if r in pos]) for s in st[k]["streams"]]
                    ap = np.array([[MT.rank_metrics_binary(np.ones((1, len(ix)), np.float32), d.Y[te][ix, t],
                                                           pr.get(m, s, "test")[ix, t])["ap"][0] for ix in idxs]
                                   for s in pr.seeds_of[m]])
                    per_stream.append(ap.mean(0))                                       # [streams]
                ps = np.nanmean(np.vstack(per_stream), 0)
                rows.append({"modality": mod, "target": "technique vs rest (macro over techniques)", "base_rate": float(pi),
                             "model": m, "label": label(m, mod), "pr_auc": float(np.nanmean(ps)),
                             "lo": float(np.nanpercentile(ps, 2.5)), "hi": float(np.nanpercentile(ps, 97.5)),
                             "streams": len(ps), "n_techniques": len(keys), "source": "measured"})
    return pd.DataFrame(rows)


def delong_mcnemar(mod, best_bl):
    """Per seed on the temporal test: paired DeLong (E2 malicious vs benign AUC; E1 micro technique AUC; E3 macro
    one-vs-rest is not a single AUC, so the top-1 correct-class probability AUC is not used: E3 gets McNemar only)
    and exact McNemar on per-record correctness (E2/E3 top-1 family; E1 exact label-set match)."""
    pr = Preds(mod, ["cmt", best_bl])
    d, S = pr.d, pr.S
    te = S["test"]
    rows = []
    for s in pr.seeds:
        Pa, Pb = pr.get("cmt", s, "test"), pr.get(best_bl, s, "test")
        if mod == "E2":
            y = (d.Y[te] != d.benign_class).astype(int)
            dl = MT.delong(y, 1 - Pa[:, d.benign_class], 1 - Pb[:, d.benign_class])
            rows.append({"modality": mod, "seed": s, "test": "DeLong (malicious vs benign ROC-AUC)", **dl})
        elif mod == "E1":
            y = d.Y[te].ravel()
            dl = MT.delong(y, Pa.ravel(), Pb.ravel())
            rows.append({"modality": mod, "seed": s, "test": "DeLong (micro technique ROC-AUC)", **dl})
        if mod == "E1":
            ca = ((Pa >= pr.tau[("cmt", s)][None]) == (d.Y[te] == 1)).all(1)
            cb = ((Pb >= pr.tau[(best_bl, s)][None]) == (d.Y[te] == 1)).all(1)
        else:
            ca, cb = Pa.argmax(1) == d.Y[te], Pb.argmax(1) == d.Y[te]
        mc = MT.mcnemar(ca, cb)
        rows.append({"modality": mod, "seed": s, "test": "McNemar (per-record correctness)", "acc1": ca.mean(),
                     "acc2": cb.mean(), **mc})
    out = pd.DataFrame(rows)
    out["comparison"] = f"CausalMal-TraceX vs {label(best_bl, mod)}"
    out["source"] = "measured"
    return out


def run_all(log=say):
    out = os.path.join(RES, "tests")
    os.makedirs(out, exist_ok=True)
    P1, P2, SEL, AUT, WX, BR, DM = [], [], [], [], [], [], []
    for mod in ("E1", "E2", "E3"):
        if not os.path.exists(os.path.join(WORK, f"boot_{mod}.npz")):
            continue
        a, b, sel = p1_p2(mod)
        P1.append(a)
        P2.append(b)
        SEL.append(sel)
        AUT.append(aut_table(mod))
        best_bl = sel[sel.best_R0_R2].model.iloc[0]
        WX.append(pd.DataFrame([wilcoxon_seed_period(mod, best_bl)]))
        if mod in ("E1", "E2"):
            BR.append(base_rate(mod, sorted(set(sel.model))))
        DM.append(delong_mcnemar(mod, best_bl))
        log(f"tests {mod} done")
    p1 = pd.concat(P1, ignore_index=True)
    p1["p_holm"] = MT.holm(p1.p_one_sided.to_numpy())
    p1["verdict"] = np.where((p1.D > 0) & (p1.p_holm < 0.05), "supported",
                             np.where(p1.D_hi < 0, "falsified", "inconclusive"))
    p1.to_csv(os.path.join(out, "P1_shortcut_reliance.csv"), index=False)
    pd.concat(P2, ignore_index=True).to_csv(os.path.join(out, "P2_noninferiority_superiority.csv"), index=False)
    pd.concat(SEL, ignore_index=True).to_csv(os.path.join(out, "baseline_selection_on_validation.csv"), index=False)
    pd.concat(AUT, ignore_index=True).to_csv(os.path.join(out, "AUT_by_model.csv"), index=False)
    pd.concat(WX, ignore_index=True).to_csv(os.path.join(out, "wilcoxon_seeds_periods.csv"), index=False)
    if BR:
        pd.concat(BR, ignore_index=True).to_csv(os.path.join(out, "base_rate_pr_auc.csv"), index=False)
    dm = pd.concat(DM, ignore_index=True)
    dm["p_holm_within_test_type"] = np.nan
    for t, g in dm.groupby("test"):
        dm.loc[g.index, "p_holm_within_test_type"] = MT.holm(g.p.to_numpy())
    dm.to_csv(os.path.join(out, "delong_mcnemar.csv"), index=False)


# ------------------------------------------------------------------------------------------------------- P3
P3_CMT = "IE (CausalMal-TraceX)"
P3_BASE = ["TreeSHAP", "Integrated Gradients", "DiCE"]


def p3_tests(R=2000, seed=20261208):
    """Causal-attribution precision on semi-synthetic test incidents. Per record, hit@1 is the majority over seeds
    and precision@3 the seed mean; McNemar (hit@1) and a paired cluster bootstrap over background incidents
    (precision@3) against TreeSHAP, IG and DiCE (DiCE on its 100 fixed records); Holm over the 6 tests. Secondary:
    mediated gain = (IE - baseline) on mediated minus on direct injections (Supplementary Equation (S7))."""
    fr = [pd.read_csv(os.path.join(WORK, "p3", f)) for f in sorted(os.listdir(os.path.join(WORK, "p3")))
          if f.endswith(".csv.gz")]
    df = pd.concat(fr, ignore_index=True)
    gt = pd.read_csv(os.path.join(S4RES, "semisyn", "semisyn_ground_truth.csv")).fillna("")
    bg = dict(zip(gt.record_id, gt.background))
    agg = df.groupby(["method", "record"]).agg(hit1=("hit1", "mean"), prec3=("prec3", "mean"), hit3=("hit3", "mean"),
                                               mediated=("mediated", "first"), seeds=("seed", "nunique")).reset_index()
    summ = []
    for mth, g in agg.groupby("method"):
        grp = g.record.map(bg).to_numpy()
        W = MT.boot_weights(grp, R, seed)
        for met in ("hit1", "prec3", "hit3"):
            v = (W @ g[met].to_numpy(np.float32)) / W.sum(1)
            lo, hi = MT.ci(v[1:])
            summ.append({"method": mth, "metric": met, "value": float(v[0]), "ci_lo": lo, "ci_hi": hi, "n_records": len(g),
                         "seeds": int(g.seeds.max()), "source": "measured"})
        for med in (True, False):
            gm = g[g.mediated == med]
            summ.append({"method": mth, "metric": f"prec3 ({'mediated' if med else 'direct'})", "value": gm.prec3.mean(),
                         "ci_lo": np.nan, "ci_hi": np.nan, "n_records": len(gm), "seeds": int(g.seeds.max()),
                         "source": "measured"})
    tests = []
    piv = {met: agg.pivot(index="record", columns="method", values=met) for met in ("hit1", "prec3")}
    medv = agg.drop_duplicates("record").set_index("record").mediated
    for b in P3_BASE:
        if b not in piv["hit1"]:
            continue
        both = piv["hit1"][[P3_CMT, b]].dropna()
        a1, b1 = both[P3_CMT].to_numpy() >= 0.5, both[b].to_numpy() >= 0.5
        mc = MT.mcnemar(a1, b1)
        tests.append({"baseline": b, "k": 1, "test": "McNemar on hit@1 (seed majority)", "n_records": len(both),
                      "cmt": a1.mean(), "baseline_value": b1.mean(), "diff": a1.mean() - b1.mean(),
                      "diff_lo": np.nan, "diff_hi": np.nan, "p": mc["p"], "detail": json.dumps(mc), "source": "measured"})
        both = piv["prec3"][[P3_CMT, b]].dropna()
        grp = both.index.map(bg).to_numpy()
        W = MT.boot_weights(grp, R, seed + 1)
        dv = (W @ (both[P3_CMT] - both[b]).to_numpy(np.float32)) / W.sum(1)
        lo, hi = MT.ci(dv[1:])
        tests.append({"baseline": b, "k": 3, "test": "paired cluster bootstrap on precision@3", "n_records": len(both),
                      "cmt": both[P3_CMT].mean(), "baseline_value": both[b].mean(), "diff": float(dv[0]), "diff_lo": lo,
                      "diff_hi": hi, "p": MT.boot_p_two(dv[1:]), "detail": "", "source": "measured"})
        # secondary: mediated gain
        med = medv.reindex(both.index).to_numpy(bool)
        dd = (both[P3_CMT] - both[b]).to_numpy(np.float32)
        if med.any() and (~med).any():
            gain = dd[med].mean() - dd[~med].mean()
            Wm = MT.boot_weights(grp[med], R, seed + 2)
            Wd = MT.boot_weights(grp[~med], R, seed + 3)
            gv = (Wm @ dd[med]) / Wm.sum(1) - (Wd @ dd[~med]) / Wd.sum(1)
            lo, hi = MT.ci(gv[1:])
            tests.append({"baseline": b, "k": 3, "test": "secondary: mediated gain (S7)", "n_records": len(both),
                          "cmt": np.nan, "baseline_value": np.nan, "diff": float(gain), "diff_lo": lo, "diff_hi": hi,
                          "p": MT.boot_p_two(gv[1:]), "detail": f"mediated {int(med.sum())}, direct {int((~med).sum())}",
                          "source": "measured"})
    t = pd.DataFrame(tests)
    prim = t.test != "secondary: mediated gain (S7)"
    t.loc[prim, "p_holm"] = MT.holm(t.loc[prim, "p"].to_numpy())
    t["verdict"] = ""
    for i, r in t[prim].iterrows():
        if r["diff"] > 0 and r["p_holm"] < 0.05:
            t.loc[i, "verdict"] = "CMT higher"
        elif r["diff"] < 0 and r["p_holm"] < 0.05:
            t.loc[i, "verdict"] = "baseline higher (falsifies P3)"
        else:
            t.loc[i, "verdict"] = "no significant difference"
    out = os.path.join(RES, "tests")
    os.makedirs(out, exist_ok=True)
    pd.DataFrame(summ).to_csv(os.path.join(out, "P3_causal_attribution_precision.csv"), index=False)
    t.to_csv(os.path.join(out, "P3_tests.csv"), index=False)
    return pd.DataFrame(summ), t
