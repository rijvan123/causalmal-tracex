# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 analysis of the reproduced published methods with the S5 statistics, so that every number is comparable with
Table 3 and Fig. 7: group-aware cluster bootstrap (S5 boot_weights, 2,000 resamples, seed 20261208; rank metrics on
the first 200), seed means with the 95% CI of the seed mean, E1 thresholds tuned on validation (S5 baselines).
Paired differences against CausalMal-TraceX use the S5 bootstrap arrays of the causal model (same resamples).
NOTEARS: the L1 weight is chosen on the validation split by the S5 selection score (grid 0.1, 0.05, 0.02, 0.01, 0).
P3: per-record seed means, cluster bootstrap over background incidents, McNemar on hit@1 (seed majority) and a
paired cluster bootstrap on precision@3 against IE (CausalMal-TraceX), Holm over the S6 tests.
Every value written is 'measured'. Usage: python -I s6_analysis.py attribution|p3|all"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R, BSEED = 2000, 20261208
LAMBDAS = [0.1, 0.05, 0.02, 0.01, 0.0]
OUT = os.path.join(K.RES, "comparison")
LABEL = {"VREx-DomainBed": "V-REx, DomainBed public code (R2 reproduced)",
         "NOTEARS-authors-MB": "NOTEARS, authors' public code + Markov blanket (R2 reproduced)",
         "LightGBM-MOTIF": "LightGBM, MOTIF public benchmark configuration (reference reproduced)"}


def nt_name(lam):
    return "NOTEARS-authors-MB" if abs(lam - 0.1) < 1e-12 else f"NOTEARS-authors-MB-l{lam:g}"


def load_preds(mod, model):
    pdir = os.path.join(K.WORK, "preds", mod)
    out = {}
    for s in K.SEEDS:
        p = os.path.join(pdir, f"{model}_s{s}.npz")
        if os.path.exists(p):
            out[s] = dict(np.load(p))
    return out


def select_notears(mod, d, S):
    """L1 weight with the best validation selection score (S5 rule; ties -> the sparser graph)."""
    from causalmal_tracex.models import cmt as C
    rows = []
    for lam in LAMBDAS:
        z = load_preds(mod, nt_name(lam))
        if not z:
            continue
        P = z[K.SEED0]["val"]
        lg = np.log(np.clip(P, 1e-9, 1)) if not d.multilabel else np.log(np.clip(P, 1e-9, 1 - 1e-9) / np.clip(1 - P, 1e-9, 1))
        rows.append({"modality": mod, "lambda1": lam, "val_selection_score": C.selection_score(lg, d.Y[S["validation"]], d.multilabel)})
    df = pd.DataFrame(rows)
    best = df.sort_values(["val_selection_score", "lambda1"], ascending=[False, False]).iloc[0]
    df["selected"] = df.lambda1 == best.lambda1
    return float(best.lambda1), df


def attribution():
    from causalmal_tracex.models.cmt import tune_thresholds
    from causalmal_tracex.s5 import metrics as MT
    from causalmal_tracex.s5.analysis import _mf1, eval_sets, summarise
    from causalmal_tracex.s5.common import WORK as S5WORK
    from causalmal_tracex.s5.datasets import d3, load, set_index, set_names, splits
    os.makedirs(OUT, exist_ok=True)
    rows, diffs, sel_rows, store = [], [], [], {}
    for mod in ("E1", "E2", "E3"):
        d = load(mod)
        S = splits(d)
        lam, sel = select_notears(mod, d, S)
        sel_rows.append(sel)
        models = {"VREx-DomainBed": "VREx-DomainBed", "NOTEARS-authors-MB": nt_name(lam)}
        if mod == "E3":
            models["LightGBM-MOTIF"] = "LightGBM-MOTIF"
        S5B = dict(np.load(os.path.join(S5WORK, f"boot_{mod}.npz")))
        sets = eval_sets(mod, d, S)
        if mod == "E1":
            X3, L3, Y3, m3 = d3()
            sets.append(("Cross-source D3", None, "d3"))
        for name, idx, key in sets:
            if key == "d3":
                Y, groups, k_, mask = Y3, m3.record_id.to_numpy(), "d3", None
            elif isinstance(key, tuple):
                Y, groups, k_, mask = d.Y[idx], d.groups_id[idx], key[0], key[1]
            else:
                Y, groups, k_, mask = d.Y[idx], d.groups_id[idx], key, None
            W = MT.boot_weights(groups, R, BSEED)
            for tag, model in models.items():
                z = load_preds(mod, model)
                if not z:
                    continue
                res = {}
                for s, zz in z.items():
                    P = zz[k_].astype(np.float32)
                    if mask is not None:
                        P = P[mask]
                    tau = tune_thresholds(zz["val"], d.Y[S["validation"]]) if mod == "E1" else None
                    for met, v in MT.all_metrics(W, mod, Y, P, tau=tau, C=len(d.classes)).items():
                        if v is not None:
                            res.setdefault(met, []).append(v)
                for met, v in res.items():
                    v = np.vstack(v)
                    store[f"{mod}||{name}||{tag}||{met}"] = v.astype(np.float32)
                    p, lo, hi, ps = summarise(v)
                    rows.append({"modality": mod, "set": name, "model": tag, "model_label": LABEL[tag],
                                 "variant": model, "metric": met, "value": p, "ci_lo": lo, "ci_hi": hi,
                                 "n_records": len(Y), "n_seeds": v.shape[0],
                                 "seed_values": ";".join(f"{x:.4f}" for x in ps), "source": "measured"})
                    for ref in ("cmt", "VREx", "NOTEARS-MB", "LightGBM"):
                        kk = f"{name}||{ref}||{met}"
                        if kk not in S5B:
                            continue
                        a = np.nanmean(v, 0) - np.nanmean(S5B[kk], 0)
                        lo_, hi_ = MT.ci(a[1:])
                        ref_v = float(np.nanmean(S5B[kk][:, 0]))
                        diffs.append({"modality": mod, "set": name, "metric": met, "model": tag, "reference": ref,
                                      "model_value": p, "reference_value": ref_v, "diff_pp": 100 * a[0],
                                      "diff_lo_pp": 100 * lo_, "diff_hi_pp": 100 * hi_,
                                      "relative_pct": 100 * a[0] / ref_v if ref_v else np.nan,
                                      "p_two_sided": MT.boot_p_two(a[1:]), "n_records": len(Y), "source": "measured"})
        # intervened sets (E2/E3, rate 0.5): macro-F1 and paired change against the clean copies
        if mod != "E1":
            idx = set_index(mod)
            Y, groups = d.Y[idx], d.groups_id[idx]
            W = MT.boot_weights(groups, R, BSEED)
            clean_pos = np.searchsorted(S["test"], idx)
            for tag, model in models.items():
                z = load_preds(mod, model)
                if not z:
                    continue
                cl = np.vstack([_mf1(mod, W, Y, zz["test"][clean_pos], None) for zz in z.values()])
                for name in set_names(mod):
                    if not name.endswith("@0.5") or "set:" + name not in next(iter(z.values())):
                        continue
                    v = np.vstack([_mf1(mod, W, Y, zz["set:" + name], None) for zz in z.values()])
                    store[f"{mod}||{name}||{tag}||macro_f1"] = v.astype(np.float32)
                    p, lo, hi, ps = summarise(v)
                    ch = np.nanmean(v, 0) - np.nanmean(cl, 0)
                    clo, chi = MT.ci(ch[1:])
                    rows.append({"modality": mod, "set": name, "model": tag, "model_label": LABEL[tag], "variant": model,
                                 "metric": "macro_f1", "value": p, "ci_lo": lo, "ci_hi": hi, "n_records": len(Y),
                                 "n_seeds": v.shape[0], "seed_values": ";".join(f"{x:.4f}" for x in ps),
                                 "change_vs_clean": float(ch[0]), "change_lo": clo, "change_hi": chi, "source": "measured"})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "S6_reproduced_attribution_metrics.csv"), index=False)
    pd.DataFrame(diffs).to_csv(os.path.join(OUT, "S6_paired_differences_vs_S5_models.csv"), index=False)
    pd.concat(sel_rows).to_csv(os.path.join(OUT, "S6_notears_lambda_selection.csv"), index=False)
    np.savez_compressed(os.path.join(K.WORK, "boot_S6.npz"), **store)
    K.say(f"attribution: {len(rows)} rows, {len(diffs)} paired differences")


def p3():
    from causalmal_tracex.s5 import metrics as MT
    from causalmal_tracex.s5.common import S4RES
    from causalmal_tracex.s5.common import WORK as S5WORK
    os.makedirs(OUT, exist_ok=True)
    s5 = pd.concat([pd.read_csv(os.path.join(S5WORK, "p3", f)) for f in sorted(os.listdir(os.path.join(S5WORK, "p3")))
                    if f.endswith(".csv.gz")], ignore_index=True)
    s6 = pd.concat([pd.read_csv(os.path.join(K.WORK, "p3", f)) for f in sorted(os.listdir(os.path.join(K.WORK, "p3")))
                    if f.endswith(".csv.gz")], ignore_index=True)
    gt = pd.read_csv(os.path.join(S4RES, "semisyn", "semisyn_ground_truth.csv")).fillna("")
    bg = dict(zip(gt.record_id, gt.background))
    df = pd.concat([s5, s6], ignore_index=True)
    agg = df.groupby(["method", "record"]).agg(hit1=("hit1", "mean"), prec3=("prec3", "mean"), hit3=("hit3", "mean"),
                                               mediated=("mediated", "first"), seeds=("seed", "nunique")).reset_index()
    summ = []
    for mth, g in agg.groupby("method"):
        grp = g.record.map(bg).to_numpy()
        W = MT.boot_weights(grp, R, BSEED)
        for met in ("hit1", "prec3", "hit3"):
            v = (W @ g[met].to_numpy(np.float32)) / W.sum(1)
            lo, hi = MT.ci(v[1:])
            summ.append({"method": mth, "metric": met, "value": float(v[0]), "ci_lo": lo, "ci_hi": hi,
                         "n_records": len(g), "seeds": int(g.seeds.max()),
                         "code": "public code (S6)" if "public code" in mth else "S5", "source": "measured"})
    cmt = "IE (CausalMal-TraceX)"
    tests = []
    piv = {met: agg.pivot(index="record", columns="method", values=met) for met in ("hit1", "prec3")}
    for b in ("DiCE (public code)", "TARNet (public code)"):
        if b not in piv["hit1"]:
            continue
        both = piv["hit1"][[cmt, b]].dropna()
        a1, b1 = both[cmt].to_numpy() >= 0.5, both[b].to_numpy() >= 0.5
        mc = MT.mcnemar(a1, b1)
        tests.append({"baseline": b, "test": "McNemar on hit@1 (seed majority)", "n_records": len(both),
                      "cmt": a1.mean(), "baseline_value": b1.mean(), "diff": a1.mean() - b1.mean(), "diff_lo": np.nan,
                      "diff_hi": np.nan, "p": mc["p"], "detail": json.dumps(mc), "source": "measured"})
        both = piv["prec3"][[cmt, b]].dropna()
        grp = both.index.map(bg).to_numpy()
        W = MT.boot_weights(grp, R, BSEED + 1)
        dv = (W @ (both[cmt] - both[b]).to_numpy(np.float32)) / W.sum(1)
        lo, hi = MT.ci(dv[1:])
        tests.append({"baseline": b, "test": "paired cluster bootstrap on precision@3", "n_records": len(both),
                      "cmt": both[cmt].mean(), "baseline_value": both[b].mean(), "diff": float(dv[0]), "diff_lo": lo,
                      "diff_hi": hi, "p": MT.boot_p_two(dv[1:]), "detail": "", "source": "measured"})
    t = pd.DataFrame(tests)
    if len(t):
        t["p_holm"] = MT.holm(t.p.to_numpy())
        t["verdict"] = np.where(t.p_holm >= 0.05, "no significant difference",
                                np.where(t["diff"] > 0, "CMT higher", "baseline higher"))
    # reproducibility: S5 DiCE (installed dice-ml 0.12, 100 records x 2 seeds) against S6 DiCE (git v0.12) on the
    # same records and seeds
    rep = []
    a = s5[s5.method == "DiCE"][["seed", "record", "ranking", "hit1", "prec3"]]
    b = s6[s6.method == "DiCE (public code)"][["seed", "record", "ranking", "hit1", "prec3"]]
    m = a.merge(b, on=["seed", "record"], suffixes=("_s5", "_s6"))
    if len(m):
        rep.append({"pairs": len(m), "identical_rankings": int((m.ranking_s5.fillna("") == m.ranking_s6.fillna("")).sum()),
                    "same_top1": int((m.ranking_s5.fillna("").str.split(";").str[0] == m.ranking_s6.fillna("").str.split(";").str[0]).sum()),
                    "prec3_s5": m.prec3_s5.mean(), "prec3_s6": m.prec3_s6.mean(), "hit1_s5": m.hit1_s5.mean(),
                    "hit1_s6": m.hit1_s6.mean(), "source": "measured"})
    pd.DataFrame(summ).to_csv(os.path.join(OUT, "S6_P3_causal_attribution_precision.csv"), index=False)
    t.to_csv(os.path.join(OUT, "S6_P3_tests.csv"), index=False)
    pd.DataFrame(rep).to_csv(os.path.join(OUT, "S6_DiCE_reproducibility_vs_S5.csv"), index=False)
    found = s6[s6.method == "DiCE (public code)"]
    if len(found):
        K.jdump({"dice_records": int(found.record.nunique()), "dice_seeds": int(found.seed.nunique()),
                 "dice_found_share": float(found.dice_found.mean()),
                 "dice_status": found.dice_status.value_counts().to_dict()},
                os.path.join(OUT, "S6_DiCE_run_summary.json"))
    K.say(f"P3: {len(summ)} summary rows, {len(t)} tests")


def e2_binary():
    """Malicious-versus-benign detection on the E2 temporal test derived from the family probabilities (predicted
    malicious when the top class is not benign), for the reference row MeMalDet (binary detection on MemMal-D2024):
    accuracy and F1 of the malicious class, seed means with 95% cluster-bootstrap CIs (S5 weights)."""
    from causalmal_tracex.s5 import metrics as MT
    from causalmal_tracex.s5.analysis import summarise
    from causalmal_tracex.s5.common import WORK as S5WORK
    from causalmal_tracex.s5.datasets import load, splits
    d = load("E2")
    S = splits(d)
    te = S["test"]
    W = MT.boot_weights(d.groups_id[te], R, BSEED)
    y = (d.Y[te] != d.benign_class).astype(np.float32)
    lam, _ = select_notears("E2", d, S)
    rows = []
    for tag, files in (("cmt", [os.path.join(S5WORK, "preds", "E2", f"cmt_s{s}.npz") for s in K.SEEDS]),
                       ("VREx-DomainBed", [os.path.join(K.WORK, "preds", "E2", f"VREx-DomainBed_s{s}.npz") for s in K.SEEDS]),
                       ("NOTEARS-authors-MB", [os.path.join(K.WORK, "preds", "E2", f"{nt_name(lam)}_s{K.SEED0}.npz")])):
        acc, f1 = [], []
        for f in files:
            if not os.path.exists(f):
                continue
            P = np.load(f)["test"]
            yh = (P.argmax(1) != d.benign_class).astype(np.float32)
            acc.append((W @ (yh == y).astype(np.float32)) / W.sum(1))
            tp, fp, fn = W @ (yh * y), W @ (yh * (1 - y)), W @ ((1 - yh) * y)
            f1.append(2 * tp / np.maximum(2 * tp + fp + fn, 1e-12))
        for met, v in (("binary_accuracy", acc), ("binary_f1_malicious", f1)):
            if v:
                pnt, lo, hi, ps = summarise(np.vstack(v))
                rows.append({"modality": "E2", "set": "Temporal test (all periods)", "model": tag, "metric": met,
                             "value": pnt, "ci_lo": lo, "ci_hi": hi, "n_records": len(te), "n_seeds": len(v),
                             "benign_share": float(1 - y.mean()), "source": "measured"})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "S6_E2_binary_detection.csv"), index=False)
    K.say("E2 binary detection: " + "; ".join(f"{r['model']} {r['metric']} {r['value']:.4f}" for r in rows))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("attribution", "all"):
        attribution()
    if what in ("p3", "all"):
        p3()
    if what in ("binary", "all"):
        e2_binary()
