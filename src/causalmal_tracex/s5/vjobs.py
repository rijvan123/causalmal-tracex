# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5 verification jobs: calibration (C-, Tian-Pearl terms, comparator thresholds) and verification of every
attribution on the clean test split (and, where requested, on intervened sets). Output per job:
WORK/verify/<mod>/<variant>_K<K>_s<seed>.csv.gz (one row per attribution) and a JSON with C-, thresholds and bounds."""
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from causalmal_tracex.models import cmt as C
from causalmal_tracex.s5 import verify as V
from causalmal_tracex.s5.common import SEEDS, WORK, jdump, say, sid
from causalmal_tracex.s5.datasets import intervened, periods, set_index, splits
from causalmal_tracex.s5.train import GRAPHS, GRAPHS_OF, load_model, pdir


def vdir(mod):
    p = os.path.join(WORK, "verify", mod)
    os.makedirs(p, exist_ok=True)
    return p


def _verify_rows(m, mod, X, L, E, P, att, donors, rng, K, bounds, tabk, log, ckpt=None):
    if mod == "E1":
        outs, secs = V.verify_e1(m, X, L, E, P, att, donors, rng, K=K, log=log, ckpt=ckpt)
        G = m.group_names
        rec = []
        for v in outs:
            if v is None:
                rec.append(None)
                continue
            g = v["g_best"]
            sc = v["scores"][g]
            rec.append({"s_a": v["s_a"], "IE_best": v["IE_best"], "g_best": g, "cited": ";".join(v["cited"]),
                        "PN": sc["PN"], "PS": sc["PS"], "Inv": sc["Inv"], "PN_raw": sc["PN_raw"], "PS_raw": sc["PS_raw"],
                        "bounds_used": any(v["scores"][c]["bounds_used"] for c in v["cited"]),
                        "s_mask": v.get("s_mask", np.nan), "occ_best": v.get("occ_best", np.nan),
                        "occ_cited": ";".join(v.get("occ_cited", [])),
                        "s_union": v["union"]["s"], "PN_union": v["union"]["PN"], "PS_union": v["union"]["PS"],
                        "Inv_union": v["union"]["Inv"], "IE_union": v["union"]["IE"]})
        return rec, secs
    o = V.verify_tab(m, tabk, X, E, P, att, donors, rng, K=K, bounds=bounds)
    G = tabk.G
    rec = []
    for j in range(len(att)):
        b = int(np.flatnonzero(o["cited"][j] == o["g_best"][j])[0])
        rec.append({"s_a": float(o["s_a"][j]), "IE_best": float(o["IE_best"][j]), "g_best": G[o["g_best"][j]],
                    "cited": ";".join(G[q] for q in o["cited"][j]), "PN": float(o["PN"][j, b]), "PS": float(o["PS"][j, b]),
                    "Inv": float(o["Inv"][j, b]), "PN_raw": float(o["PN_raw"][j, b]), "PS_raw": float(o["PS_raw"][j, b]),
                    "bounds_used": bool(o["bounds_used"][j].any()), "s_mask": float(o["s_mask"][j]),
                    "occ_best": float(o["occ_best"][j]), "occ_cited": ";".join(G[q] for q in o["occ_cited"][j]),
                    "s_union": float(o["s_union"][j]), "PN_union": float(o["PN_union"][j]),
                    "PS_union": float(o["PS_union"][j]), "Inv_union": float(o["Inv_union"][j]),
                    "IE_union": float(o["IE_union"][j])})
    return rec, o["seconds"]


def job_verify(mod, seed, variant="cmt", K=10, log=say, sets=()):
    """Calibrate the gate and verify every test attribution of one model (variant: cmt, a lambda ablation or a
    graph ablation; graph ablations share the head and predictions of 'cmt')."""
    t0 = time.time()
    C.K_CF = K
    m = load_model(mod, seed, variant)
    d = m.d
    S = splits(d)
    base = "cmt" if (variant in GRAPHS or variant.startswith("w")) else variant
    pr = np.load(os.path.join(pdir(mod), f"{base}_s{seed}.npz"))
    donors = V.Donors(m, pr["fit"])
    rng = np.random.default_rng(sid("verify", mod, seed, variant, K))
    tabk = None if mod == "E1" else V.Tab(m)
    # ---- calibration attributions and test attributions
    att_c = V.attributions(m, m.cal_p)
    cor_c = V.correct(m, m.cal_y, att_c)
    abst_c = V.gate_loo(m, att_c)
    Pt = pr["test"]
    att_t = V.attributions(m, Pt)
    labels = sorted(set(a for _, a in att_c) | set(a for _, a in att_t))
    # S5 resumable stages (a job longer than one chunk resumes after its last finished stage; the numpy generator
    # state is stored with each stage, so the resumed run equals an uninterrupted one)
    cache = os.path.join(vdir(mod), f".stages_{variant}_K{K}_s{seed}.pkl")
    stg = pickle.load(open(cache, "rb")) if os.path.exists(cache) else {}

    def _save_stage(**kw):
        stg.update(kw, rng=rng.bit_generator.state)
        with open(cache + ".tmp", "wb") as fh:
            pickle.dump(stg, fh)
        os.replace(cache + ".tmp", cache)

    if "bounds" in stg:
        bounds, t_bounds = stg["bounds"], stg["t_bounds"]
        rng.bit_generator.state = stg["rng"]
        log(f"{mod} {variant} s{seed}: resumed after stage(s) {sorted(k for k in stg if k in ('bounds', 'rec_c'))}")
    else:
        tb = time.time()
        bounds = V.bounds_e1(m, donors, rng, labels) if mod == "E1" else V.bounds_tab(m, tabk, donors, rng, labels)
        t_bounds = time.time() - tb
        if mod == "E1":
            _save_stage(bounds=bounds, t_bounds=t_bounds)
    m.bounds = bounds
    log(f"{mod} {variant} s{seed}: {len(att_c)} calibration attributions ({(~cor_c).sum()} wrong), "
        f"{len(att_t)} test attributions, bounds {t_bounds:.0f}s")
    # ---- calibration verification (C-)
    cal = S["calibration"]
    Xc = d.X[cal] if mod != "E1" else np.asarray(d.X[cal])
    if "rec_c" in stg:
        rec_c, sec_c = stg["rec_c"], stg["sec_c"]
        rng.bit_generator.state = stg["rng"]
    else:
        rec_c, sec_c = _verify_rows(m, mod, Xc, d.lengths[cal], d.env[cal], m.cal_p, att_c, donors, rng, K, bounds,
                                    tabk, log, ckpt=(cache + ".cal") if mod == "E1" else None)
        if mod == "E1":
            _save_stage(rec_c=rec_c, sec_c=sec_c)
    ok = np.array([r is not None for r in rec_c])
    sa = np.array([r["s_a"] if r else np.nan for r in rec_c])
    ie = np.array([r["IE_best"] if r else np.nan for r in rec_c])
    smk = np.array([r["s_mask"] if r else np.nan for r in rec_c])
    occ = np.array([r["occ_best"] if r else np.nan for r in rec_c])
    wrong = ok & ~cor_c
    Cm_gate = np.column_stack([sa, ie])[wrong & ~abst_c]
    Cm_all = np.column_stack([sa, ie])[wrong]
    Cm_mask = np.column_stack([smk, occ])[wrong]
    su = np.array([r["s_union"] if r else np.nan for r in rec_c])
    ieu = np.array([r["IE_union"] if r else np.nan for r in rec_c])
    Cm_union_gate = np.column_stack([su, ieu])[wrong & ~abst_c]
    Cm_union_all = np.column_stack([su, ieu])[wrong]
    cred_c = V.credibility(m, m.cal_p, att_c, loo=True)
    cw = np.sort(cred_c[~cor_c])
    thr_T = float(cw[int(np.ceil((1 - V.PHI) * len(cw))) - 1]) if len(cw) else 1.0   # <= 5% of wrong above
    # ---- test verification
    te = S["test"]
    nll_t = pr["nll:test"] if "nll:test" in pr else m.record_nll(te)
    gate = m.gate(Pt, nll_t, att_t)
    Xt = np.asarray(d.X[te])
    rec_t, sec_t = _verify_rows(m, mod, Xt, d.lengths[te], d.env[te], Pt, att_t, donors, rng, K, bounds, tabk, log,
                                ckpt=(cache + ".test") if mod == "E1" else None)
    cor_t = V.correct(m, d.Y[te], att_t)
    per = periods(d)[te]
    rows = []
    for name, att, recs, cor, P_, extra in (("cal", att_c, rec_c, cor_c, m.cal_p, None), ("test", att_t, rec_t, cor_t, Pt, gate)):
        cred = cred_c if name == "cal" else V.credibility(m, P_, att)
        for j, ((r, a), rc) in enumerate(zip(att, recs)):
            row = {"mod": mod, "seed": seed, "variant": variant, "K": K, "split": name, "row": r,
                   "record": int((cal if name == "cal" else te)[r]), "label": d.classes[a], "a": a, "p_a": float(P_[r, a]),
                   "correct": bool(cor[j]), "period": per[r] if name == "test" else "", "credibility": float(cred[j])}
            if name == "cal":
                row.update({"abstain": bool(abst_c[j]), "p_ood": np.nan, "set": ""})
            else:
                stt, po, st = extra[(r, a)]
                row.update({"abstain": stt == "abstain", "p_ood": po, "set": ";".join(map(str, st))})
            row.update(rc if rc else {"s_a": np.nan})
            rows.append(row)
    df = pd.DataFrame(rows)
    ok = df.s_a.notna().to_numpy()
    for col, Cm, sc, tie in (("p_v_gate", Cm_gate, "s_a", "IE_best"), ("p_v_off", Cm_all, "s_a", "IE_best"),
                             ("p_mask", Cm_mask, "s_mask", "occ_best"), ("p_union_gate", Cm_union_gate, "s_union", "IE_union"),
                             ("p_union_off", Cm_union_all, "s_union", "IE_union")):
        df[col] = np.nan
        if ok.any():
            df.loc[ok, col] = V.pval(Cm, df.loc[ok, sc].to_numpy(float), df.loc[ok, tie].to_numpy(float))
    df["verified_gate"] = (~df.abstain) & (df.p_v_gate <= C.ALPHA_V)
    df["verified_off"] = df.p_v_off <= C.ALPHA_V
    df["verified_mask"] = df.p_mask <= C.ALPHA_V
    df["verified_transcend"] = df.credibility > thr_T
    df["verified_union_gate"] = (~df.abstain) & (df.p_union_gate <= C.ALPHA_V)
    df["verified_union_off"] = df.p_union_off <= C.ALPHA_V
    out = os.path.join(vdir(mod), f"{variant}_K{K}_s{seed}")
    df.to_csv(out + ".csv.gz", index=False)
    jdump({"n_C_minus_gate": int(len(Cm_gate)), "n_C_minus_all": int(len(Cm_all)), "n_C_minus_mask": int(len(Cm_mask)),
           "n_C_minus_union_gate": int(len(Cm_union_gate)),
           "C_minus_gate": Cm_gate.tolist(), "C_minus_all": Cm_all.tolist(), "C_minus_mask": Cm_mask.tolist(),
           "transcend_threshold": thr_T, "bounds": {f"{d.classes[a]}|{g}": v for (a, g), v in bounds.items()},
           "seconds": {"bounds": t_bounds, "calibration": sec_c, "test": sec_t, "total": time.time() - t0},
           "n_cal_att": len(att_c), "n_test_att": len(att_t),
           "sec_per_attribution": (sec_c + sec_t) / max(len(att_c) + len(att_t), 1)}, out + ".json")
    log(f"{mod} {variant} K{K} s{seed} done: C- gate {len(Cm_gate)} all {len(Cm_all)}; verified(gate) "
        f"{int(df[df.split == 'test'].verified_gate.sum())}/{int((df.split == 'test').sum())} {time.time() - t0:.0f}s")
    return {"n_test_att": len(att_t), "n_cal_att": len(att_c), "C_minus_gate": int(len(Cm_gate)), "seconds": time.time() - t0}


def job_verify_set(mod, seed, setname, log=say):
    """Verification of the attributions the 'cmt' model makes on one intervened test set, with the calibration
    (C-, comparator thresholds, Tian-Pearl terms) of the main job: the gate is not re-fitted after the intervention."""
    import json as _j
    t0 = time.time()
    C.K_CF = 10
    m = load_model(mod, seed, "cmt")
    d = m.d
    pr = np.load(os.path.join(pdir(mod), f"cmt_s{seed}.npz"))
    cal = _j.load(open(os.path.join(vdir(mod), f"cmt_K10_s{seed}.json")))
    inv = {c: i for i, c in enumerate(d.classes)}
    bounds = {(inv[k.split("|")[0]], k.split("|")[1]): v for k, v in cal["bounds"].items()}
    m.bounds = bounds
    donors = V.Donors(m, pr["fit"])
    rng = np.random.default_rng(sid("verify-set", mod, seed, setname))
    tabk = None if mod == "E1" else V.Tab(m)
    idx = set_index(mod)
    X, L = intervened(mod, setname)
    E = d.env[idx]
    P = pr["set:" + setname].astype(np.float32)
    nll = pr["nll:set:" + setname]
    att = V.attributions(m, P)
    gate = m.gate(P, nll, att)
    ck = None
    if mod == "E1":                                                                # resumable across chunks, record by record
        os.makedirs(os.path.join(vdir(mod), "sets"), exist_ok=True)
        ck = os.path.join(vdir(mod), "sets", f".ckpt_{setname}_s{seed}.pkl")
    rec, secs = _verify_rows(m, mod, X, L, E, P, att, donors, rng, 10, bounds, tabk, log, ckpt=ck)
    cor = V.correct(m, d.Y[idx], att)
    cred = V.credibility(m, P, att)
    per = periods(d)[idx]
    rows = []
    for j, ((r, a), rc) in enumerate(zip(att, rec)):
        stt, po, st = gate[(r, a)]
        rows.append({"mod": mod, "seed": seed, "variant": "cmt", "K": 10, "split": setname, "row": r, "record": int(idx[r]),
                     "label": d.classes[a], "a": a, "p_a": float(P[r, a]), "correct": bool(cor[j]), "period": per[r],
                     "credibility": float(cred[j]), "abstain": stt == "abstain", "p_ood": po,
                     "set": ";".join(map(str, st)), **(rc if rc else {"s_a": np.nan})})
    df = pd.DataFrame(rows)
    if len(df):
        ok = df.s_a.notna().to_numpy()
        for col, key, sc, tie in (("p_v_gate", "C_minus_gate", "s_a", "IE_best"), ("p_v_off", "C_minus_all", "s_a", "IE_best"),
                                  ("p_mask", "C_minus_mask", "s_mask", "occ_best")):
            df[col] = np.nan
            Cm = np.array(cal[key]) if len(cal[key]) else None
            if ok.any():
                df.loc[ok, col] = V.pval(Cm, df.loc[ok, sc].to_numpy(float), df.loc[ok, tie].to_numpy(float))
        df["verified_gate"] = (~df.abstain) & (df.p_v_gate <= C.ALPHA_V)
        df["verified_off"] = df.p_v_off <= C.ALPHA_V
        df["verified_mask"] = df.p_mask <= C.ALPHA_V
        df["verified_transcend"] = df.credibility > cal["transcend_threshold"]
    os.makedirs(os.path.join(vdir(mod), "sets"), exist_ok=True)
    df.to_csv(os.path.join(vdir(mod), "sets", f"cmt_{setname}_s{seed}.csv.gz"), index=False)
    log(f"{mod} set {setname} s{seed}: {len(att)} attributions, {secs:.0f}s")
    return {"n_att": len(att), "seconds": time.time() - t0}


def _measured(job_id):
    """Seconds of a finished job (WORK/done), else None."""
    import json
    f = os.path.join(WORK, "done", job_id + ".json")
    return float(json.load(open(f))["seconds"]) if os.path.exists(f) else None


# E1 sensitivity seeds (K, edge threshold, intervened sets): seed 20261208 as planned, plus every seed whose K = 20
# run fits one 10-min chunk (twice its measured K = 10 time below 540 s); seed 20261208 alone makes 10 test
# attributions (its validation-tuned thresholds stayed at 0.5)
def e1_sens_seeds():
    out = [SEEDS[0]]
    for s in SEEDS[1:]:
        t = _measured(f"ver_cmt_E1_K10_s{s}")
        if t is not None and 2 * t < 540:
            out.append(s)
    return out


def jobs():
    from causalmal_tracex.s5.datasets import set_names
    J = []
    M = "causalmal_tracex.s5.vjobs"
    est = {"E1": 200, "E2": 90, "E3": 30}                                        # measured: E1 25-480 s, E2 50-90 s, E3 11 s

    def est_of(mod, s, factor=1.0):                                              # E1: measured K = 10 time of the seed
        t = _measured(f"ver_cmt_{mod}_K10_s{s}") if mod == "E1" else None
        return max(est[mod], t * factor * 1.1) if t is not None else est[mod] * factor
    e1s = e1_sens_seeds()
    for s in SEEDS:                                                               # main verification, K = 10
        for mod in ("E2", "E3", "E1"):
            J.append({"id": f"ver_cmt_{mod}_K10_s{s}", "module": M, "fn": "job_verify", "args": [mod, s, "cmt", 10],
                      "est": est[mod], "after": [f"cmt_{mod}_s{s}"]})
    for s in SEEDS:                                                               # lambda ablations and graph ablations
        for mod in ("E2", "E3", "E1"):
            if mod == "E1" and s not in SEEDS[:2]:                                 # E1: 2 seeds (CPU budget)
                continue
            for v in ["cmt_noinv", "cmt_nocf"] + [g for g in GRAPHS_OF[mod] if mod != "E1" or g in ("g_full", "g_empty", "g_nolag")]:
                J.append({"id": f"ver_{v}_{mod}_K10_s{s}", "module": M, "fn": "job_verify", "args": [mod, s, v, 10],
                          "est": est_of(mod, s), "after": [f"{v}_{mod}_s{s}", f"ver_cmt_{mod}_K10_s{s}"]})
    for s in SEEDS:                                                               # K and edge-threshold sensitivity
        for mod in ("E2", "E3", "E1"):
            if mod == "E1" and s not in e1s:                                       # E1: sensitivity seeds (CPU budget)
                continue
            for K in (2, 5, 20):
                J.append({"id": f"ver_cmt_{mod}_K{K}_s{s}", "module": M, "fn": "job_verify", "args": [mod, s, "cmt", K],
                          "est": est_of(mod, s, K / 10 if mod == "E1" else (2 if K == 20 else 1)),
                          "after": [f"ver_cmt_{mod}_K10_s{s}"]})
            for w in ("w0.1", "w0.2", "w0.5"):
                J.append({"id": f"ver_{w}_{mod}_K10_s{s}", "module": M, "fn": "job_verify", "args": [mod, s, w, 10],
                          "est": est_of(mod, s), "after": [f"ver_cmt_{mod}_K10_s{s}"]})
    for s in SEEDS:                                                               # attributions under interventions (rate 0.5)
        for mod in ("E2", "E3", "E1"):
            if mod == "E1" and s not in e1s:                                       # E1: sensitivity seeds (CPU budget)
                continue
            for name in set_names(mod):
                fam = name.split("@")[0]
                if not name.endswith("@0.5") or fam.startswith("missing"):
                    continue
                J.append({"id": f"verset_{mod}_{name}_s{s}", "module": M, "fn": "job_verify_set", "args": [mod, s, name],
                          "est": {"E1": 150, "E2": 60, "E3": 30}[mod], "after": [f"ver_cmt_{mod}_K10_s{s}"]})
    return J
