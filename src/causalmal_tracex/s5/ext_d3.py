# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""D3 cross-source records under the E1 intervention families (S4 Table 2: 'E1 families at S5, same generator and
rates'). The D3 host files (re-fetched at commit d9d40ef1, SHA-256 checked) are parsed again with a new key
(kappa_ext_s5; window features depend only on counts and numbers of distinct pseudonyms, so they do not depend on the
key; the identity check against the S4 arrays is part of the output). The 9 event-level anti-forensic settings and
the 12 window-level missingness settings are applied at rates 0.1-0.9 with the generator of the D1 sets; the
intervention seed depends only on (setting, rate, record). Predictions: the causal model and LightGBM (R0), all 5
seeds. Every value is 'measured'.

Usage: python -I ext_d3.py build <d3_dir> | predict | analyse
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from causalmal_tracex import interventions as iv  # noqa: E402
from causalmal_tracex.d3_build import RAW_PREFIX, parse_zip  # noqa: E402
from causalmal_tracex.e1_features import FeatureSpec, window_features  # noqa: E402
from causalmal_tracex.e1_intervene import apply_setting  # noqa: E402
from causalmal_tracex.e1_parse import COLUMNS, EventParser  # noqa: E402
from causalmal_tracex.e1_parse_all import load_key  # noqa: E402
from causalmal_tracex.s5.common import DERIVED, E1_AF, E1_MISS, KEYS, RATES, RES, S4RES, SEEDS, WORK, WORK_SETS, sid  # noqa: E402

OUT = os.path.join(WORK_SETS, "d3_sets")
OUTR = os.path.join(RES, "external")


def _save(name, ids, Xs, extra=None):
    L = np.array([len(x) for x in Xs])
    np.savez_compressed(os.path.join(OUT, name + ".npz"), X=np.concatenate(Xs) if L.sum() else np.zeros((0, 72)),
                        lengths=L, ids=np.array(ids))
    if extra is not None:
        pd.DataFrame(extra).to_csv(os.path.join(OUT, name + "_footprints.csv"), index=False)


def load_set(name, T=240):
    z = np.load(os.path.join(OUT, name + ".npz"))
    L, Xf = z["lengths"], z["X"]
    X = np.zeros((len(L), T, Xf.shape[1] if Xf.ndim == 2 else 72), np.float32)
    o = 0
    for r, l_ in enumerate(L):
        X[r, :l_] = Xf[o:o + l_]
        o += l_
    return X, np.maximum(L, 1), z["ids"]


def build(d3_root):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(OUTR, exist_ok=True)
    spec = FeatureSpec.from_json(os.path.join(DERIVED, "e1", "e1_feature_spec.json"))
    ep = EventParser(load_key(KEYS, "kappa_ext_s5.bin"))
    meta_dir = os.path.join(d3_root, "datasets", "atomic", "_metadata")
    evs, ids = [], []
    for fn in sorted(os.listdir(meta_dir)):                                      # same order and rules as S4 d3_build
        if not fn.startswith("SDWIN"):
            continue
        md = yaml.safe_load(open(os.path.join(meta_dir, fn)))
        zips = [f.get("link", "") for f in (md.get("files") or []) if str(f.get("type", "")).lower() == "host"]
        parts = []
        for link in zips:
            local = os.path.join(d3_root, link.replace(RAW_PREFIX, ""))
            if os.path.exists(local):
                parts.append(parse_zip(local, ep)[0])
        ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
        if not len(ev):
            continue
        evs.append(ev.sort_values(["ts", "ch", "rec"], kind="stable").reset_index(drop=True))
        ids.append(md.get("id"))
    # identity check against the S4 arrays (all D3 records)
    X4 = np.load(os.path.join(DERIVED, "d3", "d3_X_seq.npy"))
    L4 = np.load(os.path.join(DERIVED, "d3", "d3_lengths.npy"))
    m4 = pd.read_csv(os.path.join(DERIVED, "d3", "d3_meta.csv"), dtype=str)
    same_ids = list(m4.record_id) == list(ids)
    diffs = []
    Xc = []
    for j, ev in enumerate(evs):
        X, _ = window_features(ev, spec)
        Xc.append(X.astype(np.float32))
        if same_ids:
            diffs.append(float(np.abs(X - X4[j, :L4[j]]).max()) if len(X) == L4[j] else np.inf)
    check = {"records": len(evs), "same_ids_and_order": same_ids, "max_abs_diff": float(max(diffs)) if diffs else None,
             "records_identical": int(sum(d <= 1e-5 for d in diffs))}
    # cross-source test records (78) and their interventions
    cs = pd.read_csv(os.path.join(S4RES, "splits", "d3_cross_source.csv"), dtype=str).fillna("")
    keep = set(cs[cs.cross_source_test == "1"].record_id)
    sel = [j for j, i in enumerate(ids) if i in keep]
    sid_ = [ids[j] for j in sel]
    _save("clean@0", sid_, [Xc[j] for j in sel])
    for fam, var in E1_AF:
        for r in RATES:
            Xs, fps = [], []
            for j in sel:
                ev = evs[j]
                collected = [bool((ev.ch == c).any()) for c in range(4)]
                rng = np.random.default_rng(sid("D3", fam, var, r, ids[j]))
                ev1, fp = apply_setting(ev, fam, var, r, rng)
                X1, _ = window_features(ev1, spec, collected=collected)
                Xs.append(X1.astype(np.float32))
                fps.append({"record_id": ids[j], "rate": r, "n_events": int(len(ev)), "n_events_after": int(len(ev1)),
                            **{k: v for k, v in fp.items() if np.isscalar(v)}})
            _save(f"{fam}:{var}@{r}", sid_, Xs, fps)
    for u, mch in E1_MISS:
        for r in RATES:
            Xs = []
            for j in sel:
                rng = np.random.default_rng(sid("D3", "missing", u, mch, r, ids[j]))
                X1, _ = iv.e1_missingness(Xc[j], len(Xc[j]), spec, u, mch, r, rng)
                Xs.append(X1.astype(np.float32))
            _save(f"missing:{u}:{mch}@{r}", sid_, Xs)
    check.update({"cross_source_records": len(sel), "sets": 1 + len(E1_AF) * len(RATES) + len(E1_MISS) * len(RATES),
                  "events_cross_source": int(sum(len(evs[j]) for j in sel)), "seconds": time.time() - t0})
    json.dump(check, open(os.path.join(OUTR, "D3_rebuild_identity_check.json"), "w"), indent=1)
    print(json.dumps(check))


def set_list():
    return ["clean@0"] + [f"{f}:{v}@{r}" for f, v in E1_AF for r in RATES] + \
        [f"missing:{u}:{m}@{r}" for u, m in E1_MISS for r in RATES]


def predict():
    import pickle
    from causalmal_tracex.s5.datasets import load
    from causalmal_tracex.s5.train import load_model, mpath, tab
    from causalmal_tracex.s5.datasets import view
    d = load("E1")
    os.makedirs(os.path.join(WORK, "d3sets"), exist_ok=True)
    names = set_list()
    data = {n: load_set(n) for n in names}
    for s in SEEDS:
        f = os.path.join(WORK, "d3sets", f"cmt_s{s}.npz")
        if not os.path.exists(f):
            m = load_model("E1", s, "cmt", calibrate=False)
            out = {}
            for n in names:
                X, L, _ = data[n]
                idx = np.arange(len(X))
                out["P:" + n] = m.predict_proba(idx, X, L).astype(np.float32)
                out["nll:" + n] = m.record_nll(idx, X, L).astype(np.float32)
            np.savez_compressed(f, **out)
        f = os.path.join(WORK, "d3sets", f"LightGBM_s{s}.npz")
        if not os.path.exists(f):
            lg = pickle.load(open(mpath("E1", "lgbm", s).replace(".pt", ".pkl"), "rb"))
            out = {}
            for n in names:
                X, L, _ = data[n]
                V = tab(view(d, X, L), np.arange(len(X)))
                cols = []
                for a, mdl in enumerate(lg["models"]):
                    cols.append(mdl.predict_proba(V)[:, 1] if mdl is not None else np.full(len(V), lg["prior"][a]))
                out["P:" + n] = np.column_stack(cols).astype(np.float32)
            np.savez_compressed(f, **out)
        print("predicted seed", s, flush=True)


def analyse():
    from causalmal_tracex.s5 import metrics as MT
    from causalmal_tracex.s5.datasets import d3, load
    from causalmal_tracex.s5.tamper import changed
    from sklearn.metrics import average_precision_score, f1_score
    d = load("E1")
    X3, L3, Y3, m3 = d3()
    names = set_list()
    _, _, ids = load_set("clean@0")
    order = {i: k for k, i in enumerate(m3.record_id)}
    rows_y = np.array([order[i] for i in ids])
    Y = Y3[rows_y]
    has = Y.sum(0) > 0
    rows = []
    for s in SEEDS:
        for model in ("cmt", "LightGBM"):
            z = np.load(os.path.join(WORK, "d3sets", f"{model}_s{s}.npz"))
            tau = 0.5
            if model == "cmt":
                from causalmal_tracex.s5.train import load_model
                tau = load_model("E1", s, "cmt", calibrate=False).tau[None, :]
            for n in names:
                P = z["P:" + n]
                ap = float(np.mean([average_precision_score(Y[:, a], P[:, a]) for a in np.flatnonzero(has)]))
                f1 = float(f1_score(Y, P >= tau, average="macro", zero_division=0))
                rows.append({"seed": s, "model": model, "set": n, "family": n.split(":")[0].split("@")[0],
                             "rate": float(n.split("@")[1]), "macro_f1": f1, "mean_ap": ap, "n_records": len(Y),
                             "source": "measured"})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTR, "D3_interventions_attribution_by_seed.csv"), index=False)
    g = df.groupby(["model", "set", "family", "rate"])
    summ = g.agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"), mean_ap_mean=("mean_ap", "mean"),
                 mean_ap_sd=("mean_ap", "std")).reset_index()
    summ.to_csv(os.path.join(OUTR, "D3_interventions_attribution_summary.csv"), index=False)
    # cross-source gap and tamper detection: mechanism NLL of changed records vs their clean D3 copies (rate 0.5)
    Xc, Lc, _ = load_set("clean@0")
    det = []
    for fam in sorted(set(f for f, _ in E1_AF)):
        pos, neg = {s: [] for s in SEEDS}, {s: [] for s in SEEDS}
        for f, v in E1_AF:
            if f != fam:
                continue
            n = f"{f}:{v}@0.5"
            X1, L1, _ = load_set(n)
            c = changed(X1, Xc, L1, Lc)
            for s in SEEDS:
                z = np.load(os.path.join(WORK, "d3sets", f"cmt_s{s}.npz"))
                pos[s].append(z["nll:" + n][c])
                neg[s].append(z["nll:clean@0"][c])
        for s in SEEDS:
            p, q = np.concatenate(pos[s]), np.concatenate(neg[s])
            if len(p) and len(q):
                y = np.r_[np.ones(len(p)), np.zeros(len(q))]
                r = MT.delong(y, np.r_[p, q])
                det.append({"family": fam, "seed": s, "n_changed": len(p), "auc": r["auc"], "ci_low": max(r["lo"], 0),
                            "ci_high": min(r["hi"], 1), "source": "measured"})
            else:
                det.append({"family": fam, "seed": s, "n_changed": 0, "auc": np.nan, "source": "measured"})
    pd.DataFrame(det).to_csv(os.path.join(OUTR, "D3_tamper_detection_by_seed.csv"), index=False)
    print(summ[summ.rate.isin([0.0, 0.5])].groupby(["model", "family"]).macro_f1_mean.mean().round(3).to_string())
    print(pd.DataFrame(det).groupby("family").auc.mean().round(3).to_string())


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2])
    elif sys.argv[1] == "predict":
        predict()
    else:
        analyse()
