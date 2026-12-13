# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Supplementary S5 analyses: learned graphs and edge stability across seeds against the tactic-order prior
(Fig. 10a), learning curves, per-technique / per-family / per-plugin results, seed variance and the near-duplicate
analysis. Every value is 'measured'."""
import os

import numpy as np
import pandas as pd
import torch

from causalmal_tracex.s5.analysis import Preds, _mf1, label
from causalmal_tracex.s5.common import RES, SEEDS, WORK, say
from causalmal_tracex.s5.datasets import load, splits
from causalmal_tracex.s5.train import load_model, mpath

TACTIC_RANK = {"process_execution": 0, "script_command": 1, "process_access_injection": 2, "module_driver_load": 2,
               "service_task": 3, "registry": 3, "file": 3, "wmi_pipes": 3, "logon_privilege": 3, "network": 4,
               "logging_sensor_control": 5, "other": 6}


def sdir(*p):
    q = os.path.join(RES, "supplementary", *p)
    os.makedirs(q, exist_ok=True)
    return q


def graph_edges(mod, variant="cmt"):
    """Group-level edges (g -> h if any node of g has an edge into a node of h; lag edges separately) per seed."""
    rows, node_rows = [], []
    for s in SEEDS:
        if not os.path.exists(mpath(mod, variant, s)):
            continue
        m = load_model(mod, s, variant, calibrate=False)
        A = (m.mech.adjacency() > 0).detach().numpy()                                # A[j, i]: i -> j
        n = m.n_nodes
        grp = np.full(n, "recording" if mod == "E1" else "", dtype=object)
        for g, nodes in m.node_of_group.items():                                      # E3: one block node per group
            grp[nodes] = g
        for kind, sl in (("contemporaneous", slice(0, n)), ("lag-one", slice(n, 2 * n))):
            if sl.start >= A.shape[1]:
                continue
            Ak = A[:, sl]
            j_, i_ = np.nonzero(Ak)
            for i, j in zip(i_, j_):
                node_rows.append({"modality": mod, "seed": s, "kind": kind, "src_node": int(i), "dst_node": int(j),
                                  "src_group": grp[i], "dst_group": grp[j]})
            pairs = pd.Series([(grp[i], grp[j]) for i, j in zip(i_, j_)]).value_counts()
            for (g, h), c in pairs.items():
                rows.append({"modality": mod, "seed": s, "kind": kind, "src_group": g, "dst_group": h, "n_node_edges": int(c)})
    return pd.DataFrame(rows), pd.DataFrame(node_rows)


def graph_stability(mod):
    ge, ne = graph_edges(mod)
    if not len(ge):
        return pd.DataFrame(), ge, ne
    ns = ge.seed.nunique()
    st = ge.groupby(["kind", "src_group", "dst_group"]).agg(seeds_present=("seed", "nunique"),
                                                            node_edges_mean=("n_node_edges", "mean")).reset_index()
    st["stability"] = st.seeds_present / ns
    st["modality"] = mod
    if mod == "E1":
        r = st.src_group.map(TACTIC_RANK).fillna(7), st.dst_group.map(TACTIC_RANK).fillna(7)
        st["prior_relation"] = np.where(st.src_group == st.dst_group, "within group",
                                        np.where(r[0] < r[1], "forward in tactic order",
                                                 np.where(r[0] == r[1], "same tactic rank", "against tactic order")))
        st.loc[st.src_group.eq("recording") | st.dst_group.eq("recording"), "prior_relation"] = "recording flags"
    # node-level Jaccard stability between seed pairs
    jac = []
    keys = {s: set(zip(g.kind, g.src_node, g.dst_node)) for s, g in ne.groupby("seed")}
    ss = sorted(keys)
    for a in range(len(ss)):
        for b in range(a + 1, len(ss)):
            u = keys[ss[a]] | keys[ss[b]]
            jac.append(len(keys[ss[a]] & keys[ss[b]]) / len(u) if u else np.nan)
    st["node_edge_jaccard_mean_over_seed_pairs"] = float(np.nanmean(jac)) if jac else np.nan
    st["source"] = "measured"
    return st, ge, ne


def learning_curves():
    rows = []
    for mod in ("E1", "E2", "E3"):
        for s in SEEDS:
            p = mpath(mod, "cmt", s)
            if not os.path.exists(p):
                continue
            h = torch.load(p, weights_only=False).get("history") or {}
            be = torch.load(p, weights_only=False).get("best_epoch", -1)
            for blk in ("head", "mech"):
                for r in h.get(blk, []):
                    rows.append({"modality": mod, "seed": s, "block": blk, "best_epoch": be, **r})
    return pd.DataFrame(rows)


def per_class(mod, best_bl):
    pr = Preds(mod, ["cmt", best_bl])
    d, S = pr.d, pr.S
    te = S["test"]
    Y = d.Y[te]
    rows = []
    W = np.ones((1, len(te)), np.float32)
    for m in pr.models:
        f1s = []
        for s in pr.seeds_of[m]:
            P = pr.get(m, s, "test")
            if mod == "E1":
                from causalmal_tracex.s5.metrics import macro_f1_ml
                _, f1 = macro_f1_ml(W, Y, (P >= pr.tau[(m, s)][None]).astype(np.int8))
            else:
                from causalmal_tracex.s5.metrics import macro_f1_mc
                _, f1 = macro_f1_mc(W, Y, P.argmax(1), len(d.classes))
            f1s.append(f1[0])
        f1s = np.vstack(f1s)
        for c, cls in enumerate(d.classes):
            n = int(Y[:, c].sum()) if mod == "E1" else int((Y == c).sum())
            if n == 0:
                continue
            rows.append({"modality": mod, "model": m, "label": label(m, mod), "class": cls, "n_test": n,
                         "f1_mean": float(np.nanmean(f1s[:, c])), "f1_sd": float(np.nanstd(f1s[:, c], ddof=1)),
                         "source": "measured"})
    return pd.DataFrame(rows)


def per_group_verification(mod):
    from causalmal_tracex.s5.vanalysis import load_ver
    df = load_ver(mod)
    if not len(df):
        return pd.DataFrame()
    te = df[(df.split == "test") & df.s_a.notna()]
    rows = []
    for g, x in te.groupby("g_best"):
        rows.append({"modality": mod, "group": g, "n_best": len(x), "share_best": len(x) / len(te),
                     "cited_share": float(te.cited.str.split(";").map(lambda c: g in c).mean()),
                     "IE_mean": x.IE_best.mean(), "PN_mean": x.PN.mean(), "PS_mean": x.PS.mean(), "Inv_mean": x.Inv.mean(),
                     "s_a_mean": x.s_a.mean(), "verified_gate_share": x.verified_gate.mean(),
                     "verified_off_share": x.verified_off.mean(), "source": "measured"})
    return pd.DataFrame(rows)


def seed_variance():
    rows = []
    for mod in ("E1", "E2", "E3"):
        f = os.path.join(RES, "attribution", f"{mod}_attribution_metrics.csv")
        if not os.path.exists(f):
            continue
        a = pd.read_csv(f)
        a = a[a.metric.isin(["macro_f1", "roc_auc", "tpr_fpr1"]) & ~a.set.str.contains("@", na=False)]
        for _, r in a.iterrows():
            v = np.array([float(x) for x in str(r.seed_values).split(";") if x not in ("", "nan")])
            if len(v) < 2:
                continue
            rows.append({"modality": mod, "set": r.set, "model": r.model, "metric": r.metric, "seeds": len(v),
                         "mean": v.mean(), "sd": v.std(ddof=1), "min": v.min(), "max": v.max(),
                         "cv": v.std(ddof=1) / v.mean() if v.mean() else np.nan, "source": "measured"})
    return pd.DataFrame(rows)


def near_duplicates(mod, best_bl):
    """Test records whose nearest training (fit) record is closer than 1% of the median test-to-fit nearest-
    neighbour distance (standardised signed-log features); macro-F1 with and without them (seed means)."""
    from sklearn.neighbors import NearestNeighbors
    from causalmal_tracex.models.cmt import signed_log
    d = load(mod)
    S = splits(d)
    Xf = signed_log(np.nan_to_num(np.asarray(d.X[S["fit"]], np.float64)))
    Xt = signed_log(np.nan_to_num(np.asarray(d.X[S["test"]], np.float64)))
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    nn = NearestNeighbors(n_neighbors=1).fit((Xf - mu) / sd)
    dist, _ = nn.kneighbors((Xt - mu) / sd)
    dist = dist[:, 0]
    thr = 0.01 * np.median(dist)
    near = dist <= thr
    pr = Preds(mod, ["cmt", best_bl])
    Y = d.Y[S["test"]]
    rows = []
    for m in pr.models:
        for name, keep in (("all test records", np.ones(len(Y), bool)), ("without near-duplicates", ~near),
                           ("near-duplicates only", near)):
            if keep.sum() == 0:
                continue
            W = np.ones((1, int(keep.sum())), np.float32)
            v = [_mf1(mod, W, Y[keep], pr.get(m, s, "test")[keep], None)[0] for s in pr.seeds_of[m]]
            rows.append({"modality": mod, "model": m, "label": label(m, mod), "subset": name, "n": int(keep.sum()),
                         "share_near_duplicates": float(near.mean()), "threshold": float(thr),
                         "macro_f1_mean": float(np.mean(v)), "macro_f1_sd": float(np.std(v, ddof=1)), "source": "measured"})
    return pd.DataFrame(rows)


def run_all(best_bl, log=say):
    out = sdir()
    G = []
    for mod in ("E1", "E2", "E3"):
        st, ge, ne = graph_stability(mod)
        if len(st):
            G.append(st)
            ge.to_csv(os.path.join(out, f"graph_group_edges_by_seed_{mod}.csv"), index=False)
    if G:
        pd.concat(G, ignore_index=True).to_csv(os.path.join(out, "graph_edge_stability.csv"), index=False)
    learning_curves().to_csv(os.path.join(out, "learning_curves.csv"), index=False)
    pd.concat([per_class(m, best_bl[m]) for m in ("E1", "E2", "E3")], ignore_index=True) \
        .to_csv(os.path.join(out, "per_technique_family_results.csv"), index=False)
    pd.concat([per_group_verification(m) for m in ("E1", "E2", "E3")], ignore_index=True) \
        .to_csv(os.path.join(out, "per_group_plugin_verification.csv"), index=False)
    seed_variance().to_csv(os.path.join(out, "seed_variance.csv"), index=False)
    pd.concat([near_duplicates(m, best_bl[m]) for m in ("E2", "E3")], ignore_index=True) \
        .to_csv(os.path.join(out, "near_duplicate_analysis.csv"), index=False)
    log("supplementary analyses done")
