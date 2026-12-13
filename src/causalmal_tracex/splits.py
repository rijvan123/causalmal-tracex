# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Splits: temporal (all modalities), cross-source (D1 -> D3), realistic base-rate streams, group-aware.

E1 label space: parent ATT&CK v20.1 techniques with >= 5 training-period incidents (author decision at the S4
pause); other labels are kept in the metadata but get no head. Base-rate streams: test records with the positive
class sub-sampled by whole groups to prevalence pi in {1%, 5%, 10%}, R streams per pi (E2: malicious vs benign;
E1: each head technique vs the rest, limited by the number of test incidents without it).
"""
import json
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd

PIS = (0.01, 0.05, 0.10)
R_STREAMS = 20
SEED = 20261208
MIN_HEAD = 5


def parent_labels(s):
    return sorted({t.split(".")[0] for t in str(s).split(";") if t})


def streams(y, groups, pi, R, rng):
    """R index arrays: all negatives (or as many as the positives allow) + positives sampled by whole groups."""
    y = np.asarray(y).astype(int)
    neg = np.flatnonzero(y == 0)
    pos_groups = pd.Series(np.flatnonzero(y == 1)).groupby(np.asarray(groups)[y == 1]).apply(list)
    n_pos_target = int(round(pi / (1 - pi) * len(neg)))
    out = []
    for _ in range(R):
        order = rng.permutation(len(pos_groups))
        chosen = []
        for k in order:
            if len(chosen) >= n_pos_target:
                break
            chosen += pos_groups.iloc[k]
        chosen = chosen[:max(n_pos_target, 1)]
        out.append(np.sort(np.r_[neg, chosen]).astype(int))
    return out, n_pos_target


def main():
    res, derived = sys.argv[1:3]
    rng = np.random.default_rng(SEED)
    out = os.path.join(res, "splits")
    # ---------------- E1 (D1): temporal, group-aware; head label space
    inc = pd.read_csv(os.path.join(res, "e1", "d1_incidents.csv"), dtype=str).fillna("")
    tm = pd.read_csv(os.path.join(derived, "e1", "e1_trace_meta.csv"))
    inc = inc.merge(tm[["incident_id", "n_events"]], on="incident_id")
    inc["usable"] = (inc.n_events > 0).astype(int)
    inc["parents"] = inc.techniques_v20_1.map(lambda s: ";".join(parent_labels(s)))
    trainp = inc[(inc.split != "test") & (inc.usable == 1)]
    cnt = Counter(t for s in trainp.parents for t in s.split(";") if t)
    heads = sorted(t for t, n in cnt.items() if n >= MIN_HEAD)
    inc["head_labels"] = inc.parents.map(lambda s: ";".join(t for t in s.split(";") if t in heads))
    inc[["incident_id", "split", "test_period", "group_id", "usable", "techniques_v20_1", "parents", "head_labels"]] \
        .to_csv(os.path.join(out, "e1_splits.csv"), index=False)
    json.dump({"rule": f"parent technique with >= {MIN_HEAD} training-period incidents", "heads": heads,
               "train_counts": {t: cnt[t] for t in heads}}, open(os.path.join(out, "e1_label_space.json"), "w"), indent=1)
    # E1 base-rate streams per head technique (test incidents)
    te = inc[(inc.split == "test") & (inc.usable == 1)].reset_index(drop=True)
    e1_streams = {}
    for t in heads:
        y = te.head_labels.map(lambda s: t in s.split(";")).astype(int).to_numpy()
        if y.sum() == 0:
            continue
        for pi in PIS:
            S, npos = streams(y, te.group_id.to_numpy(), pi, R_STREAMS, rng)
            e1_streams[f"{t}@{pi}"] = {"n_pos_target": npos, "n_pos_available": int(y.sum()),
                                       "streams": [te.incident_id[s].tolist() for s in S]}
    json.dump(e1_streams, open(os.path.join(out, "e1_base_rate_streams.json"), "w"))
    # ---------------- cross-source (D1 -> D3): shared head techniques only
    d3 = pd.read_csv(os.path.join(derived, "d3", "d3_meta.csv"), dtype=str).fillna("")
    d3["parents"] = d3.techniques_v20_1.map(lambda s: ";".join(parent_labels(s)))
    d3["head_labels"] = d3.parents.map(lambda s: ";".join(t for t in s.split(";") if t in heads))
    d3["cross_source_test"] = (d3.head_labels != "").astype(int)
    d3.to_csv(os.path.join(out, "d3_cross_source.csv"), index=False)
    # ---------------- E2 (D2): temporal + base-rate streams (malicious vs benign, whole samples)
    m2 = pd.read_csv(os.path.join(derived, "e2", "e2_meta.csv"))
    m2[["record_id", "split", "group_id", "malicious", "category", "family", "year"]] \
        .to_csv(os.path.join(out, "e2_splits.csv"), index=False)
    te2 = m2[m2.split == "test"].reset_index(drop=True)
    e2_streams = {}
    for pi in PIS:
        S, npos = streams(te2.malicious.to_numpy(), te2.group_id.to_numpy(), pi, R_STREAMS, rng)
        e2_streams[str(pi)] = {"n_pos_target": npos, "streams": [te2.record_id[s].tolist() for s in S]}
    json.dump(e2_streams, open(os.path.join(out, "e2_base_rate_streams.json"), "w"))
    # ---------------- E3 (D4)
    m3 = pd.read_csv(os.path.join(derived, "e3", "e3_meta.csv"), dtype=str)
    m3[["record_id", "split", "group_id", "family", "family_head", "seen_in_training", "appeared_month"]] \
        .to_csv(os.path.join(out, "e3_splits.csv"), index=False)
    summ = {"e1_heads": len(heads), "e1_heads_list": heads,
            "e1_test_incidents_with_head_label": int((te.head_labels != "").sum()), "e1_test_incidents": len(te),
            "e1_split_usable": inc[inc.usable == 1].split.value_counts().to_dict(),
            "e1_stream_sets": len(e1_streams),
            "e1_streams_pos_shortfall": {k: [v["n_pos_target"], v["n_pos_available"]] for k, v in e1_streams.items()
                                         if v["n_pos_available"] < v["n_pos_target"]},
            "d3_cross_source_test_records": int(d3.cross_source_test.sum()),
            "d3_head_techniques_covered": sorted({t for s in d3.head_labels for t in s.split(";") if t}),
            "e2_stream_positives": {k: v["n_pos_target"] for k, v in e2_streams.items()},
            "e2_test_benign": int((te2.malicious == 0).sum())}
    json.dump(summ, open(os.path.join(out, "splits_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1)[:3000])


if __name__ == "__main__":
    main()
