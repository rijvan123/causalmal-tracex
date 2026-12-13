# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Modality datasets for the harness: arrays, labels, splits, environments, groups and the 5% time-stratified subset.

Every array is read from data/derived (built at S4 from the hashed raw files). Node groups (activity groups for E1,
Volatility plugins for E2, EMBER feature groups for E3) are the units of interventional attribution.
"""
import json
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ModalityData:
    name: str
    X: np.ndarray                       # E1: [N, T, d]; E2: [N, 55]; E3: [N, 2381]
    lengths: np.ndarray                 # E1 valid windows per record; ones for tabular
    Y: np.ndarray                       # E1 multi-hot [N, A]; E2/E3 class index [N]
    classes: list
    split: np.ndarray
    groups_id: np.ndarray               # group-aware unit (incident group, sample, report)
    env: np.ndarray                     # environment index (training-period year buckets)
    time_key: np.ndarray                # for time-stratified sub-sampling
    node_groups: dict                   # group name -> list of node (column or block) indices
    multilabel: bool
    meta: pd.DataFrame = field(repr=False, default=None)
    benign_class: int = -1               # E2: index of 'benign' (sufficiency donors), else -1
    feature_columns: list = field(default=None, repr=False)   # E1 window-feature names (channel of each count)
    class_category: dict = field(default=None, repr=False)    # E2: family -> category (derived category head)


def load_e1(derived, res):
    spec = json.load(open(os.path.join(derived, "e1", "e1_feature_spec.json")))
    X = np.load(os.path.join(derived, "e1", "e1_X_seq.npy"), mmap_mode="r")
    L = np.load(os.path.join(derived, "e1", "e1_lengths.npy"))
    tm = pd.read_csv(os.path.join(derived, "e1", "e1_trace_meta.csv"))
    sp = pd.read_csv(os.path.join(res, "splits", "e1_splits.csv"), dtype=str).fillna("")
    heads = json.load(open(os.path.join(res, "splits", "e1_label_space.json")))["heads"]
    inc = pd.read_csv(os.path.join(res, "e1", "d1_incidents.csv"), dtype=str).fillna("")
    meta = tm[["incident_id"]].merge(sp, on="incident_id", how="left").merge(inc[["incident_id", "date"]], on="incident_id")
    keep = (meta.usable == "1").to_numpy()
    Y = np.array([[int(h in s.split(";")) for h in heads] for s in meta.head_labels])
    years = pd.to_datetime(meta.date, format="mixed").dt.year.to_numpy()
    env = np.clip(years - 2020, 0, 6)
    groups = {}
    for j, g in enumerate(spec["col_group"]):
        groups.setdefault(g, []).append(j)
    groups.pop("recording", None)                                           # GP4: never an activity group
    return ModalityData("E1", np.asarray(X)[keep], L[keep], Y[keep], heads, meta.split.to_numpy()[keep],
                        meta.group_id.to_numpy()[keep], env[keep], years[keep] * 2 +
                        (pd.to_datetime(meta.date, format="mixed").dt.month.to_numpy()[keep] > 6), groups, True,
                        meta[keep].reset_index(drop=True), feature_columns=spec["columns"])


def load_e2(derived, res, target="family"):
    """S5: the E2 head attributes the family (15 malware families + benign; S4 decision D3, family attribution on
    E2 and E3); category and detection are derived by summing family probabilities (class_category)."""
    X = np.load(os.path.join(derived, "e2", "e2_X.npy"))
    m = pd.read_csv(os.path.join(derived, "e2", "e2_meta.csv"))
    g = json.load(open(os.path.join(derived, "e2", "e2_feature_groups.json")))
    feat = g["features"]
    groups = {p: [feat.index(c) for c in cols] for p, cols in g["groups"].items()}
    lab = m[target].astype(str)
    classes = sorted(lab.unique())
    Y = lab.map({c: i for i, c in enumerate(classes)}).to_numpy()
    yr = m.year.to_numpy()
    env = np.where(yr < 0, 0, np.digitize(yr, [2012, 2016, 2018, 2019]))        # benign records have no year
    tkey = np.where(yr < 0, m.split.map({"fit": 0, "validation": 1, "calibration": 2, "test": 3}).to_numpy(), yr)
    cat = m.groupby(target).category.first().astype(str).to_dict() if target != "category" else {c: c for c in classes}
    return ModalityData("E2", X, np.ones(len(X), int), Y, classes, m.split.to_numpy(), m.group_id.to_numpy(), env,
                        tkey, groups, False, m, benign_class=classes.index("benign") if "benign" in classes else -1,
                        class_category={c: cat[c] for c in classes})


def load_e3(derived, res):
    X = np.load(os.path.join(derived, "e3", "e3_X.npy"))
    m = pd.read_csv(os.path.join(derived, "e3", "e3_meta.csv"), dtype={"family_head": str})
    b = json.load(open(os.path.join(derived, "e3", "e3_feature_groups.json")))["groups"]
    groups = {k: list(range(*v)) for k, v in b.items()}
    classes = sorted(m.family_head.unique(), key=lambda s: (s == "other", s))
    Y = m.family_head.map({c: i for i, c in enumerate(classes)}).to_numpy()
    yr = pd.to_datetime(m.appeared_month, format="%Y-%m", errors="coerce").dt.year.fillna(2018).astype(int).to_numpy()
    env = np.digitize(yr, [2015, 2017, 2018])
    return ModalityData("E3", X, np.ones(len(X), int), Y, classes, m.split.to_numpy(), m.group_id.to_numpy(), env,
                        yr, groups, False, m)


def time_stratified_subset(d, share=0.05, seed=0, min_per_split=None):
    """Indices of a share of each (split, time stratum) cell, sampled by whole groups (5% dry-run subset)."""
    rng = np.random.default_rng(seed)
    out = []
    cells = pd.DataFrame({"i": np.arange(len(d.split)), "s": d.split, "t": d.time_key, "g": d.groups_id})
    for (_, _), c in cells.groupby(["s", "t"]):
        gs = c.g.unique()
        rng.shuffle(gs)
        take, n_target = [], max(1, int(round(share * len(c))))
        for gname in gs:
            if len(take) >= n_target:
                break
            take += c.i[c.g == gname].tolist()
        out += take
    idx = np.array(sorted(out))
    if min_per_split:
        for s, k in min_per_split.items():
            have = (d.split[idx] == s).sum()
            if have < k:
                extra = np.setdiff1d(np.flatnonzero(d.split == s), idx)
                idx = np.union1d(idx, rng.choice(extra, size=min(k - have, len(extra)), replace=False))
    return idx
