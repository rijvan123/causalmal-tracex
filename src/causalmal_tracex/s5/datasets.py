# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5 data access: modality loaders, split indices, test periods, D3 cross-source arrays and the intervened test
sets of every family and rate (E1 from the stored event-level sets; E2/E3 generated deterministically)."""
import functools
import json
import os

import numpy as np
import pandas as pd

from causalmal_tracex import interventions as iv
from causalmal_tracex.models.data import ModalityData, load_e1, load_e2, load_e3
from causalmal_tracex.s5.common import DERIVED, E1_AF, E1_MISS, E2_SETTINGS, E3_SETTINGS, RATES, S4RES, setting_name, sid


@functools.lru_cache(maxsize=3)
def load(mod):
    return {"E1": load_e1, "E2": load_e2, "E3": load_e3}[mod](DERIVED, S4RES)


def splits(d):
    return {s: np.flatnonzero(d.split == s) for s in ("fit", "validation", "calibration", "test")}


def periods(d):
    """Test-period label of every record ('' outside the test split).
    E1: half-years of the incident date (S4 temporal split); E2: year of the sample (benign test records carry no
    date: their 10-record groups are assigned to the three years in turn, a stated convention); E3: half-years of
    the 'appeared' month, with the 11 records of 2021 merged into 2020H2."""
    out = np.array([""] * len(d.split), dtype=object)
    te = d.split == "test"
    if d.name == "E1":
        sp = pd.read_csv(os.path.join(S4RES, "splits", "e1_splits.csv"), dtype=str).fillna("")
        tp = dict(zip(sp.incident_id, sp.test_period))
        out[te] = [tp.get(i, "") for i in d.meta.incident_id.to_numpy()[te]]
    elif d.name == "E2":
        yr = d.meta.year.to_numpy()
        out[te & (yr > 0)] = yr[te & (yr > 0)].astype(str)
        ben = np.flatnonzero(te & (yr < 0))
        gids = pd.Series(d.meta.group_id.to_numpy()[ben])
        code = gids.map({g: k % 3 for k, g in enumerate(sorted(gids.unique()))}).to_numpy()
        out[ben] = np.array(["2019", "2020", "2021"])[code]
    else:
        ym = d.meta.appeared_month.astype(str).to_numpy()
        for i in np.flatnonzero(te):
            y, m = int(ym[i][:4]), int(ym[i][5:7])
            out[i] = "2020H2" if y >= 2021 else f"{y}H{1 if m <= 6 else 2}"
    return out


PERIODS = {"E1": ["2025H1", "2025H2", "2026H1", "2026H2"], "E2": ["2019", "2020", "2021"],
           "E3": ["2019H1", "2019H2", "2020H1", "2020H2"]}


@functools.lru_cache(maxsize=1)
def d3():
    """D3 cross-source records (E1 window features, own key) restricted to the 78 head-labelled test records."""
    d = load("E1")
    X = np.load(os.path.join(DERIVED, "d3", "d3_X_seq.npy"))
    L = np.load(os.path.join(DERIVED, "d3", "d3_lengths.npy"))
    m = pd.read_csv(os.path.join(S4RES, "splits", "d3_cross_source.csv"), dtype=str).fillna("")
    keep = (m.cross_source_test == "1").to_numpy()
    Y = np.array([[int(h in s.split(";")) for h in d.classes] for s in m.head_labels])
    return X[keep], np.maximum(L[keep], 1), Y[keep], m[keep].reset_index(drop=True)


def set_names(mod):
    if mod == "E1":
        fams = [f"{f}:{v}" for f, v in E1_AF] + [f"missing:{u}:{m}" for u, m in E1_MISS]
    elif mod == "E2":
        fams = [setting_name(s) for s in E2_SETTINGS]
    else:
        fams = [setting_name(s) for s in E3_SETTINGS]
    return [f"{f}@{r}" for f in fams for r in RATES]


def family_of(name):
    s = name.split("@")[0]
    if s.startswith("missing"):
        return "nuisance"
    return s.split(":")[0]


@functools.lru_cache(maxsize=1)
def _e3_template():
    return iv.packer_template()


def _e3_bounds():
    b = json.load(open(os.path.join(DERIVED, "e3", "e3_feature_groups.json")))["groups"]
    return {k: tuple(v) for k, v in b.items()}


@functools.lru_cache(maxsize=3)
def set_index(mod):
    """Test records that every intervened set covers: all E1 and E3 test records; for E2 a fixed sample of 8,192 of
    the 40,954 test records, stratified by family and period (documented sub-sampling for the 40 E2 sets)."""
    d = load(mod)
    te = splits(d)["test"]
    if mod != "E2":
        return te
    per = periods(d)[te]
    rng = np.random.default_rng(20261208)
    strata = pd.Series(list(zip(d.Y[te], per)))
    take = []
    for _, grp in strata.groupby(strata):
        k = int(round(8192 * len(grp) / len(te)))
        take += rng.choice(grp.index.to_numpy(), size=min(k, len(grp)), replace=False).tolist()
    return np.sort(te[np.array(take)])


def intervened(mod, name, idx=None):
    """Intervened test array for set `name` (setting@rate). E1 -> (X [N, T, d], lengths); E2/E3 -> (X, ones).
    idx: test records (default: set_index(mod), in index order)."""
    d = load(mod)
    te = set_index(mod) if idx is None else np.asarray(idx)
    if mod == "E1":
        from causalmal_tracex.s5.e1_sets import load_set
        X, L, ids, _ = load_set(name)
        pos = {i: k for k, i in enumerate(ids)}
        rows = [pos[i] for i in d.meta.incident_id.to_numpy()[te]]
        return X[rows], L[rows]
    s, r = name.split("@")
    r = float(r)
    parts = s.split(":")
    X = np.asarray(d.X[te], np.float64).copy()
    rng = np.random.default_rng(sid(mod, s, r))
    if parts[0] == "missing":
        X, _ = iv.e2_missingness(X, d.node_groups, parts[1], parts[2], r, rng)
    elif mod == "E2" and parts[0] == "hiding":
        fit = splits(d)["fit"]
        ben = np.asarray(d.X[fit[d.Y[fit] == d.benign_class]], np.float64)
        X = iv.e2_hiding(X, d.node_groups, r, rng, ben, mode=parts[1])
    elif mod == "E3" and parts[0] == "packing":
        X = iv.e3_packing(X, _e3_bounds(), r, rng, _e3_template(), mode=parts[1])
    elif mod == "E3" and parts[0] == "header":
        X = iv.e3_header_tamper(X, _e3_bounds(), r, rng)
    else:
        raise ValueError(name)
    return X.astype(np.float32), np.ones(len(X), int)


def view(d, X, L):
    """A ModalityData that wraps an external array (intervened set or D3), so baselines can read it by index."""
    n = len(X)
    return ModalityData(d.name, X, L, np.zeros((n,) + d.Y.shape[1:], d.Y.dtype), d.classes, np.array(["test"] * n),
                        np.arange(n), np.zeros(n, int), np.zeros(n), d.node_groups, d.multilabel, None,
                        d.benign_class, d.feature_columns, d.class_category)
