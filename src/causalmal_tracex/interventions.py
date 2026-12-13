# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Intervention families (prompt Section 2.5; S3 equation (10) do(x_S = tau_a(x_S))).

Two kinds of operator:
  * nuisance missingness — visible loss (the collector or acquisition tool reports it): cells become NaN and the
    mask is known; MCAR, MAR (depends on an always-observed volume) and MNAR (depends on the hidden value itself);
  * anti-forensic do-operators — invisible change of the evidence: E1 events are removed, silenced or re-timed
    before windowing, so only the gap/tamper detector can notice them; E2/E3 values are pushed or replaced.
Every operator takes an intensity r in {0.1, 0.3, 0.5, 0.7, 0.9} (share of the targeted evidence affected) and a
numpy Generator; parameters never depend on the label. select_matched() picks the intervened records at the same
rate in every label stratum (intervention-leakage control, prompt 'Intervention leakage'); the same operators with
benign causes (log rotation, size limits, service restarts, collector outages) are applied to benign records.
"""
import numpy as np
import pandas as pd

RATES = (0.1, 0.3, 0.5, 0.7, 0.9)
MECHANISMS = ("MCAR", "MAR", "MNAR")
MAR_SLOPE = 2.0                                     # logistic slope on the standardised covariate (MAR, MNAR)
FILE_CREATE_EIDS = (11, 15, 2)                      # Sysmon FileCreate, FileCreateStreamHash, FileCreateTime
FILE_EVENT_EIDS = (2, 11, 15, 23, 26)               # file events moved by simulated timestomping
CLEAR_EID = {0: 1102, 1: 104, 2: 104, 3: 104}       # Security 1102; other channels report 104 in System
CFG_EVENT = {0: (0, 4719), 1: (1, 7040), 2: (2, 16), 3: (1, 7040)}  # (channel, event) left by a visible switch-off


# --------------------------------------------------------------------------------------------- record selection
def select_matched(labels, rho, rng, exact=False):
    """Records to intervene, at the same rate rho in every label stratum. Default: independent Bernoulli(rho) draws
    (rates matched in expectation). exact=True fixes round(rho * n_s) per stratum; that coupling makes cross-validated
    artefact-only AUCs fall below 0.5 (anti-learning), so the leakage check uses the Bernoulli form."""
    labels = np.asarray(labels)
    if not exact:
        return rng.random(len(labels)) < rho
    sel = np.zeros(len(labels), bool)
    for s in np.unique(labels):
        idx = np.flatnonzero(labels == s)
        k = int(round(rho * len(idx)))
        sel[rng.choice(idx, size=k, replace=False)] = True
    return sel


def _calibrated_probs(z, rate, slope=MAR_SLOPE):
    """Logistic selection probabilities with mean exactly `rate` (bisection on the intercept)."""
    z = np.asarray(z, float)
    if z.size == 0:
        return z
    sd = z.std()
    zs = (z - z.mean()) / sd if sd > 0 else np.zeros_like(z)
    lo, hi = -30.0, 30.0
    for _ in range(60):
        mid = (lo + hi) / 2
        p = 1 / (1 + np.exp(-(mid + slope * zs)))
        lo, hi = (mid, hi) if p.mean() < rate else (lo, mid)
    return p


def unit_mask(values, covariate, mech, rate, rng):
    """Which units are lost: MCAR uniform; MAR logistic in an observed covariate; MNAR logistic in the value."""
    n = len(values)
    if mech == "MCAR":
        p = np.full(n, rate)
    elif mech == "MAR":
        p = _calibrated_probs(covariate, rate)
    elif mech == "MNAR":
        p = _calibrated_probs(values, rate)
    else:
        raise ValueError(mech)
    return rng.random(n) < p


# --------------------------------------------------------------------------------------------- E1 nuisance (visible)
def e1_missingness(X, length, spec, unit, mech, rate, rng):
    """X [T, d1] of one incident -> (X with NaN cells, mask). Units: cells, event_types, windows, channels.
    Activity columns only: the recording block (flags, absence) and the observed volume column events_per_s stay."""
    X = X.copy()
    T = int(length)
    act = np.arange(spec.flag_start)
    act = act[act != spec.stat_start + 15]                                     # events_per_s = MAR covariate
    vol = X[:T, spec.stat_start + 15]
    M = np.zeros_like(X, dtype=bool)
    if T == 0:
        return X, M
    if unit == "cells":
        vals = X[:T][:, act].ravel()
        cov = np.repeat(vol, len(act))
        lost = unit_mask(vals, cov, mech, rate, rng).reshape(T, len(act))
        M[np.arange(T)[:, None], act[None, :]] = lost
    elif unit == "windows":
        lost = unit_mask(X[:T][:, act].sum(1), np.r_[vol[0], vol[:-1]], mech, rate, rng)   # MAR: previous volume
        M[np.flatnonzero(lost)[:, None], act[None, :]] = True
    elif unit in ("event_types", "channels"):
        cnt_cols = [c for c in act if c < spec.stat_start]
        if unit == "event_types":
            units = [[c] for c in cnt_cols]
        else:
            units = [[spec.count_index[k] for k in spec.count_index if k[0] == ch] for ch in range(4)]
        vals = np.array([X[:T][:, u].sum() for u in units])
        cov = np.array([X[:T][:, [c for c in cnt_cols if c not in u]].sum() for u in units])  # MAR: other columns
        lost = unit_mask(vals, cov, mech, rate, rng)
        for u, l_ in zip(units, lost):
            if l_:
                M[:T, u] = True
    else:
        raise ValueError(unit)
    X[M] = np.nan
    return X, M


# --------------------------------------------------------------------------------------------- E1 anti-forensic
def _quantile_time(ts, q):
    return float(np.quantile(ts, q)) if len(ts) else 0.0


def e1_clear(ev, rate, rng, keep_event=True, channel=None):
    """T1685.005: remove every event of the cleared channel before the clearing time; the clearing time is the
    `rate` quantile of that channel's event times (so the share destroyed equals rate, independent of the label).
    keep_event: add the clearing record (Security 1102 or System 104) at the clearing time."""
    chans = sorted(ev.ch.unique().tolist())
    c = int(channel) if channel is not None else int(rng.choice(chans))
    sub = ev.ch.to_numpy() == c
    t_c = _quantile_time(ev.ts.to_numpy()[sub], rate)
    kill = sub & (ev.ts.to_numpy() < t_c)
    out = ev[~kill]
    added = 0
    if keep_event:
        row = _synthetic_row(ev, t_c, 0 if c == 0 else 1, CLEAR_EID[c], clr=1, clr_ch=c)
        out = pd.concat([out, row], ignore_index=True)
        added = 1
    return _resort(out), {"family": "log_clearing", "channel": c, "t_rel": _rel(ev, t_c), "n_removed": int(kill.sum()),
                          "n_added": added, "variant": "keep_event" if keep_event else "remove_event"}


def e1_disable(ev, rate, rng, scope="channel", visible=False):
    """T1685.001 / T1685 / T1690: silence a channel, a provider or specific event types from a switch-off time on;
    the switch-off time is the (1 - rate) quantile of the target's event times (share silenced = rate)."""
    ts, ch = ev.ts.to_numpy(), ev.ch.to_numpy()
    if scope == "channel":
        c = int(rng.choice(sorted(np.unique(ch))))
        tgt = ch == c
        target = f"channel:{c}"
    elif scope == "provider":
        provs = ev.prov.value_counts()
        p = provs.index[rng.integers(len(provs))]
        tgt = ev.prov.to_numpy() == p
        c = int(ev.ch[tgt].iloc[0])
        target = f"provider:{p}"
    elif scope == "event_types":
        types = ev.groupby(["ch", "eid"]).size()
        k = max(1, int(round(0.25 * len(types))))                            # a quarter of the event types
        pick = types.index[rng.choice(len(types), size=k, replace=False)]
        key = pd.MultiIndex.from_arrays([ev.ch, ev.eid])
        tgt = key.isin(pick)
        c = int(pick[0][0])
        target = "event_types:" + ",".join(f"{a}/{b}" for a, b in pick[:5])
    else:
        raise ValueError(scope)
    t_s = _quantile_time(ts[tgt], 1 - rate)
    kill = tgt & (ts >= t_s)
    out = ev[~kill]
    added = 0
    if visible:
        cc, ee = CFG_EVENT[c]
        out = pd.concat([out, _synthetic_row(ev, t_s, cc, ee, cfg=1)], ignore_index=True)
        added = 1
    return _resort(out), {"family": "logging_disabled", "scope": scope, "target": target, "t_rel": _rel(ev, t_s),
                          "n_removed": int(kill.sum()), "n_added": added, "variant": "visible" if visible else "silent"}


def e1_file_delete(ev, rate, rng, logged=False):
    """T1070.004: remove the file-creation artefacts (Sysmon 11, 15, 2) of a share `rate` of the dropped files;
    logged: add a Sysmon 23 FileDelete record after the last creation artefact of each deleted file."""
    cre = (ev.ch == 2) & ev.eid.isin(FILE_CREATE_EIDS) & (ev.fil != "")
    paths = ev.fil[cre].unique()
    if len(paths) == 0:
        return ev, {"family": "file_deletion", "n_files": 0, "n_removed": 0, "n_added": 0}
    k = int(round(rate * len(paths)))
    gone = set(rng.choice(paths, size=k, replace=False)) if k else set()
    kill = cre & ev.fil.isin(gone)
    out = ev[~kill]
    added = 0
    if logged and gone:
        last = ev[kill].groupby("fil").ts.max()
        rows = [_synthetic_row(ev, t + 1, 2, 23, fil=f) for f, t in last.items()]
        out = pd.concat([out] + rows, ignore_index=True)
        added = len(rows)
    return _resort(out), {"family": "file_deletion", "n_files": len(paths), "n_deleted": k, "n_removed": int(kill.sum()),
                          "n_added": added, "variant": "logged" if logged else "unlogged"}


def e1_timestomp(ev, rate, rng, max_shift_s=30 * 86400, min_shift_s=3600):
    """T1070.006 (simulated only): shift the time of a share `rate` of file events by a random signed offset
    (1 h to 30 d) while their record IDs keep their order, so the timestamp-inconsistency detector can flag them."""
    fe = np.flatnonzero(((ev.ch == 2) & ev.eid.isin(FILE_EVENT_EIDS)).to_numpy())
    k = int(round(rate * len(fe)))
    out = ev.copy()
    if k:
        pick = rng.choice(fe, size=k, replace=False)
        shift = rng.uniform(min_shift_s, max_shift_s, size=k) * rng.choice([-1, 1], size=k) * 1000
        out.loc[pick, "ts"] = (out.loc[pick, "ts"].to_numpy() + shift).astype(np.int64)
    return _resort(out), {"family": "timestomp", "n_file_events": int(len(fe)), "n_shifted": k, "n_removed": 0, "n_added": 0}


def _synthetic_row(ev, t, ch, eid, clr=0, clr_ch=-1, cfg=0, fil=""):
    """One counterfactual record (labelled synthetic in 'prov') with the incident's main host."""
    host = ev.host.mode().iloc[0] if len(ev) else ""
    rec = {c: ev[c].iloc[0] if len(ev) else 0 for c in ev.columns}
    rec.update({"ts": int(t), "ch": ch, "eid": eid, "grp": 10, "rec": int(ev.rec.max()) + 1 if len(ev) else 0,
                "host": host, "img": "", "par": "", "usr": "", "lt": -1, "dip": "", "dpt": -1, "fil": fil, "fdir": 0,
                "reg": "", "mod": "", "sgn": -1, "svc": "", "cmd": "", "clen": 0, "cent": 0.0, "clr": clr,
                "clr_ch": clr_ch, "cfg": cfg, "tsx": 0, "prov": "counterfactual"})
    return pd.DataFrame([rec]).astype(ev.dtypes.to_dict())


def _resort(ev):
    return ev.sort_values(["ts", "ch", "rec"], kind="stable").reset_index(drop=True)


def _rel(ev, t):
    lo, hi = ev.ts.min(), ev.ts.max()
    return float((t - lo) / (hi - lo)) if hi > lo else 0.0


# --------------------------------------------------------------------------------------------- E2 (memory)
E2_HIDING_PLUGINS = ("psxview", "malfind", "ldrmodules")     # cross-view, injection and module-list indicators


def e2_missingness(X, groups, unit, mech, rate, rng):
    """Visible loss in E2/E3 records: unit 'features' (cells) or 'groups' (plugin or feature groups)."""
    X = X.copy()
    M = np.zeros_like(X, dtype=bool)
    vol = np.log1p(np.abs(X)).sum(1)                                             # observed record size (MAR)
    if unit == "features":
        lost = unit_mask(np.log1p(np.abs(X)).ravel(), np.repeat(vol, X.shape[1]), mech, rate, rng)
        M = lost.reshape(X.shape)
    elif unit == "groups":
        for cols in groups.values():
            gv = np.log1p(np.abs(X[:, cols])).sum(1)
            M[unit_mask(gv, vol, mech, rate, rng)[:, None] & np.isin(np.arange(X.shape[1]), cols)[None, :]] = True
    else:
        raise ValueError(unit)
    X[M] = np.nan
    return X, M


def e2_hiding(X, groups, rate, rng, benign_ref, mode="tamper"):
    """T1014 / T1055 / T1055.012 / T1564: push cross-view, injection and module-list indicators a share `rate` of the
    way towards a benign reference record drawn from the training benign records (tamper), or drop those plugin
    groups (mode 'drop': failed acquisition, NaN)."""
    X = X.copy()
    cols = [c for p in E2_HIDING_PLUGINS for c in groups[p]]
    if mode == "tamper":
        ref = benign_ref[rng.integers(len(benign_ref), size=len(X))][:, cols]
        X[:, cols] = X[:, cols] + rate * (ref - X[:, cols])
    elif mode == "drop":
        lost = rng.random((len(X), len(E2_HIDING_PLUGINS))) < rate
        for j, p in enumerate(E2_HIDING_PLUGINS):
            X[np.ix_(lost[:, j], groups[p])] = np.nan
    return X


# --------------------------------------------------------------------------------------------- E3 (static file)
def packer_template(n_features=2381):
    """EMBER v2 values of a UPX-style stub for the strings, section and import groups (feature hashing as in EMBER:
    sklearn FeatureHasher, murmurhash3 seed 0). Only those three groups are used."""
    from sklearn.feature_extraction import FeatureHasher
    v = np.zeros(n_features, np.float32)
    # strings (104): numstrings, avlength, printabledist(96), printables, entropy, paths, urls, registry, MZ
    s0 = 512
    v[s0 + 0], v[s0 + 1] = 40.0, 6.0
    v[s0 + 2:s0 + 98] = 1.0 / 96
    v[s0 + 98], v[s0 + 99], v[s0 + 100:s0 + 104] = 240.0, 6.5, 0.0
    # section (255): 5 general + 5 x 50 hashed pairs (EMBER SectionInfo)
    sec = [("UPX0", 0, 0.0, 450560, ["MEM_EXECUTE", "MEM_READ", "MEM_WRITE", "CNT_UNINITIALIZED_DATA"]),
           ("UPX1", 290816, 7.92, 290816, ["MEM_EXECUTE", "MEM_READ", "MEM_WRITE", "CNT_INITIALIZED_DATA"]),
           (".rsrc", 4096, 4.1, 4096, ["MEM_READ", "MEM_WRITE", "CNT_INITIALIZED_DATA"])]
    q0 = 512 + 104 + 10 + 62
    v[q0:q0 + 5] = [3, 1, 0, 2, 3]
    fh50 = FeatureHasher(50, input_type="pair")
    v[q0 + 5:q0 + 55] = fh50.transform([[(n, s) for n, s, _, _, _ in sec]]).toarray()[0]
    v[q0 + 55:q0 + 105] = fh50.transform([[(n, e) for n, _, e, _, _ in sec]]).toarray()[0]
    v[q0 + 105:q0 + 155] = fh50.transform([[(n, vs) for n, _, _, vs, _ in sec]]).toarray()[0]
    v[q0 + 155:q0 + 205] = FeatureHasher(50, input_type="string").transform([["UPX1"]]).toarray()[0]
    v[q0 + 205:q0 + 255] = FeatureHasher(50, input_type="string").transform([["MEM_EXECUTE", "MEM_READ", "MEM_WRITE"]]).toarray()[0]
    # imports (1280): 256 hashed libraries + 1024 hashed library:function
    i0 = q0 + 255
    libs, funcs = ["kernel32.dll"], ["kernel32.dll:" + f for f in ("LoadLibraryA", "GetProcAddress", "VirtualProtect",
                                                                     "VirtualAlloc", "VirtualFree", "ExitProcess")]
    v[i0:i0 + 256] = FeatureHasher(256, input_type="string").transform([libs]).toarray()[0]
    v[i0 + 256:i0 + 1280] = FeatureHasher(1024, input_type="string").transform([funcs]).toarray()[0]
    return v


E3_PACK_GROUPS = ("strings", "section", "imports")


def e3_packing(X, bounds, rate, rng, template, mode="replace"):
    """T1027.002 / T1027: replace (or mask) a share `rate` of the features of the string, section and import groups
    with the UPX-style template values."""
    X = X.copy()
    cols = np.concatenate([np.arange(*bounds[g]) for g in E3_PACK_GROUPS])
    pick = rng.random((len(X), len(cols))) < rate
    rows, cc = np.nonzero(pick)
    if mode == "replace":
        X[rows, cols[cc]] = template[cols[cc]]
    else:
        X[rows, cols[cc]] = np.nan
    return X


def e3_header_tamper(X, bounds, rate, rng):
    """Header tampering: a share `rate` of records get a random link time-stamp and zeroed version fields."""
    X = X.copy()
    h0, h1 = bounds["header"]
    sel = rng.random(len(X)) < rate
    X[sel, h0] = rng.uniform(0, 2 ** 32 - 1, size=sel.sum())                   # COFF timestamp
    X[np.ix_(sel, np.arange(h0 + 51, h1))] = 0.0                                # 11 version and size fields
    return X


# --------------------------------------------------------------------------------------------- specification table
def specification_table():
    """Supplementary Table S7 (draft): one row per family and variant."""
    R = "0.1, 0.3, 0.5, 0.7, 0.9"
    rows = [
        ("Missingness (nuisance)", "-", "E1", "MCAR, MAR, MNAR over cells, event types, windows, channels (visible: NaN + mask)", R,
         "collector buffer loss, outages, filters", "MAR covariate: observed volume (events per s, previous window, other columns); MNAR: own value; logistic slope 2 with calibrated intercept"),
        ("Missingness (nuisance)", "-", "E2, E3", "MCAR, MAR, MNAR over features and plugin/feature groups (NaN + mask)", R,
         "failed or partial acquisition", "MAR covariate: record size sum log(1+|x|)"),
        ("Log clearing", "T1685.005", "E1", "remove all events of one channel before the clearing time; keep or remove 1102/104", R,
         "log rotation, size limit (remove variant); administrator clearing (keep variant)", "clearing time = rate quantile of the channel's event times"),
        ("Logging disabled or modified", "T1685.001, T1685, T1690", "E1", "silence a channel, a provider or 25% of event types from the switch-off time; silent or visible (4719 / Sysmon 16 / 7040)", R,
         "service restart, collector outage", "switch-off time = (1 - rate) quantile of the target's event times"),
        ("File deletion", "T1070.004", "E1", "remove Sysmon 11/15/2 artefacts of a share of dropped files; unlogged or logged (Sysmon 23)", R,
         "temporary-file clean-up", "E3: a deleted file has no record (stated limit)"),
        ("Timestomping (simulated)", "T1070.006", "E1", "shift a share of Sysmon file events by +-U(1 h, 30 d), record IDs unchanged", R,
         "clock drift, time-zone errors", "detector: record order vs time order per host and channel (2 s tolerance)"),
        ("Memory hiding", "T1014, T1055, T1055.012, T1564", "E2", "push psxview, malfind, ldrmodules features a share of the way to a benign training record (tamper) or drop those plugin groups (missing)", R,
         "plugin failure, smear in live acquisition", "benign reference = random training benign record"),
        ("Packing and obfuscation", "T1027.002, T1027", "E3", "replace (or mask) a share of string, section and import features with UPX-style template values", R,
         "legitimate packers and installers", "template from EMBER feature hashing (sklearn FeatureHasher)"),
        ("Header tampering", "T1027 (related)", "E3", "random COFF time-stamp and zeroed version fields in a share of records", R,
         "build tools that zero time-stamps", "11 numeric header fields"),
        ("Replay (real incidents)", "legacy labels mapped to v20.1", "E1", "remove what the recorded action destroyed: channel events before 1102/104; channel after it was disabled; creation artefacts of deleted files", "as recorded",
         "-", "times from the forwarded logs; n fixed at S4"),
        ("Semi-synthetic injection", "technique of the donor incident", "E1", "insert the activity windows of a single-technique incident into a background trace without that technique, at a random offset", "1 donor segment per record",
         "-", "true cause = injected windows and their activity groups")]
    return pd.DataFrame(rows, columns=["family", "attack_v20_1_basis", "modality", "operator", "intensities",
                                       "benign_causes_matched", "parameters"])
