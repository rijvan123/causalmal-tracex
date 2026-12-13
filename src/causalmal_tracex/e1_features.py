# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""E1 activity traces (Algorithm 1, lines 5-8): pseudonymised events -> 60-s windows of evidence features.

Per window (S2 design parameters): log1p counts per (channel, event ID) for a training-only vocabulary plus one
'other' bucket per channel; 16 field statistics; 7 gap/tamper flags (clearing event, logging-configuration change,
silence in each of 4 channels, timestamp inconsistency); 4 channel-absence indicators.
d1 = sum_c (V_c + 1) + 16 + 7 + 4. Windows that the detector marks as tampered keep their flags but their activity
features are set to zero (excluded from attribution inputs, Algorithm 1 line 7).
"""
import json
import os

import numpy as np
import pandas as pd

from causalmal_tracex.e1_parse import CH_NAMES, GROUPS, activity_group

WINDOW_MS = 60_000                       # Delta = 60 s (S2)
TS_MIN = int(np.datetime64("2000-01-01", "s").astype(np.int64)) * 1000   # plausible timestamp range
TS_MAX = int(np.datetime64("2027-12-31", "s").astype(np.int64)) * 1000
ANTIFORENSIC_SET = {0: [1102], 1: [104, 7035], 2: [2, 4, 16, 23, 26], 3: [4103, 4104, 4105, 4106]}  # S2 fixed set
FIELD_STATS = [  # (name, activity group) — the 16 field statistics of S2
    ("n_images", "process_execution"), ("n_parent_child", "process_execution"), ("n_users", "logon_privilege"),
    ("n_logon_types", "logon_privilege"), ("n_dest_ips", "network"), ("n_dest_ports", "network"),
    ("n_file_paths", "file"), ("n_registry_keys", "registry"), ("n_modules_drivers", "module_driver_load"),
    ("n_services_tasks", "service_task"), ("n_cmd_hashes", "script_command"), ("cmd_len_mean", "script_command"),
    ("cmd_len_max", "script_command"), ("cmd_entropy_mean", "script_command"),
    ("signed_share", "module_driver_load"), ("events_per_s", "other")]
FLAGS = ["flag_clearing", "flag_logging_config", "flag_silence_security", "flag_silence_system",
         "flag_silence_sysmon", "flag_silence_powershell", "flag_time_inconsistency"]
ABSENCE = ["absent_security", "absent_system", "absent_sysmon", "absent_powershell"]
SILENCE_EXPECTED = 20                    # flag a zero run if (median rate while active) x (live windows) >= 20 events
TIME_TOL_MS = 2_000                      # record-order vs time-order tolerance (timestamp inconsistency)


class FeatureSpec:
    """Column layout of an E1 window vector and the activity group of every column."""

    def __init__(self, vocab, T):
        self.vocab = {int(c): [int(e) for e in v] for c, v in vocab.items()}  # channel -> sorted event IDs
        self.T = int(T)
        self.columns, self.col_group = [], []
        self.count_index = {}                                                    # (ch, eid) -> column
        for ch in range(4):
            for eid in self.vocab[ch]:
                self.count_index[(ch, eid)] = len(self.columns)
                self.columns.append(f"cnt_{CH_NAMES[ch]}_{eid}")
                self.col_group.append(GROUPS[activity_group(ch, eid)])
            self.count_index[(ch, "other")] = len(self.columns)
            self.columns.append(f"cnt_{CH_NAMES[ch]}_other")
            self.col_group.append("other")
        self.stat_start = len(self.columns)
        for name, grp in FIELD_STATS:
            self.columns.append(name)
            self.col_group.append(grp)
        self.flag_start = len(self.columns)
        self.columns += FLAGS + ABSENCE
        self.col_group += ["recording"] * (len(FLAGS) + len(ABSENCE))           # GP4: recording, never an activity
        self.d = len(self.columns)

    def to_json(self, path):
        json.dump({"vocab": self.vocab, "T": self.T, "columns": self.columns, "col_group": self.col_group,
                   "d1": self.d}, open(path, "w"), indent=1)

    @staticmethod
    def from_json(path):
        j = json.load(open(path))
        return FeatureSpec(j["vocab"], j["T"])


def load_incident_events(oids, events_dir):
    """Concatenate the event tables of one incident's log files, time-ordered, plausible timestamps only."""
    parts = [pd.read_parquet(os.path.join(events_dir, o + ".parquet")) for o in oids]
    ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(ev):
        ev = ev[(ev.ts >= TS_MIN) & (ev.ts <= TS_MAX)]
        ev = ev.sort_values(["ts", "ch", "rec"], kind="stable").reset_index(drop=True)
    return ev


def time_inconsistent(ev):
    """Events whose time is earlier than an event with a lower record ID of the same host and channel."""
    if not len(ev):
        return np.zeros(0, dtype=bool)
    out = np.zeros(len(ev), dtype=bool)
    for _, idx in ev.groupby(["host", "ch"]).indices.items():
        sub = ev.iloc[idx]
        order = np.argsort(sub.rec.to_numpy(), kind="stable")
        ts = sub.ts.to_numpy()[order]
        runmax = np.maximum.accumulate(ts)
        bad = ts < (runmax - TIME_TOL_MS)
        out[idx[order[bad]]] = True
    return out


def window_features(ev, spec, collected=None):
    """Events of one incident -> (X [T_i, d1] float32, meta). collected: channels present before any intervention
    (absence indicators describe what was collected, not what survived)."""
    d = spec.d
    if not len(ev):
        return np.zeros((0, d), np.float32), {"t0": None, "n_windows_total": 0, "trimmed": 0, "tampered": []}
    w_all = ((ev.ts.to_numpy() - ev.ts.min()) // WINDOW_MS).astype(np.int64)
    W = int(w_all.max()) + 1
    # choose at most T consecutive windows with the most events (ties: earliest)
    per_w = np.bincount(w_all, minlength=W)
    if W > spec.T:
        cs = np.concatenate([[0], np.cumsum(per_w)])
        sums = cs[spec.T:] - cs[:-spec.T]
        start = int(np.argmax(sums))
    else:
        start = 0
    Tn = min(W, spec.T)
    keep = (w_all >= start) & (w_all < start + Tn)
    e = ev[keep].reset_index(drop=True)
    w = w_all[keep] - start
    X = np.zeros((Tn, d), np.float32)
    # (a) counts per (channel, event ID) and 'other' per channel
    ch = e.ch.to_numpy().astype(int)
    eid = e.eid.to_numpy().astype(int)
    col = np.array([spec.count_index.get((c, i), spec.count_index[(c, "other")]) for c, i in zip(ch, eid)], dtype=int) \
        if len(e) else np.zeros(0, int)
    np.add.at(X, (w, col), 1.0)
    X[:, :spec.stat_start] = np.log1p(X[:, :spec.stat_start])
    # (b) 16 field statistics per window
    s0 = spec.stat_start
    if len(e):
        e = e.assign(w=w, pc=np.where((e.par != "") & (e.img != ""), e.par + ">" + e.img, ""))
        g = e.groupby("w")

        def nuniq(colname, valid):
            v = e[valid]
            return v.groupby("w")[colname].nunique()
        series = [nuniq("img", e.img != ""), nuniq("pc", e.pc != ""), nuniq("usr", e.usr != ""),
                  nuniq("lt", e["lt"] >= 0), nuniq("dip", e.dip != ""), nuniq("dpt", e.dpt >= 0),
                  nuniq("fil", e.fil != ""), nuniq("reg", e.reg != ""), nuniq("mod", e["mod"] != ""),
                  nuniq("svc", e.svc != ""), nuniq("cmd", e.cmd != "")]
        for k, sr in enumerate(series):
            X[sr.index.to_numpy(dtype=int), s0 + k] = np.log1p(sr.to_numpy(dtype=float))
        ec = e[e.clen > 0]
        if len(ec):
            cm = ec.groupby("w")
            mean_len, max_len, mean_ent = cm.clen.mean(), cm.clen.max(), cm.cent.mean()
            X[mean_len.index.to_numpy(dtype=int), s0 + 11] = np.log1p(mean_len.to_numpy(dtype=float))
            X[max_len.index.to_numpy(dtype=int), s0 + 12] = np.log1p(max_len.to_numpy(dtype=float))
            X[mean_ent.index.to_numpy(dtype=int), s0 + 13] = mean_ent.to_numpy(dtype=float)
        sg = e[e.sgn >= 0].groupby("w").sgn.mean()
        X[sg.index.to_numpy(dtype=int), s0 + 14] = sg.to_numpy(dtype=float)
        X[:, s0 + 15] = np.log1p(np.bincount(w, minlength=Tn) / 60.0)
    # (c) 7 gap/tamper flags
    f0 = spec.flag_start
    present_all = np.array([(ev.ch == c).any() for c in range(4)]) if collected is None else np.array(collected)
    tampered = np.zeros(Tn, bool)
    if len(e):
        clr = e.clr.to_numpy() == 1
        X[np.unique(w[clr]), f0 + 0] = 1.0
        X[np.unique(w[e.cfg.to_numpy() == 1]), f0 + 1] = 1.0
        cnt_c = np.zeros((Tn, 4))
        np.add.at(cnt_c, (w, ch), 1.0)
        for c in range(4):
            if not present_all[c]:
                continue
            others = np.delete(cnt_c, c, axis=1).sum(1) > 0                      # host still logging elsewhere
            act_w = (cnt_c.sum(1) > 0)
            base = np.median(cnt_c[act_w, c]) if act_w.any() else 0.0           # robust rate while the host is active
            if base <= 0:
                continue                                                          # bursty channel: silence not testable
            zero = cnt_c[:, c] == 0
            i = 0
            while i < Tn:                                                         # zero runs of channel c
                if not zero[i]:
                    i += 1
                    continue
                j = i
                while j < Tn and zero[j]:
                    j += 1
                live = others[i:j].sum()
                if base * live >= SILENCE_EXPECTED:                               # Poisson P(0 | live) <= e^-20
                    X[i:j, f0 + 2 + c] = np.where(others[i:j], 1.0, 0.0)
                i = j
        ti = time_inconsistent(e) | ((e.tsx.to_numpy() == 1) & (ch == 0))         # order breaks; 4616 clock change
                                                                                   # (Sysmon 2 stays activity: file group)
        X[np.unique(w[ti]), f0 + 6] = 1.0
        # tampered windows: silence, time inconsistency, or before a clearing while the cleared channel is empty
        tampered |= X[:, f0 + 2:f0 + 7].max(1) > 0
        for wc, cc in zip(w[clr], e.clr_ch.to_numpy()[clr]):
            if cc >= 0:
                tampered[:wc] |= cnt_c[:wc, cc] == 0
    # (d) 4 absence indicators (channel never collected for this incident)
    X[:, f0 + 7:f0 + 11] = (~present_all).astype(np.float32)[None, :]
    X[tampered, :f0] = 0.0                                                         # exclude tampered windows' activity
    meta = {"t0": int(ev.ts.min()) + start * WINDOW_MS, "n_windows_total": W, "trimmed": int(W > spec.T),
            "start_window": start, "n_events_kept": int(keep.sum()), "n_events_total": int(len(ev)),
            "tampered": np.flatnonzero(tampered).tolist()}
    return X, meta


def aggregate(X):
    """Incident-level vector for tabular models: mean, max and sum of each window feature (3 x d1)."""
    if len(X) == 0:
        return np.zeros(3 * (X.shape[1] if X.ndim == 2 else 0), np.float32)
    return np.concatenate([X.mean(0), X.max(0), X.sum(0)]).astype(np.float32)
