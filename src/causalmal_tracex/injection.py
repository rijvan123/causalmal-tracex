# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Semi-synthetic injection protocol (known cause; prompt Sections 1 and 2.5).

Donor: a D1 incident with exactly one ATT&CK v20.1 technique label; its densest run of at most L = 30 one-minute
windows is the technique-labelled activity segment. Background: an incident of the same split whose labels share no
technique or parent technique with the donor, with no recorded clearing or logging-configuration event, and whose
collected channels include the donor's (no channel appears only with the injection). D1 has no benign Windows
traces, so backgrounds are 'relative-benign' (benign with respect to the injected technique; author decision).
The segment is shifted to a random offset inside the background's kept window range; donor host pseudonyms are
mapped to the background host and donor record IDs are aligned to the background's record order, so the injection
creates no time-order artefact. Ground truth: injected windows and the activity groups of the injected events.
"""
import numpy as np
import pandas as pd

from causalmal_tracex.e1_features import WINDOW_MS, window_features
from causalmal_tracex.e1_parse import CH_NAMES, GROUPS

L_MAX = 30                                   # windows in a donor segment
M_BACKGROUNDS = 3                            # backgrounds per donor


def parent(t):
    return t.split(".")[0]


def donor_segment(ev, L=L_MAX):
    w = ((ev.ts.to_numpy() - ev.ts.min()) // WINDOW_MS).astype(np.int64)
    W = int(w.max()) + 1
    per = np.bincount(w, minlength=W)
    n = min(L, W)
    cs = np.concatenate([[0], np.cumsum(per)])
    start = int(np.argmax(cs[n:] - cs[:-n])) if W > n else 0
    keep = (w >= start) & (w < start + n)
    seg = ev[keep].copy()
    seg["ts"] = seg.ts - (ev.ts.min() + start * WINDOW_MS)                         # relative to segment start
    return seg.reset_index(drop=True), n


def true_cause_groups(seg, k=3):
    cnt = seg.grp.value_counts()
    cnt = cnt[cnt.index != GROUPS.index("other")]
    return [GROUPS[int(g)] for g in cnt.index[:k]]


def inject(bg, seg, n_win, t0_bg, n_bg_windows, rng):
    """Background events + donor segment. The donor's active windows are mapped, in order, onto a random run of the
    background's active windows (within-window offsets kept), so the injection adds no empty window and leaves the
    background's window pattern unchanged; donor windows beyond the background's active run follow it directly."""
    W = WINDOW_MS
    bw = (bg.ts.to_numpy() - t0_bg) // W
    A = np.unique(bw[(bw >= 0) & (bw < n_bg_windows)])
    dw = seg.ts.to_numpy() // W
    D = np.unique(dw)
    k = int(rng.integers(0, max(len(A) - len(D), 0) + 1)) if len(A) else 0
    target = list(A[k:k + len(D)])
    while len(target) < len(D):                                                   # short background: extend
        target.append((target[-1] + 1) if target else 0)
    wmap = dict(zip(D.tolist(), target))
    t_off = t0_bg + int(target[0]) * W
    d = seg.copy()
    d["ts"] = t0_bg + np.array([wmap[x] for x in dw], dtype=np.int64) * W + (seg.ts.to_numpy() - dw * W)
    host = bg.host.mode().iloc[0] if len(bg) else ""
    d["host"] = host
    d["_donor"] = 1
    b = bg.copy()
    b["_donor"] = 0
    ev = pd.concat([b, d], ignore_index=True).sort_values(["ts", "ch", "_donor"], kind="stable").reset_index(drop=True)
    # donor record IDs: the record ID of the last background event of the same host and channel (no order artefact)
    for (_, _), idx in ev.groupby(["host", "ch"]).indices.items():
        sub = ev.loc[idx]
        r = sub.rec.where(sub._donor == 0)
        ev.loc[idx, "rec"] = r.ffill().fillna(r.min() if r.notna().any() else 0).astype(np.int64).to_numpy()
    return ev.drop(columns="_donor"), (t_off, [int(x) for x in target])


def build(inc, load_events, spec, split, rng, labels_col="techniques_v20_1", meta=None):
    """All semi-synthetic records of one split -> (list of X arrays, DataFrame of ground truth)."""
    sub = inc[(inc.split == split)].copy()
    sub["labs"] = sub[labels_col].fillna("").map(lambda x: [t for t in x.split(";") if t])
    if meta is not None:
        m = meta.set_index("incident_id")
        sub = sub[sub.incident_id.map(m.n_events).fillna(0).astype(int) > 0]
        clean = (sub.incident_id.map(m.n_clearing_1102).fillna(0).astype(int) == 0) & \
                (sub.incident_id.map(m.n_clearing_104).fillna(0).astype(int) == 0) & \
                (sub.incident_id.map(m.n_logging_cfg).fillna(0).astype(int) == 0)
        sub["bg_ok"] = clean.to_numpy()
        sub["chans"] = sub.incident_id.map(m.channels_present).fillna("").astype(str)
        sub["vol"] = (sub.incident_id.map(m.n_events_kept) / sub.incident_id.map(m.n_windows_kept).clip(lower=1)).fillna(0)
    donors = sub[sub.labs.map(len) == 1]
    Xs, rows = [], []
    for d in donors.itertuples():
        a = d.labs[0]
        dev = load_events(d)
        if not len(dev):
            continue
        seg, n_win = donor_segment(dev)
        dch = set(seg.ch.astype(int).unique().tolist())
        cand = sub[(sub.incident_id != d.incident_id) & sub.bg_ok &
                   sub.labs.map(lambda L: all(parent(t) != parent(a) for t in L)) &
                   sub.chans.map(lambda c: dch <= {CH_NAMES.index(x) for x in str(c).split(";") if x in CH_NAMES})]
        if not len(cand):
            continue
        # volume matching (revision 3 after the P6 origin check): backgrounds whose mean events per kept window is
        # closest to the donor segment's, so the injection does not create a volume jump of its own
        dv = len(seg) / max(n_win, 1)
        lr = np.abs(np.log((cand.vol.to_numpy() + 1e-9) / dv))
        near = cand.iloc[np.argsort(lr, kind="stable")[:max(M_BACKGROUNDS * 3, 9)]]
        for b in near.sample(n=min(M_BACKGROUNDS, len(near)), random_state=int(rng.integers(2**31))).itertuples():
            bev = load_events(b)
            Xb, mb = window_features(bev, spec)
            ev, (t_off, tw) = inject(bev, seg, n_win, mb["t0"], len(Xb), rng)
            collected = [bool((bev.ch == c).any()) for c in range(4)]
            X, mx = window_features(ev, spec, collected=collected)
            shift = int((mb["t0"] - mx["t0"]) // WINDOW_MS)                       # background vs record window origin
            inj = [w + shift for w in tw if 0 <= w + shift < len(X)]
            w0 = inj[0] if inj else 0
            rows.append({"record_id": f"SS-{split[:3]}-{len(rows):04d}", "split": split, "donor": d.incident_id,
                         "background": b.incident_id, "technique": a, "parent": parent(a),
                         "labels": ";".join(sorted(set(b.labs) | {a})), "inj_start": max(w0, 0),
                         "inj_end": (inj[-1] + 1) if inj else 0, "inj_windows": ";".join(map(str, inj)),
                         "n_donor_events": len(seg),
                         "true_cause_groups": ";".join(true_cause_groups(seg)), "n_events": len(ev),
                         "n_windows": len(X), "n_tampered": len(mx["tampered"])})
            Xs.append(X)
    return Xs, pd.DataFrame(rows)
