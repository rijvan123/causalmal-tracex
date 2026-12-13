# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Fit the E1 vocabulary and trace length on the training ('fit') split only, then build every incident's trace.

Usage: python -I e1_build.py <d1_incidents.csv> <events_dir> <out_dir> [m]
Outputs: e1_feature_spec.json (vocabulary, T, columns, activity group of each column), e1_X_seq.npy
[N, T, d1] float32, e1_lengths.npy, e1_X_agg.npy [N, 3 d1], e1_trace_meta.csv, e1_build_summary.json.
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex.e1_features import (ANTIFORENSIC_SET, WINDOW_MS, FeatureSpec, aggregate,  # noqa: E402
                                          load_incident_events, window_features)
from causalmal_tracex.e1_parse import CH_NAMES  # noqa: E402


def main():
    inc_csv, events_dir, out = sys.argv[1:4]
    m = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    os.makedirs(out, exist_ok=True)
    inc = pd.read_csv(inc_csv, dtype=str).fillna("")
    t0 = time.time()
    # --- vocabulary and durations from the fit split only (leakage rule)
    seen, durations = {c: {} for c in range(4)}, []
    for r in inc[inc.split == "fit"].itertuples():
        ev = load_incident_events(r.oids.split(";"), events_dir)
        if not len(ev):
            continue
        durations.append((ev.ts.max() - ev.ts.min()) // WINDOW_MS + 1)
        for c, e in set(zip(ev.ch.astype(int), ev.eid.astype(int))):
            seen[c][e] = seen[c].get(e, 0) + 1
    vocab = {c: sorted(set(e for e, k in seen[c].items() if k >= m) | set(ANTIFORENSIC_SET[c])) for c in range(4)}
    p95 = float(np.percentile(durations, 95))
    T = int(min(240, math.ceil(p95)))
    spec = FeatureSpec(vocab, T)
    spec.to_json(os.path.join(out, "e1_feature_spec.json"))
    # --- traces for every incident
    N = len(inc)
    X = np.lib.format.open_memmap(os.path.join(out, "e1_X_seq.npy"), mode="w+", dtype=np.float32, shape=(N, T, spec.d))
    lengths = np.zeros(N, np.int32)
    agg = np.zeros((N, 3 * spec.d), np.float32)
    metas = []
    for i, r in enumerate(inc.itertuples()):
        ev = load_incident_events(r.oids.split(";"), events_dir)
        Xi, meta = window_features(ev, spec)
        X[i, :len(Xi)] = Xi
        lengths[i] = len(Xi)
        agg[i] = aggregate(Xi)
        metas.append({"incident_id": r.incident_id, "split": r.split, "n_events": meta.get("n_events_total", 0),
                      "n_events_kept": meta.get("n_events_kept", 0), "n_windows_total": meta["n_windows_total"],
                      "n_windows_kept": len(Xi), "trimmed": meta["trimmed"], "n_tampered_windows": len(meta["tampered"]),
                      "t0_ms": meta["t0"], "channels_present": ";".join(CH_NAMES[c] for c in range(4) if len(ev) and (ev.ch == c).any()),
                      "n_clearing_1102": int(((ev.ch == 0) & (ev.eid == 1102)).sum()) if len(ev) else 0,
                      "n_clearing_104": int(((ev.ch == 1) & (ev.eid == 104)).sum()) if len(ev) else 0,
                      "n_logging_cfg": int(ev.cfg.sum()) if len(ev) else 0,
                      "n_time_change_events": int(ev.tsx.sum()) if len(ev) else 0})
    X.flush()
    np.save(os.path.join(out, "e1_lengths.npy"), lengths)
    np.save(os.path.join(out, "e1_X_agg.npy"), agg)
    meta = pd.DataFrame(metas)
    meta.to_csv(os.path.join(out, "e1_trace_meta.csv"), index=False)
    summ = {"m_min_fit_incidents": m, "fit_incidents": int((inc.split == "fit").sum()),
            "vocab_sizes": {CH_NAMES[c]: len(vocab[c]) for c in range(4)},
            "eids_seen_in_fit": {CH_NAMES[c]: len(seen[c]) for c in range(4)},
            "duration_windows_p50_p95_max_fit": [float(np.percentile(durations, 50)), p95, float(max(durations))],
            "T": T, "d1": spec.d, "d1_formula": "sum_c (V_c + 1) + 16 + 7 + 4",
            "incidents": N, "empty_traces": int((lengths == 0).sum()),
            "trimmed_incidents": int(meta.trimmed.sum()), "incidents_with_tampered_windows": int((meta.n_tampered_windows > 0).sum()),
            "events_total": int(meta.n_events.sum()), "events_kept": int(meta.n_events_kept.sum()),
            "incidents_with_1102": int((meta.n_clearing_1102 > 0).sum()), "events_1102": int(meta.n_clearing_1102.sum()),
            "incidents_with_104": int((meta.n_clearing_104 > 0).sum()), "events_104": int(meta.n_clearing_104.sum()),
            "seconds": round(time.time() - t0, 1)}
    json.dump(summ, open(os.path.join(out, "e1_build_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
