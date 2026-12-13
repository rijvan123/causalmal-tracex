# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""O2 (EVTX-ATTACK-SAMPLES, commit 4ceed2f4) external validation of gap and tamper detection only.

The 278 .evtx files are read in place (python-evtx, pure Python; nothing in them is executed), every record is turned
into the same compact record as D1 (shared EventParser, fourth key kappa_o2 generated here and never shipped) and
windowed with the D1 training vocabulary. Labels come from the file names, fixed before scoring (strict rule: the
name states that a log was cleared, that the event-log service crashed or that logging was disabled, or that
timestamps were stomped). Two detectors are scored per file: the S4 recording-flag rule (any gap or tamper flag in
any window) and the causal model's mechanism negative log-likelihood (one model per seed). The gate's OOD check
needs 99 calibration records (S3 D4) and E1 has 81, so it is not applied here. Every value is 'measured'. O2 is never redistributed: only file names,
counts and scores leave this module.

Usage: python -I ext_o2.py <o2_dir> <out_dir>
"""
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from causalmal_tracex.e1_features import TS_MAX, TS_MIN, FeatureSpec, window_features  # noqa: E402
from causalmal_tracex.e1_parse import COLUMNS, EventParser  # noqa: E402
from causalmal_tracex.e1_parse_all import load_key  # noqa: E402
from causalmal_tracex.s5 import metrics as MT  # noqa: E402
from causalmal_tracex.s5.common import DERIVED, SEEDS  # noqa: E402

KEYS = "/home/user/s5/keys"
FLAG_COLS = list(range(61, 68))
FLAG_NAMES = ["clearing", "logging_config", "silence_security", "silence_system", "silence_sysmon",
              "silence_powershell", "time_inconsistency"]
RULES = [("log clearing (T1685.005)", re.compile(r"log_cleared")),
         ("logging disabled (T1685.001/T1685)", re.compile(r"eventlog_service_crash|eventlogsvc_crash|eventlog_svc_crash|"
                                                           r"scriptblocklogging_disabled")),
         ("timestomping (T1070.006)", re.compile(r"timestomp"))]


def label_of(path):
    n = os.path.basename(path).lower()
    for fam, rx in RULES:
        if rx.search(n):
            return fam
    return ""


def parse_evtx(path, ep):
    import Evtx.Evtx as evtx                                                       # python-evtx 0.8.1
    recs, other, errors, n = [], {}, 0, 0
    with evtx.Evtx(path) as log:
        for rec in log.records():
            n += 1
            try:
                r = ep.record(rec.xml().encode("utf-8"))
            except Exception:                                                     # noqa: BLE001 - counted
                errors += 1
                continue
            if r is None:
                errors += 1
            elif r[0] == "other_channel":
                other[r[1]] = other.get(r[1], 0) + 1
            elif r[0] >= 0:
                recs.append(r)
    ev = pd.DataFrame.from_records(recs, columns=COLUMNS)
    if len(ev):
        ev = ev[(ev.ts >= TS_MIN) & (ev.ts <= TS_MAX)].sort_values(["ts", "ch", "rec"], kind="stable")
        ev = ev.reset_index(drop=True)
    return ev, {"raw_records": n, "parse_errors": errors, "other_channel_events": int(sum(other.values())),
                "other_channels": ";".join(sorted(other))}


def main():
    o2, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    spec = FeatureSpec.from_json(os.path.join(DERIVED, "e1", "e1_feature_spec.json"))
    ep = EventParser(load_key(KEYS, "kappa_o2_s5.bin"))
    files = sorted(os.path.relpath(os.path.join(r, f), o2) for r, _, fs in os.walk(o2) for f in fs if f.endswith(".evtx"))
    rows, Xs = [], []
    for f in files:
        ev, st = parse_evtx(os.path.join(o2, f), ep)
        X, meta = window_features(ev, spec) if len(ev) else (np.zeros((0, spec.d), np.float32), {"tampered": []})
        fl = X[:, FLAG_COLS].sum(0) if len(X) else np.zeros(len(FLAG_COLS))
        rows.append({"file": f, "label": label_of(f), "positive": int(bool(label_of(f))), **st,
                     "events_used": int(len(ev)), "channels": ";".join(str(c) for c in sorted(ev.ch.unique())) if len(ev) else "",
                     "windows": int(len(X)), **{f"flag_{n}": int(v > 0) for n, v in zip(FLAG_NAMES, fl)},
                     "rule_detected": int(fl.sum() > 0), "tampered_windows": len(meta["tampered"])})
        Xs.append(X)
    df = pd.DataFrame(rows)
    ok = (df.windows > 0).to_numpy()
    # ---- mechanism NLL of the causal model (one model per seed) and the gate's OOD flag
    from causalmal_tracex.s5.train import load_model, pdir
    T = spec.T
    Xp = np.zeros((int(ok.sum()), T, spec.d), np.float32)
    L = np.zeros(int(ok.sum()), int)
    for k, j in enumerate(np.flatnonzero(ok)):
        Xp[k, :len(Xs[j])] = Xs[j]
        L[k] = len(Xs[j])
    for s in SEEDS:
        m = load_model("E1", s, "cmt", calibrate=False)
        nll = m.record_nll(np.arange(len(Xp)), Xp, np.maximum(L, 1))
        df[f"nll_s{s}"] = np.nan
        df.loc[ok, f"nll_s{s}"] = nll
    df["nll_mean"] = df[[f"nll_s{s}" for s in SEEDS]].mean(1)
    df.to_csv(os.path.join(out, "O2_files_gap_tamper_scores.csv"), index=False)
    # ---- summary: AUC (DeLong) of each detector, positives vs negatives among files with usable windows
    sub = df[ok]
    y = sub.positive.to_numpy()
    res = []
    for name, sc in [("recording-flag rule (flag count)", sub[[f"flag_{n}" for n in FLAG_NAMES]].sum(1).to_numpy(float))] + \
                    [(f"mechanism NLL seed {s}", sub[f"nll_s{s}"].to_numpy(float)) for s in SEEDS] + \
                    [("mechanism NLL (mean over 5 seeds)", sub.nll_mean.to_numpy(float))]:
        if 0 < y.sum() < len(y):
            r = MT.delong(y, sc)
            auc, lo, hi = r["auc"], max(r["lo"], 0.0), min(r["hi"], 1.0)
        else:
            auc, lo, hi = np.nan, np.nan, np.nan
        res.append({"detector": name, "n_files": int(len(y)), "n_positive": int(y.sum()), "auc": auc, "ci_low": lo,
                    "ci_high": hi, "source": "measured"})
    tp = int(((sub.rule_detected == 1) & (y == 1)).sum())
    fp = int(((sub.rule_detected == 1) & (y == 0)).sum())
    for fam, _ in RULES + [("any anti-forensic label", None)]:
        sel = (sub.label == fam).to_numpy() if _ is not None else (y == 1)
        k, n = int(sub.rule_detected[sel].sum()), int(sel.sum())
        lo, hi = MT.clopper_pearson(k, n) if n else (np.nan, np.nan)
        res.append({"detector": f"rule detection rate: {fam}", "n_files": n, "n_positive": k, "auc": k / n if n else np.nan,
                    "ci_low": lo, "ci_high": hi, "source": "measured"})
    n0 = int((y == 0).sum())
    lo, hi = MT.clopper_pearson(fp, n0)
    res.append({"detector": "rule false-flag rate: files without an anti-forensic label", "n_files": n0, "n_positive": fp,
                "auc": fp / n0, "ci_low": lo, "ci_high": hi, "source": "measured"})
    pd.DataFrame(res).to_csv(os.path.join(out, "O2_gap_tamper_detection_summary.csv"), index=False)
    json.dump({"files": len(df), "files_with_windows": int(ok.sum()), "positives": int(df.positive.sum()),
               "events_used": int(df.events_used.sum()), "raw_records": int(df.raw_records.sum()),
               "parse_errors": int(df.parse_errors.sum()), "rule_tp": tp, "rule_fp": fp, "seconds": time.time() - t0,
               "labels": df[df.positive == 1][["file", "label"]].values.tolist(),
               "note": "rule detection rates use Clopper-Pearson 95% intervals; AUC uses DeLong 95% intervals; the "
                       "gate's OOD check is not applicable on E1 (81 calibration records < 99, S3 D4), so O2 files are "
                       "scored by the mechanism NLL itself; 'auc' holds the rate in the rate rows"},
              open(os.path.join(out, "O2_summary.json"), "w"), indent=1)
    print(pd.DataFrame(res).to_string())


if __name__ == "__main__":
    main()
