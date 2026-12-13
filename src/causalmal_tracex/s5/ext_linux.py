# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""The one labelled cross-platform check (Supplementary Information; prompt: Linux and cloud logs in Splunk
attack_data appear only here). D1 descriptors at commit 6bb3c1b8 with sourcetype 'sysmon:linux' (116 descriptors,
118 logs) are fetched from the LFS media host at that commit and accepted only if SHA-256 and size equal the pointer.
Linux Sysmon events share the Windows Sysmon XML schema and event IDs, so for this check only the channel
'Linux-Sysmon/Operational' is read as the Sysmon channel; Security, System and PowerShell are absent (absence
indicators set). Records are windowed with the D1 training vocabulary and scored by the Windows-trained causal model and
LightGBM (5 seeds). Labels: ATT&CK v20.1 parents of the descriptor techniques (all active in v20.1, checked against the
STIX bundle a8db2f52) that are among the 24 E1 heads. Every value is 'measured'.

Usage: python -I ext_linux.py fetch <pointer_dir> <empty_store_dir> | parse <store_dir> | score
"""
import concurrent.futures as cf
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from causalmal_tracex import e1_parse  # noqa: E402
from causalmal_tracex.e1_features import TS_MAX, TS_MIN, FeatureSpec, window_features  # noqa: E402
from causalmal_tracex.e1_parse_all import load_key  # noqa: E402
from causalmal_tracex.s5.common import DERIVED, KEYS, RES, SEEDS, WORK  # noqa: E402

COMMIT = "6bb3c1b8aaf0023cc8bda4d6db8e6e7aab3ea85f"
MEDIA = f"https://media.githubusercontent.com/media/splunk/attack_data/{COMMIT}/"
CAND = os.path.join(RES, "external", "Linux_sysmon_descriptors.csv")
OUTW = os.path.join(WORK, "linux")
OUTR = os.path.join(RES, "external")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(ptr_dir, store):
    os.makedirs(store, exist_ok=True)
    cand = pd.read_csv(CAND, dtype=str).fillna("")
    paths = sorted({p.lstrip("/") for s in cand.paths for p in s.split(";") if p})

    def one(p):
        t = open(os.path.join(ptr_dir, p)).read().split("\n")
        oid = [x for x in t if x.startswith("oid sha256:")][0].split(":")[1].strip()
        size = int([x for x in t if x.startswith("size")][0].split()[1])
        dst = os.path.join(store, oid[:2], oid + ".log")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        st = "present"
        if not (os.path.exists(dst) and _sha(dst) == oid):
            st = "integrity_failure"
            for _ in range(2):
                r = subprocess.run(["curl", "-sS", "-L", "--fail", "--max-time", "900", "-o", dst + ".part",
                                    MEDIA + urllib.parse.quote(p, safe="/")], capture_output=True, text=True)
                if r.returncode == 0 and os.path.getsize(dst + ".part") == size and _sha(dst + ".part") == oid:
                    os.replace(dst + ".part", dst)
                    st = "fetched_verified"
                    break
        return {"path": p, "oid": oid, "size": size, "status": st}
    with cf.ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, paths))
    pd.DataFrame(res).to_csv(os.path.join(OUTR, "Linux_sysmon_lfs_fetch_check.csv"), index=False)
    print(pd.DataFrame(res).status.value_counts().to_dict())


NS_TAG = b'<Event xmlns="http://schemas.microsoft.com/win/2004/08/events/event">'


def _parse(args):
    """parse_file of the D1 parser, plus: 'Linux-Sysmon/Operational' read as the Sysmon channel, and events written
    without the event-schema namespace (many Linux exports) given the namespace before parsing."""
    path, key = args
    e1_parse.CH_CODE["linux-sysmon/operational"] = 2                               # this check only
    ep = e1_parse.EventParser(key)
    recs, st = [], {"raw_events": 0, "parse_errors": 0, "no_namespace_fixed": 0, "other_channel": 0}
    for raw in e1_parse.iter_events(path):
        st["raw_events"] += 1
        if raw.startswith(b"<Event>"):
            raw = NS_TAG + raw[len(b"<Event>"):]
            st["no_namespace_fixed"] += 1
        try:
            r = ep.record(raw)
        except Exception:                                                         # noqa: BLE001 - counted
            st["parse_errors"] += 1
            continue
        if r is None:
            st["parse_errors"] += 1
        elif r[0] == "other_channel":
            st["other_channel"] += 1
        elif r[0] >= 0:
            recs.append(r)
    df = pd.DataFrame.from_records(recs, columns=e1_parse.COLUMNS)
    if len(df):
        df = df.astype({"ts": "int64", "ch": "int8", "eid": "int32", "grp": "int8", "rec": "int64", "lt": "int16",
                        "dpt": "int32", "fdir": "int8", "sgn": "int8", "clen": "int32", "cent": "float32",
                        "clr": "int8", "clr_ch": "int8", "cfg": "int8", "tsx": "int8"})
    st["events"] = len(df)
    return path, df, st


def parse(store):
    os.makedirs(OUTW, exist_ok=True)
    key = load_key(KEYS, "kappa_linux_s5.bin")
    spec = FeatureSpec.from_json(os.path.join(DERIVED, "e1", "e1_feature_spec.json"))
    fc = pd.read_csv(os.path.join(OUTR, "Linux_sysmon_lfs_fetch_check.csv"), dtype=str)
    ok = fc[fc.status.isin(["present", "fetched_verified"])]
    loc = {r.path: os.path.join(store, r.oid[:2], r.oid + ".log") for r in ok.itertuples()}
    from multiprocessing import Pool
    with Pool(2) as pool:
        parsed = {p: (df, st) for p, df, st in pool.map(_parse, [(v, key) for v in sorted(set(loc.values()))])}
    cand = pd.read_csv(CAND, dtype=str).fillna("")
    Xs, rows = [], []
    for r in cand.itertuples():
        parts = [parsed[loc[p.lstrip("/")]][0] for p in r.paths.split(";") if p.lstrip("/") in loc]
        ev = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=e1_parse.COLUMNS)
        if len(ev):
            ev = ev[(ev.ts >= TS_MIN) & (ev.ts <= TS_MAX)].sort_values(["ts", "ch", "rec"], kind="stable")
            ev = ev.reset_index(drop=True)
        X, meta = window_features(ev, spec) if len(ev) else (np.zeros((0, spec.d), np.float32), {"tampered": []})
        Xs.append(X.astype(np.float32))
        rows.append({"yml": r.yml, "date": r.date, "techniques": r.techs, "head_parents": r.head_parents,
                     "events": int(len(ev)), "event_ids": ";".join(str(i) for i in sorted(ev.eid.unique())) if len(ev) else "",
                     "windows": int(len(X)), "tampered_windows": len(meta["tampered"])})
    meta = pd.DataFrame(rows)
    L = np.array([len(x) for x in Xs])
    Xp = np.zeros((len(Xs), spec.T, spec.d), np.float32)
    for j, x in enumerate(Xs):
        Xp[j, :len(x)] = x
    np.savez_compressed(os.path.join(OUTW, "linux_X.npz"), X=Xp, L=L)
    meta.to_csv(os.path.join(OUTR, "Linux_crossplatform_records.csv"), index=False)
    st = {p: s for p, (_, s) in parsed.items()}
    json.dump({"logs": len(parsed), "events": int(meta.events.sum()), "records": len(meta),
               "records_with_windows": int((meta.windows > 0).sum()),
               "parse_errors": int(sum(s.get("parse_errors", 0) for s in st.values())),
               "no_namespace_fixed": int(sum(s.get("no_namespace_fixed", 0) for s in st.values())),
               "raw_events": int(sum(s.get("raw_events", 0) for s in st.values()))},
              open(os.path.join(OUTR, "Linux_parse_summary.json"), "w"), indent=1)
    print(meta.windows.describe().to_dict())


def score():
    from sklearn.metrics import average_precision_score, f1_score
    import pickle
    from causalmal_tracex.s5 import metrics as MT
    from causalmal_tracex.s5 import verify as V
    from causalmal_tracex.s5.datasets import load, splits, view
    from causalmal_tracex.s5.train import load_model, mpath, pdir, tab
    d = load("E1")
    S = splits(d)
    te = S["test"]
    z = np.load(os.path.join(OUTW, "linux_X.npz"))
    meta = pd.read_csv(os.path.join(OUTR, "Linux_crossplatform_records.csv"), dtype=str).fillna("")
    keep = (meta.windows.astype(int) > 0).to_numpy()
    X, L = z["X"][keep], np.maximum(z["L"][keep], 1)
    meta = meta[keep].reset_index(drop=True)
    heads = list(d.classes)
    Y = np.array([[int(h in s.split(";")) for h in heads] for s in meta.head_parents])
    lab = Y.sum(1) > 0
    present = np.flatnonzero(Y.sum(0) > 0)
    Yw = d.Y[te]
    present_w = np.flatnonzero(Yw.sum(0) > 0)

    def mets(P, Yt, pres, tau):
        lab_ = Yt.sum(1) > 0
        top = P.argmax(1)
        hit = Yt[np.arange(len(Yt)), top][lab_]
        return {"mean_ap": float(np.mean([average_precision_score(Yt[:, a], P[:, a]) for a in pres])),
                "hit_at_1_labelled": float(hit.mean()), "n_labelled": int(lab_.sum()),
                "macro_f1": float(f1_score(Yt[:, pres], (P >= tau)[:, pres], average="macro", zero_division=0)),
                "prevalence_mean": float(Yt[:, pres].mean())}
    rows, nl = [], []
    for s in SEEDS:
        m = load_model("E1", s, "cmt", calibrate=True)
        idx = np.arange(len(X))
        P = m.predict_proba(idx, X, L)
        nll = m.record_nll(idx, X, L)
        pw = np.load(os.path.join(pdir("E1"), f"cmt_s{s}.npz"))
        att = V.attributions(m, P)
        gate = m.gate(P, nll, att)
        n_pass = sum(1 for k in att if gate[k][0] != "abstain")
        rows.append({"seed": s, "model": "CausalMal-TraceX", "platform": "Linux (D1 sysmon:linux)", **mets(P, Y, present, m.tau[None, :]),
                     "attributions": len(att), "gate_passed": n_pass})
        rows.append({"seed": s, "model": "CausalMal-TraceX", "platform": "Windows (D1 test)",
                     **mets(pw["test"], Yw, present_w, m.tau[None, :])})
        yy = np.r_[np.ones(len(nll)), np.zeros(len(pw["nll:test"]))]
        r = MT.delong(yy, np.r_[nll, pw["nll:test"]])
        nl.append({"seed": s, "auc_linux_vs_windows_test": r["auc"], "ci_low": max(r["lo"], 0), "ci_high": min(r["hi"], 1),
                   "nll_median_linux": float(np.median(nll)), "nll_median_windows_test": float(np.median(pw["nll:test"])),
                   "source": "measured"})
        lg = pickle.load(open(mpath("E1", "lgbm", s).replace(".pt", ".pkl"), "rb"))
        V_ = tab(view(d, X, L), np.arange(len(X)))
        Pl = np.column_stack([mm.predict_proba(V_)[:, 1] if mm is not None else np.full(len(V_), lg["prior"][a])
                              for a, mm in enumerate(lg["models"])])
        Plw = np.load(os.path.join(pdir("E1"), f"LightGBM_s{s}.npz"))["test"]
        rows.append({"seed": s, "model": "LightGBM (R0)", "platform": "Linux (D1 sysmon:linux)", **mets(Pl, Y, present, 0.5)})
        rows.append({"seed": s, "model": "LightGBM (R0)", "platform": "Windows (D1 test)", **mets(Plw, Yw, present_w, 0.5)})
    df = pd.DataFrame(rows)
    df["source"] = "measured"
    df.to_csv(os.path.join(OUTR, "Linux_crossplatform_check_by_seed.csv"), index=False)
    pd.DataFrame(nl).to_csv(os.path.join(OUTR, "Linux_crossplatform_platform_shift_nll.csv"), index=False)
    summ = df.groupby(["model", "platform"])[["mean_ap", "hit_at_1_labelled", "macro_f1", "prevalence_mean"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]                         # flat header: <metric>_<mean|std>
    summ = summ.reset_index()
    summ["seeds"], summ["source"] = df.seed.nunique(), "measured"
    summ.to_csv(os.path.join(OUTR, "Linux_crossplatform_check_summary.csv"), index=False)
    print(summ.round(3).to_string())
    print(pd.DataFrame(nl).round(3).to_string())


if __name__ == "__main__":
    {"fetch": lambda: fetch(sys.argv[2], sys.argv[3]), "parse": lambda: parse(sys.argv[2]), "score": score}[sys.argv[1]]()
