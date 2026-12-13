# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Cross-source E1 test set from D3 (OTRF Security-Datasets, Windows atomic host datasets).

Each SDWIN metadata file gives ATT&CK technique labels and the .zip files of one simulation. Every JSON event line is
read in a stream (zip members are never extracted to disk, nothing in them is executed), mapped to the same compact
record as the D1 XML parser (shared EventParser.from_fields) with a third key kappa_ext, and windowed with the D1
training vocabulary (FeatureSpec from the fit split). D3 is never mixed into D1 training (cross-source test only).
"""
import json
import os
import sys
import tarfile
import zipfile

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex.e1_features import FeatureSpec, aggregate, window_features  # noqa: E402
from causalmal_tracex.e1_parse import CH_CODE, COLUMNS, EventParser, parse_time_ms  # noqa: E402
from causalmal_tracex.e1_parse_all import load_key  # noqa: E402

RAW_PREFIX = "https://raw.githubusercontent.com/OTRF/Security-Datasets/master/"


def json_time(o):
    """Mordor JSON time: '@timestamp' (UTC ISO) first, then UtcTime, EventTime, TimeCreated."""
    for k in ("@timestamp", "UtcTime", "EventTime", "TimeCreated"):
        v = o.get(k)
        if isinstance(v, str) and v:
            t = parse_time_ms(v.replace(" ", "T"))
            if t > 0:
                return t
    return -1


def iter_json_members(path):
    """Yield readable JSON members of a .zip or .tar.gz without extracting anything to disk."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if name.endswith(".json"):
                    with z.open(name) as fh:
                        yield fh
    elif tarfile.is_tarfile(path):
        with tarfile.open(path, "r:gz") as t:
            for m in t.getmembers():
                if m.isfile() and m.name.endswith(".json"):
                    yield t.extractfile(m)


def parse_zip(path, ep):
    recs, n_other = [], 0
    for fh in iter_json_members(path):
        if True:
            if True:
                for line in fh:
                    try:
                        o = json.loads(line)
                    except ValueError:
                        continue
                    ch = CH_CODE.get(str(o.get("Channel", "")).strip().lower(), -1)
                    if ch < 0:
                        n_other += 1
                        continue
                    try:
                        eid = int(o.get("EventID", -1))
                        rec = int(o.get("RecordNumber", -1) or -1)
                    except (TypeError, ValueError):
                        continue
                    ts = json_time(o)
                    if ts < 0:
                        continue
                    f = {k: v for k, v in o.items() if isinstance(v, str)}
                    f.update({k: str(v) for k, v in o.items() if isinstance(v, (int, float)) and k in
                              ("LogonType", "DestinationPort", "DestPort")})
                    recs.append(ep.from_fields(ch, eid, ts, rec, str(o.get("SourceName", "")),
                                               str(o.get("Hostname", o.get("host", ""))), f))
    df = pd.DataFrame.from_records(recs, columns=COLUMNS)
    return df, n_other


def main():
    d3_root, crosswalk_json, spec_json, keys_dir, out_dir, res_dir = sys.argv[1:7]
    ep = EventParser(load_key(keys_dir, "kappa_ext.bin"))
    spec = FeatureSpec.from_json(spec_json)
    xw = json.load(open(crosswalk_json))                                          # legacy id -> v20.1 id
    rows, X_seq, X_agg, lengths, skipped = [], [], [], [], []
    meta_dir = os.path.join(d3_root, "datasets", "atomic", "_metadata")
    for fn in sorted(os.listdir(meta_dir)):
        if not fn.startswith("SDWIN"):
            continue
        md = yaml.safe_load(open(os.path.join(meta_dir, fn)))
        techs = set()
        for m in md.get("attack_mappings") or []:
            t = str(m.get("technique") or "").strip()
            sub = str(m.get("sub-technique") or "").strip().strip('"')
            if t:
                legacy = f"{t}.{sub}" if sub and sub != "None" else t
                techs.add(xw.get(legacy, legacy))
        zips = [f.get("link", "") for f in (md.get("files") or []) if str(f.get("type", "")).lower() == "host"]
        evs = []
        for link in zips:
            local = os.path.join(d3_root, link.replace(RAW_PREFIX, ""))
            if os.path.exists(local) and (zipfile.is_zipfile(local) or tarfile.is_tarfile(local)):
                df, _ = parse_zip(local, ep)
                evs.append(df)
            else:
                skipped.append({"metadata": fn, "link": link, "reason": "missing" if not os.path.exists(local) else "unreadable"})
        ev = pd.concat(evs, ignore_index=True) if evs else pd.DataFrame(columns=COLUMNS)
        if not len(ev):
            continue
        ev = ev.sort_values(["ts", "ch", "rec"], kind="stable").reset_index(drop=True)
        X, meta = window_features(ev, spec)
        X_seq.append(np.pad(X, ((0, spec.T - len(X)), (0, 0))))
        X_agg.append(aggregate(X))
        lengths.append(len(X))
        rows.append({"record_id": md.get("id"), "title": md.get("title"), "date": str(md.get("creation_date", "")),
                     "techniques_v20_1": ";".join(sorted(techs)), "n_zips": len(zips), "n_events": len(ev),
                     "channels_present": ";".join(str(c) for c in sorted(ev.ch.unique())),
                     "n_windows_kept": len(X), "n_tampered_windows": len(meta["tampered"])})
    meta = pd.DataFrame(rows)
    np.save(os.path.join(out_dir, "d3_X_seq.npy"), np.stack(X_seq).astype(np.float32))
    np.save(os.path.join(out_dir, "d3_X_agg.npy"), np.stack(X_agg).astype(np.float32))
    np.save(os.path.join(out_dir, "d3_lengths.npy"), np.array(lengths))
    meta.to_csv(os.path.join(out_dir, "d3_meta.csv"), index=False)
    meta.to_csv(os.path.join(res_dir, "d3_meta.csv"), index=False)
    pd.DataFrame(skipped).to_csv(os.path.join(res_dir, "d3_skipped_files.csv"), index=False)
    summ = {"windows_datasets": len(meta), "events": int(meta.n_events.sum()), "skipped_files": len(skipped),
            "techniques": sorted(set(";".join(meta.techniques_v20_1).split(";")) - {""})}
    json.dump(summ, open(os.path.join(res_dir, "d3_build_summary.json"), "w"), indent=1)
    print(json.dumps({k: (v if k != "techniques" else len(v)) for k, v in summ.items()}))


if __name__ == "__main__":
    main()
