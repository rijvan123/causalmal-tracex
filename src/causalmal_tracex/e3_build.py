# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""E3 static file evidence from D4 MOTIF: EMBER v2 vectors, nine feature groups, family labels and splits.

Feature groups follow the EMBER v2 layout (2,381 dimensions): byte histogram 256, byte-entropy histogram 256,
strings 104, general 10, header 62, section 255, imports 1,280, exports 128, data directories 30.
Split: temporal on the 'appeared' month (training period <= 2018-12, test 2019-2021), group-aware over report URLs
(files from one threat report stay in one split); calibration = last 20% of training time, validation the 10% before.
Families with < 9 training-period samples are pooled as 'other' for the attribution head (long tail; macro-F1).
"""
import json
import os
import sys

import numpy as np
import pandas as pd

GROUPS = [("byte_histogram", 256), ("byte_entropy", 256), ("strings", 104), ("general", 10), ("header", 62),
          ("section", 255), ("imports", 1280), ("exports", 128), ("data_directories", 30)]
MIN_FAMILY = 9                                                                   # S3 D4 minimum per stratum


def main():
    raw_dir, out_dir, res_dir = sys.argv[1:4]
    assert sum(n for _, n in GROUPS) == 2381
    rows = [json.loads(line) for line in open(os.path.join(raw_dir, "motif_dataset.jsonl"))]
    meta = pd.DataFrame([{k: r.get(k) for k in ("sha256", "reported_family", "label", "report_source", "report_date",
                                                 "report_url", "appeared")} for r in rows])
    X = np.fromfile(os.path.join(raw_dir, "X_train.dat"), dtype=np.float32).reshape(-1, 2381)
    y = np.fromfile(os.path.join(raw_dir, "y_train.dat"), dtype=np.float32).astype(int)
    assert len(X) == len(meta) == len(y) and (y == meta.label.to_numpy()).all()
    # exact duplicate vectors: keep the first if the family agrees, drop all copies if it does not
    key = pd.util.hash_pandas_object(pd.DataFrame(X), index=False)
    dup_groups = meta.assign(k=key.to_numpy()).groupby("k").label.agg(["size", "nunique"])
    conflict = set(dup_groups[(dup_groups["size"] > 1) & (dup_groups["nunique"] > 1)].index)
    keep = ~key.duplicated().to_numpy() & ~key.isin(conflict).to_numpy()
    n_conf = len(conflict)
    meta, X = meta[keep].reset_index(drop=True), X[keep]
    # temporal key: 'appeared' YYYY-MM (first seen), missing -> report date
    ap = pd.to_datetime(meta.appeared.astype(str).str[:7], format="%Y-%m", errors="coerce")
    rd = pd.to_datetime(meta.report_date, format="mixed", errors="coerce")
    meta["t"] = ap.fillna(rd)
    meta["group_id"] = "R" + pd.factorize(meta.report_url.fillna(meta.sha256))[0].astype(str)
    meta["gdate"] = meta.group_id.map(meta.groupby("group_id").t.min())
    test = meta["gdate"] >= pd.Timestamp("2019-01-01")
    tr = meta[~test].sort_values(["gdate", "group_id"])
    order = tr.drop_duplicates("group_id").group_id
    cum = tr.groupby("group_id", sort=False).size().reindex(order).cumsum() / len(tr)
    sp = {g: ("fit" if c <= 0.70 + 1e-9 else "validation" if c <= 0.80 + 1e-9 else "calibration") for g, c in cum.items()}
    meta["split"] = np.where(test, "test", meta.group_id.map(sp))
    # family head classes: >= 9 training-period samples, else 'other'
    vc = meta[meta.split != "test"].label.value_counts()
    head = sorted(vc[vc >= MIN_FAMILY].index.tolist())
    meta["family"] = meta.label.astype(str)
    meta["family_head"] = np.where(meta.label.isin(head), meta.label.astype(str), "other")
    meta["seen_in_training"] = meta.label.isin(set(vc.index)).astype(int)
    meta.insert(0, "record_id", [f"E3-{i:04d}" for i in range(len(meta))])
    np.save(os.path.join(out_dir, "e3_X.npy"), X)
    meta.drop(columns=["t", "gdate"]).assign(appeared_month=meta.t.dt.strftime("%Y-%m")).to_csv(
        os.path.join(out_dir, "e3_meta.csv"), index=False)
    bounds, s = {}, 0
    for g, n in GROUPS:
        bounds[g] = [s, s + n]
        s += n
    json.dump({"groups": bounds}, open(os.path.join(out_dir, "e3_feature_groups.json"), "w"), indent=1)
    cal = meta[meta.split == "calibration"].family_head.value_counts()
    summ = {"records_raw": len(rows), "duplicate_vectors_dropped": int(len(rows) - len(meta)), "conflicting_duplicates": n_conf,
            "records": len(meta), "families": int(meta.label.nunique()), "split_counts": meta.split.value_counts().to_dict(),
            "split_time_ranges": {k: [str(v.t.min())[:7], str(v.t.max())[:7]] for k, v in meta.groupby("split")},
            "head_families_ge9_training": len(head), "records_in_head_families": int((meta.family_head != "other").sum()),
            "test_records_unseen_family": int(((meta.split == "test") & (meta.seen_in_training == 0)).sum()),
            "test_records": int((meta.split == "test").sum()),
            "calibration_strata_ge9": int((cal >= MIN_FAMILY).sum()), "report_groups": int(meta.group_id.nunique())}
    json.dump(summ, open(os.path.join(res_dir, "e3_build_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
