# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""E2 memory evidence from D2 MemMal-D2024: cleaning, de-duplication, groups and the temporal split.

Rules (prompt Section 2.4, D2 row): clean the month strings and the 'Year ' column name; drop the exact-duplicate
feature rows before splitting; temporal test on malware year (train <= 2018, test 2019-2021); benign records carry
no year or sample identifier, so they are split group-aware over file-order blocks of 10 rows (the snapshot count of
a malware sample) in the same proportions as the malware records, and the limitation is stated.
"""
import difflib
import json
import os
import sys

import numpy as np
import pandas as pd

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october",
          "november", "december"]
PLUGINS = ["pslist", "dlllist", "handles", "ldrmodules", "malfind", "psxview", "modules", "svcscan", "callbacks"]
SEED = 20261208                                                                  # fixed seed of the S4 builds


def clean_month(s):
    """Month string -> 1..12 (typos such as 'Arpil', 'Msy', 'Nomver ' matched to the closest month name)."""
    if not isinstance(s, str) or not s.strip():
        return np.nan, ""
    t = s.strip().lower()
    hit = [m for m in MONTHS if m.startswith(t[:3])] if len(t) >= 3 else []
    best = hit[0] if len(hit) == 1 and (t == hit[0] or t == hit[0][:3] or difflib.SequenceMatcher(None, t, hit[0]).ratio() > 0.6) \
        else (difflib.get_close_matches(t, MONTHS, n=1, cutoff=0.5) or [""])[0]
    return (MONTHS.index(best) + 1 if best else np.nan), best


def main():
    raw_dir, out_dir, res_dir = sys.argv[1:4]
    b = pd.read_csv(os.path.join(raw_dir, "memmal_benign.csv"))
    m = pd.read_csv(os.path.join(raw_dir, "memmal_malware.csv"))
    for df in (b, m):
        df.rename(columns={"Year ": "Year"}, inplace=True)                      # stray space in the column name
    feat = [c for c in b.columns if c not in ("Category", "Year", "Month", "Class")]
    assert len(feat) == 55 and list(b.columns) == list(m.columns)
    groups = {p: [c for c in feat if c.split(".")[0] == p] for p in PLUGINS}
    assert sum(len(v) for v in groups.values()) == 55
    # --- malware identifiers: <Category>-<Family>-<sample hash>-<snapshot>.raw
    p = m.Category.str.extract(r"^(\w+)-(.+?)-([0-9a-f]{30,64})-(\d+)\.raw$")
    assert p[0].notna().all()
    m["category"], m["family"], m["sample"], m["snapshot"] = p[0].str.lower(), p[1], p[2], p[3].astype(int)
    mm = m.Month.map(clean_month)
    m["month"] = [x[0] for x in mm]
    month_map = pd.DataFrame({"raw": m.Month.astype(str), "clean": [x[1] for x in mm]}).value_counts().reset_index()
    m["year"] = m.Year.astype(int)
    b["category"], b["family"], b["sample"], b["snapshot"] = "benign", "benign", "", 0
    b["month"], b["year"] = np.nan, -1
    b["block"] = np.arange(len(b)) // 10                                          # benign pseudo-groups (stated limit)
    # --- exact duplicates (within each class, before splitting); cross-class duplicates removed entirely
    n0b, n0m = len(b), len(m)
    b = b[~b.duplicated(subset=feat)].copy()
    m = m[~m.duplicated(subset=feat)].copy()
    key_b = pd.util.hash_pandas_object(b[feat], index=False)
    key_m = pd.util.hash_pandas_object(m[feat], index=False)
    cross_keys = set(key_b) & set(key_m)
    b = b[~key_b.isin(cross_keys)].copy()
    m = m[~key_m.isin(cross_keys)].copy()
    dedup = {"benign_rows": n0b, "malware_rows": n0m, "benign_dropped": int(n0b - len(b)),
             "malware_dropped": int(n0m - len(m)), "cross_class_duplicate_vectors": len(cross_keys)}
    # --- malware splits: temporal by (year, month); calibration = last 20% of training time, validation 10% before it
    m["t"] = m.year * 12 + m.month.fillna(6) - 1
    m_gdate = m.groupby("sample").t.min()
    m["gt"] = m["sample"].map(m_gdate)
    train = m[m.year <= 2018].sort_values(["gt", "sample", "snapshot"])
    gorder = train.drop_duplicates("sample")[["sample", "gt"]]
    cum = train.groupby("sample", sort=False).size().reindex(gorder["sample"]).cumsum() / len(train)
    split_of = {}
    for s, c in cum.items():
        split_of[s] = "fit" if c <= 0.70 + 1e-9 else ("validation" if c <= 0.80 + 1e-9 else "calibration")
    m["split"] = np.where(m.year >= 2019, "test", m["sample"].map(split_of))
    # --- benign: blocks of 10 assigned at random in the malware split proportions (equal base rate per split)
    share = m.split.value_counts(normalize=True)
    rng = np.random.default_rng(SEED)
    blocks = b.block.unique()
    rng.shuffle(blocks)
    cuts = np.cumsum([share.get(s, 0) for s in ("fit", "validation", "calibration", "test")])
    pos = np.arange(len(blocks)) / len(blocks)
    lab = np.select([pos < cuts[0], pos < cuts[1], pos < cuts[2]], ["fit", "validation", "calibration"], "test")
    b["split"] = b.block.map(dict(zip(blocks, lab)))
    b["group_id"] = "B" + b.block.astype(str)
    m["group_id"] = "M" + m["sample"]
    cols = ["group_id", "split", "category", "family", "sample", "snapshot", "year", "month"]
    allr = pd.concat([b[cols + feat], m[cols + feat]], ignore_index=True)
    allr.insert(0, "record_id", [f"E2-{i:05d}" for i in range(len(allr))])
    allr["malicious"] = (allr.category != "benign").astype(int)
    X = allr[feat].to_numpy(np.float32)
    np.save(os.path.join(out_dir, "e2_X.npy"), X)
    allr.drop(columns=feat).to_csv(os.path.join(out_dir, "e2_meta.csv"), index=False)
    json.dump({"features": feat, "groups": groups}, open(os.path.join(out_dir, "e2_feature_groups.json"), "w"), indent=1)
    month_map.to_csv(os.path.join(res_dir, "e2_month_cleaning.csv"), index=False)
    fam_split = pd.crosstab(allr.family, allr.split)
    fam_split.to_csv(os.path.join(res_dir, "e2_family_by_split.csv"))
    summ = {"dedup": dedup, "records": len(allr), "benign": int((allr.malicious == 0).sum()),
            "malicious": int(allr.malicious.sum()), "samples": int(m["sample"].nunique()),
            "split_counts": allr.groupby(["split", "malicious"]).size().unstack().to_dict(),
            "families_in_train_period": sorted(allr[(allr.malicious == 1) & (allr.split != "test")].family.unique().tolist()),
            "families_only_in_test": sorted(set(allr[allr.split == "test"].family) - set(allr[allr.split != "test"].family)),
            "years_train": [int(m[m.split != "test"].year.min()), int(m[m.split != "test"].year.max())],
            "month_strings_cleaned": int((month_map.raw.str.strip().str.lower() != month_map.clean).sum()),
            "plugin_groups": {k: len(v) for k, v in groups.items()}}
    json.dump(summ, open(os.path.join(res_dir, "e2_build_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
