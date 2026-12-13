# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""D1 incidents: ATT&CK v20.1 label mapping, de-duplication, incident groups and the temporal, group-aware split.

Usage: python -I d1_incidents.py <d1_descriptors.csv> <d1_lfs_pointers.csv> <fetch.jsonl> <stix-20.1.json> <out_dir>
An incident is one D1 descriptor (YAML) with at least one Windows Security, System, Sysmon or PowerShell XML log.
Descriptors with identical log sets are duplicates and are merged before splitting (union of labels, earliest date);
descriptors that share some log files form one group, so a group never straddles two splits.
Split: train 2020-2024 (proper training 70%, validation 10%, calibration = last 20% of the training period, by date),
test 2025-2026 in half-year periods (prompt Section 2.4; S2 gate design; S3 calibration rule).
"""
import collections
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "s0_reused"))
import attack_crosswalk as ax  # noqa: E402  (S0 crosswalk: revoked-by chains to the current v20.1 IDs)

WIN4 = {"Sysmon", "Security", "PowerShell", "System"}


def main():
    desc_csv, ptr_csv, fetch_jsonl, stix, out = sys.argv[1:6]
    os.makedirs(out, exist_ok=True)
    bundle, _ = ax.load(stix)
    _, tactics, techniques, revoked_by = ax.build(bundle)
    tactic_id = {k: v[0] for k, v in tactics.items()}
    d = pd.read_csv(desc_csv, dtype=str).fillna("")
    p = pd.read_csv(ptr_csv, dtype=str).fillna("")
    verified = {json.loads(l)["oid"] for l in open(fetch_jsonl)
                if json.loads(l)["status"].endswith("verified")}               # only hash-verified logs are used
    import yaml  # descriptors are re-read only for the list of log files (safe_load; nothing executed)
    MEDIA = "https://media.githubusercontent.com/media/splunk/attack_data/master/"
    repo = os.path.join(os.path.dirname(os.path.dirname(fetch_jsonl)), "..", "..", "data", "raw", "d1_attack_data")
    repo = os.environ.get("D1_REPO", repo)
    by_oid = {r.oid: r for r in p.itertuples()}                               # channel family and size per oid

    def stub_oid(q):
        """oid of the LFS pointer stub at repo path q (several paths can point to the same oid)."""
        try:
            head = open(os.path.join(repo, q), "rb").read(400).decode("utf-8", "replace")
        except FileNotFoundError:
            return ""
        m = re.search(r"oid sha256:([0-9a-f]{64})", head)
        return m.group(1) if m else ""
    rows = []
    for r in d[d.n_win4_xml_channels.astype(int) >= 1].itertuples():
        y = yaml.safe_load(open(os.path.join(repo, r.yml_path), encoding="utf-8", errors="replace"))
        paths = []
        if isinstance(y.get("datasets"), list):
            paths = [str(x.get("path") or "").lstrip("/") for x in y["datasets"] if isinstance(x, dict)]
        else:
            paths = [str(u)[len(MEDIA):] for u in (y.get("dataset") or []) if str(u).startswith(MEDIA)]
        logs = []
        for q in paths:
            o = stub_oid(q)
            if o in verified and by_oid[o].channel_family in WIN4 and by_oid[o].xml == "1":
                logs.append((q, o, by_oid[o].channel_family))
        if not logs:
            continue
        legacy = [t for t in r.techniques_legacy.split(";") if t]
        cur, status = [], []
        for t in legacy:                                                        # map every label to v20.1
            c, st, _ = ax.map_id(t, techniques, revoked_by)
            status.append(f"{t}:{st}->{c or '-'}")
            if c:
                cur.append(c)
        cur = list(dict.fromkeys(cur))
        parents = list(dict.fromkeys(c.split(".")[0] for c in cur))
        tacs = sorted({tactic_id.get(ph, ph) for c in cur for ph in techniques[c]["tactics"]})
        try:                                                                    # dates such as 2024-5-3 -> 2024-05-03
            iso = pd.to_datetime(r.date.strip()[:10], format="mixed").strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            iso = ""
        rows.append({"incident_id": "", "yml_path": r.yml_path, "date": iso, "year": iso[:4],
                     "top_folder": r.top_folder, "label_source": r.label_source,
                     "techniques_legacy": ";".join(legacy), "label_mapping": ";".join(status),
                     "techniques_v20_1": ";".join(cur), "parents_v20_1": ";".join(parents), "tactics_v20_1": ";".join(tacs),
                     "family": r.malware_family, "oids": ";".join(sorted({o for _, o, _ in logs})),
                     "channels": ";".join(sorted({c for _, _, c in logs})), "n_logs": len({o for _, o, _ in logs}),
                     "log_bytes": sum(int(by_oid[o].size) for o in {o for _, o, _ in logs}),
                     "antiforensic_primary": r.antiforensic_primary})
    inc = pd.DataFrame(rows)
    # --- de-duplication: identical log sets -> one incident (union of labels, earliest date)
    n_before = len(inc)
    merged = []
    for oids, g in inc.groupby("oids", sort=False):
        g = g.sort_values("date")
        first = g.iloc[0].to_dict()
        if len(g) > 1:
            for col in ("techniques_legacy", "label_mapping", "techniques_v20_1", "parents_v20_1", "tactics_v20_1"):
                first[col] = ";".join(dict.fromkeys(x for s in g[col] for x in s.split(";") if x))
            first["family"] = ";".join(dict.fromkeys(f for f in g.family if f))
            first["merged_from"] = "|".join(g.yml_path)
        else:
            first["merged_from"] = ""
        merged.append(first)
    inc = pd.DataFrame(merged).sort_values(["date", "yml_path"]).reset_index(drop=True)
    inc["incident_id"] = [f"E1-{i:04d}" for i in range(len(inc))]
    # --- groups: incidents sharing any log file (union-find over oids)
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for r in inc.itertuples():
        os_ = r.oids.split(";")
        for o in os_[1:]:
            parent[find(o)] = find(os_[0])
    inc["group_id"] = [find(r.oids.split(";")[0]) [:12] for r in inc.itertuples()]
    # --- temporal split by date; a group takes the period of its earliest member
    inc = inc[inc.year.str.match(r"^\d{4}$")].copy()                            # undated descriptors excluded
    gmin = inc.groupby("group_id").date.min()
    inc["group_date"] = inc.group_id.map(gmin)
    inc["period"] = inc.group_date.map(lambda s: "train" if s[:4] <= "2024" else "test")
    inc["cross_period_duplicate"] = (inc.period == "train") & (inc.date.str[:4] >= "2025")
    n_cross = int(inc.cross_period_duplicate.sum())
    inc = inc[~inc.cross_period_duplicate].copy()                              # duplicates of training data removed
    tr = inc[inc.period == "train"].sort_values(["group_date", "group_id"])
    groups = list(dict.fromkeys(tr.group_id))
    n = len(groups)
    cut1, cut2 = int(round(0.7 * n)), int(round(0.8 * n))                       # 70% / 10% / last 20% by time
    role = {g: ("fit" if i < cut1 else "validation" if i < cut2 else "calibration") for i, g in enumerate(groups)}
    inc["split"] = [role.get(g, "") if p == "train" else "test" for g, p in zip(inc.group_id, inc.period)]
    inc["test_period"] = [("%sH%d" % (d[:4], 1 if d[5:7] <= "06" else 2)) if p == "test" else ""
                          for d, p in zip(inc.date, inc.period)]
    inc.to_csv(os.path.join(out, "d1_incidents.csv"), index=False)
    summ = {"descriptors_with_windows_xml": n_before, "after_dedup": int(len(merged)),
            "merged_duplicates": int(n_before - len(merged)), "dated_incidents": int(len(inc)),
            "groups": int(inc.group_id.nunique()), "multi_incident_groups": int((inc.group_id.value_counts() > 1).sum()),
            "cross_period_duplicates_removed": int(n_cross),
            "split_counts": inc.split.value_counts().to_dict(),
            "test_periods": inc.test_period.value_counts().sort_index().to_dict(),
            "split_date_ranges": {s: [g.date.min(), g.date.max()] for s, g in inc.groupby("split")},
            "no_technique_label": int((inc.techniques_v20_1 == "").sum())}
    json.dump(summ, open(os.path.join(out, "d1_incidents_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
