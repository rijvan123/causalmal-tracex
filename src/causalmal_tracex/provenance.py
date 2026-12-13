# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Acquisition step (3): Data Provenance Log and 'acquire' ledger entries for every input file.

Usage: python -I provenance.py <raw_root> <s4_logs_dir> <out_csv> <ledger.jsonl> <ledger_close.json> <keys_dir>
Every file read by S4 is hashed with SHA-256 and logged with source URL, commit or version, licence, size and
access date; D1 logs also carry their LFS pointer check. Acquired files are then made read-only (write-once store);
derived data are written elsewhere.
"""
import csv
import glob
import hashlib
import json
import os
import stat
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex.ledger import Ledger, verify_ledger  # noqa: E402

LICENCES = {  # read from each repository's licence file on 8 Dec 2026 (see licences/ copies)
    "D1": "Apache-2.0", "D2": "Apache-2.0", "D3": "MIT", "D4": "Booz Allen Public License v1.0",
    "O2": "GPL-3.0 text in LICENSE.GPL (analysed in place, never redistributed)",
    "ATTACK": "MITRE ATT&CK Terms of Use (LICENSE.txt)",
}
REPOS = {  # dataset id -> (local clone dir, public repository URL, raw-file base)
    "D1": ("d1_attack_data", "https://github.com/splunk/attack_data", "https://raw.githubusercontent.com/splunk/attack_data/master/"),
    "D3": ("d3_security_datasets", "https://github.com/OTRF/Security-Datasets", "https://raw.githubusercontent.com/OTRF/Security-Datasets/master/"),
    "D4": ("d4_motif", "https://github.com/boozallen/MOTIF", "https://raw.githubusercontent.com/boozallen/MOTIF/main/"),
    "O2": ("o2_evtx_attack_samples", "https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES", "https://raw.githubusercontent.com/sbousseaden/EVTX-ATTACK-SAMPLES/master/"),
    "ATTACK": ("attack_stix_data", "https://github.com/mitre-attack/attack-stix-data", "https://raw.githubusercontent.com/mitre-attack/attack-stix-data/master/"),
}
D2_BASE = "https://raw.githubusercontent.com/mpasco/MemMal-D2024/main/Benign%20and%20Malware%20Features-CSV%20Files/"
D2_FILES = {"memmal_malware.csv": "All%20Malware%20Samples-Combined2006-2021.csv",
            "memmal_benign.csv": "All%20Benign%20Samples-combined.csv"}
D2_COMMIT = "c0504581b8e5c551cebd9049a46c69032cab7374"  # repository HEAD read at S0 and unchanged (raw files from main)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git_heads(clone_log):
    """dir -> (commit, commit date) from the S4 clone log."""
    heads = {}
    for line in open(clone_log):
        p = line.split()
        if len(p) == 4 and len(p[1]) == 40:
            heads[p[0]] = (p[1], p[2])
    return heads


def make_read_only(path):
    """Write-once store: remove write permission from an acquired file."""
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def main():
    raw, logs, out_csv, ledger_path, close_json, keys = sys.argv[1:7]
    heads = git_heads(os.path.join(logs, "s4_git_clone.log"))
    access = time.strftime("%Y-%m-%d", time.gmtime())
    rows = []

    def add(ds, role, repo_path, url, commit, cdate, local, oid="", check="n/a", note=""):
        rows.append({"dataset": ds, "role": role, "repo_path": repo_path, "source_url": url, "commit_or_version": commit,
                     "commit_date": cdate, "licence": LICENCES.get(ds, ""), "size_bytes": os.path.getsize(local),
                     "sha256": sha256_file(local), "lfs_pointer_oid": oid, "pointer_check": check,
                     "access_date_utc": access, "local_path": os.path.relpath(local, raw), "note": note})

    # D1: descriptors (YAML) and Windows XML logs fetched from the LFS media host
    d1dir, d1url, d1raw = REPOS["D1"]
    c1, d1date = heads[d1dir]
    for yml in sorted(glob.glob(os.path.join(raw, d1dir, "datasets", "**", "*.yml"), recursive=True)):
        rel = os.path.relpath(yml, os.path.join(raw, d1dir))
        add("D1", "descriptor", rel, d1raw + rel, c1, d1date, yml)
    for line in open(os.path.join(logs, "d1_lfs_fetch.jsonl")):
        r = json.loads(line)
        if r["status"].endswith("verified"):
            add("D1", "windows_xml_log", r["path"], r["url"], c1, d1date, r["local"], oid=r["oid"],
                check="sha256 and size equal pointer", note="LFS media host")
        else:
            rows.append({"dataset": "D1", "role": "windows_xml_log", "repo_path": r["path"], "source_url": r["url"],
                         "commit_or_version": c1, "commit_date": d1date, "licence": LICENCES["D1"], "size_bytes": "",
                         "sha256": "", "lfs_pointer_oid": r["oid"], "pointer_check": r["status"],
                         "access_date_utc": access, "local_path": "", "note": "excluded after one re-fetch"})
    # D2: two combined CSV files from the raw-file host
    for local_name, remote in D2_FILES.items():
        add("D2", "feature_table", "Benign and Malware Features-CSV Files/" + remote.replace("%20", " "),
            D2_BASE + remote, D2_COMMIT, "2024-04-27T21:53:22+10:00", os.path.join(raw, "d2_memmal", local_name))
    # D3: Windows host/network zip files and the dataset metadata (ATT&CK mappings)
    d3dir, d3url, d3raw = REPOS["D3"]
    c3, d3date = heads[d3dir]
    for f in sorted(glob.glob(os.path.join(raw, d3dir, "datasets", "atomic", "windows", "**", "*.zip"), recursive=True)):
        rel = os.path.relpath(f, os.path.join(raw, d3dir))
        add("D3", "telemetry_zip", rel, d3raw + rel, c3, d3date, f)
    for f in sorted(glob.glob(os.path.join(raw, d3dir, "datasets", "atomic", "_metadata", "SDWIN-*.yaml"))):
        rel = os.path.relpath(f, os.path.join(raw, d3dir))
        add("D3", "metadata", rel, d3raw + rel, c3, d3date, f)
    # D4: feature files only (MOTIF.7z is an LFS pointer that is never fetched)
    d4dir, d4url, d4raw = REPOS["D4"]
    c4, d4date = heads[d4dir]
    for name in ("X_train.dat", "y_train.dat", "motif_dataset.jsonl", "motif_families.csv", "motif_reports.csv"):
        add("D4", "features_or_labels", "dataset/" + name, d4raw + "dataset/" + name, c4, d4date,
            os.path.join(raw, d4dir, "dataset", name))
    # O2: EVTX files, analysed in place for gap and tamper detection only
    o2dir, o2url, o2raw = REPOS["O2"]
    c2, o2date = heads[o2dir]
    for f in sorted(glob.glob(os.path.join(raw, o2dir, "**", "*.evtx"), recursive=True)):
        rel = os.path.relpath(f, os.path.join(raw, o2dir))
        add("O2", "evtx", rel, o2raw + rel.replace(" ", "%20"), c2, o2date, f, note="never redistributed")
    # ATT&CK Enterprise v20.1 STIX bundle and the collection index
    adir, aurl, araw = REPOS["ATTACK"]
    ca, adate = heads[adir]
    for rel in ("enterprise-attack/enterprise-attack-20.1.json", "index.json"):
        add("ATTACK", "stix", rel, araw + rel, ca, adate, os.path.join(raw, adir, rel))
    # licence files read on 8 Dec 2026
    for f in sorted(glob.glob(os.path.join(raw, "licences", "*_LICENSE.txt"))):
        if os.path.getsize(f) > 100:
            rows.append({"dataset": os.path.basename(f).split("_")[0].upper(), "role": "licence_text",
                         "repo_path": os.path.basename(f), "source_url": "raw.githubusercontent.com (see note)",
                         "commit_or_version": "default branch", "commit_date": "", "licence": "",
                         "size_bytes": os.path.getsize(f), "sha256": sha256_file(f), "lfs_pointer_oid": "",
                         "pointer_check": "n/a", "access_date_utc": access, "local_path": os.path.relpath(f, raw),
                         "note": "licence file read for the licence column"})

    # evidence IDs, ledger entries and the write-once store
    led = Ledger(ledger_path, os.path.join(keys, "ledger_ed25519.pem"), actor="acquisition")
    for i, r in enumerate(rows):
        r["evidence_id"] = f"{r['dataset']}-{i:05d}"
        if r["sha256"]:
            led.append(r["evidence_id"], r["sha256"], "acquire")
            make_read_only(os.path.join(raw, r["local_path"]))
    close = led.close_run(close_json)
    cols = ["evidence_id", "dataset", "role", "repo_path", "source_url", "commit_or_version", "commit_date", "licence",
            "size_bytes", "sha256", "lfs_pointer_oid", "pointer_check", "access_date_utc", "local_path", "note"]
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    lookup = {r["evidence_id"]: os.path.join(raw, r["local_path"]) for r in rows if r["sha256"]}
    problems = verify_ledger(ledger_path, close_json, lambda eid: sha256_file(lookup[eid]) if eid in lookup else None)
    print(json.dumps({"files": len(rows), "acquired": sum(1 for r in rows if r["sha256"]),
                      "merkle_root": close["merkle_root"], "n": close["n_entries"],
                      "verification_walk_problems": problems}, indent=1))


if __name__ == "__main__":
    main()
