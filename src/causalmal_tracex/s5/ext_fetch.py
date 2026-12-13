# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Re-fetch the frozen D3 and O2 files listed in the S4 Data Provenance Log at their pinned commits (raw host,
commit hash in the URL) into a new empty directory, and check every SHA-256 against the log. Nothing fetched is
executed or unpacked to disk; O2 is analysed in place and never redistributed.

Usage: python -I ext_fetch.py <dataset ATTACK|D1|D3|O2> <provenance_csv> <empty_out_dir> <report_csv> [role]
"""
import concurrent.futures as cf
import csv
import hashlib
import os
import subprocess
import sys
import urllib.parse

REPO = {"ATTACK": "mitre-attack/attack-stix-data", "D1": "splunk/attack_data", "D3": "OTRF/Security-Datasets", "O2": "sbousseaden/EVTX-ATTACK-SAMPLES"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(row, out):
    url = f"https://raw.githubusercontent.com/{REPO[row['dataset']]}/{row['commit_or_version']}/" + \
        urllib.parse.quote(row["repo_path"], safe="/")
    dst = os.path.join(out, row["repo_path"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    for _ in range(2):
        r = subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "120",
                            "-o", dst, url], capture_output=True, text=True)
        if r.returncode == 0:
            break
    got = sha256(dst) if os.path.exists(dst) else ""
    return {"evidence_id": row["evidence_id"], "repo_path": row["repo_path"], "url": url, "curl_rc": r.returncode,
            "error": r.stderr.strip()[:200], "size_bytes": os.path.getsize(dst) if got else 0, "sha256": got,
            "sha256_s4": row["sha256"], "match": got == row["sha256"]}


def main():
    ds, prov, out, rep = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    if os.listdir(out):
        sys.exit("output directory must be new and empty")
    role = sys.argv[5] if len(sys.argv) > 5 else ""
    rows = [r for r in csv.DictReader(open(prov)) if r["dataset"] == ds and (not role or r["role"] == role)]
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda r: fetch(r, out), rows))
    with open(rep, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        w.writerows(res)
    print(ds, "files", len(res), "sha256 match", sum(r["match"] for r in res), "bytes", sum(r["size_bytes"] for r in res))


if __name__ == "__main__":
    main()
