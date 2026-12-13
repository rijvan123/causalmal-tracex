# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Acquisition step (3) for D1: fetch Git LFS log files from the LFS media host and accept a file only if
its SHA-256 and size equal the 'oid sha256:' and 'size' lines of its pointer stub (prompt Section 2.4).

Usage: python -I fetch_lfs.py <d1_lfs_pointers.csv> <out_dir> <result.jsonl> [workers]
A mismatch is logged as an integrity failure, re-fetched once, then excluded. Files are stored by content
address (<out_dir>/<oid[:2]>/<oid>.log), so a log shared by several descriptors is fetched once. The run is
resumable: files already present with the right hash are not fetched again.
"""
import concurrent.futures as cf
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

MEDIA = "https://media.githubusercontent.com/media/splunk/attack_data/master/"  # LFS media host (prompt 2.4)
WIN4 = {"Sysmon", "Security", "PowerShell", "System"}                          # the four E1 channels


def sha256_file(path, bufsize=1 << 20):
    """Stream a file through SHA-256 (constant memory)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(bufsize), b""):
            h.update(block)
    return h.hexdigest()


def fetch_one(rec, out_dir):
    """Download one pointer target, check it against the pointer, retry once on mismatch."""
    oid, size, path = rec["oid"], int(rec["size"]), rec["path"]
    dest = os.path.join(out_dir, oid[:2], oid + ".log")                    # content-addressed store
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) == size and sha256_file(dest) == oid:
        return {"path": path, "oid": oid, "size": size, "status": "present_verified", "attempts": 0,
                "local": dest, "url": MEDIA + path}
    attempts, status, got_hash, got_size = 0, "", "", 0
    for attempts in (1, 2):                                                  # first try + one re-fetch
        tmp = dest + ".part"
        t0 = time.time()
        res = subprocess.run(["curl", "-sS", "-L", "--fail", "--max-time", "900", "-o", tmp, MEDIA + path],
                             capture_output=True, text=True)              # curl uses the workspace proxy and CA
        if res.returncode != 0:
            status = f"download_error(curl {res.returncode}: {res.stderr.strip()[:120]})"
            continue
        got_size, got_hash = os.path.getsize(tmp), sha256_file(tmp)
        if got_hash == oid and got_size == size:                           # pointer check (accept rule)
            os.replace(tmp, dest)
            return {"path": path, "oid": oid, "size": size, "status": "fetched_verified", "attempts": attempts,
                    "local": dest, "url": MEDIA + path, "seconds": round(time.time() - t0, 2)}
        status = "integrity_failure(sha256 or size mismatch)"
        os.remove(tmp)
    return {"path": path, "oid": oid, "size": size, "status": "excluded:" + status, "attempts": attempts,
            "local": "", "url": MEDIA + path, "got_sha256": got_hash, "got_size": got_size}


def main():
    pointers_csv, out_dir, result_jsonl = sys.argv[1:4]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    rows = [r for r in csv.DictReader(open(pointers_csv))
            if r["channel_family"] in WIN4 and r["xml"] == "1" and r["kind"] == "lfs_pointer" and r["oid"]]
    rows.sort(key=lambda r: int(r["size"]))                                  # small files first
    print(f"{len(rows)} Windows XML LFS files, {sum(int(r['size']) for r in rows) / 1e9:.3f} GB", flush=True)
    done = 0
    with open(result_jsonl, "a") as out, cf.ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(lambda r: fetch_one(r, out_dir), rows):
            res["checked_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            out.write(json.dumps(res) + "\n"); out.flush()
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(rows)}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
