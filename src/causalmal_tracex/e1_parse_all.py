# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Parse every D1 Windows XML log once (by content hash) into a pseudonymised event table (Parquet).

Usage: python -I e1_parse_all.py <d1_incidents.csv> <raw_logs_dir> <out_dir> <keys_dir> [workers]
Keys: logs of training-period incidents (fit, validation, calibration) are pseudonymised with kappa_train, logs of
test-period incidents with a separate kappa_test, so pseudonyms cannot link test records to training records
(the training key is generated for training data only). Keys are 256-bit random values that never leave keys/.
Resumable: an existing Parquet file is not parsed again.
"""
import json
import multiprocessing as mp
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex import e1_parse  # noqa: E402


def load_key(keys_dir, name):
    path = os.path.join(keys_dir, name)
    if not os.path.exists(path):
        with open(path, "wb") as fh:
            fh.write(os.urandom(32))                                              # 256-bit key, never from data
        os.chmod(path, 0o400)
    return open(path, "rb").read()


def work(args):
    oid, src, dst, key = args
    if os.path.exists(dst):
        return {"oid": oid, "status": "present"}
    t0 = time.time()
    df, st = e1_parse.parse_file(src, key)
    df.to_parquet(dst + ".part", index=False, compression="zstd")
    os.replace(dst + ".part", dst)
    return {"oid": oid, "status": "parsed", "seconds": round(time.time() - t0, 2), "bytes": os.path.getsize(src), **st}


def main():
    inc_csv, raw, out, keys = sys.argv[1:5]
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    os.makedirs(out, exist_ok=True)
    inc = pd.read_csv(inc_csv, dtype=str).fillna("")
    k_train, k_test = load_key(keys, "kappa_train.bin"), load_key(keys, "kappa_test.bin")
    split_of = {}
    for r in inc.itertuples():
        for o in r.oids.split(";"):
            split_of[o] = "test" if r.split == "test" else "train"
    jobs = []
    for o, sp in split_of.items():
        src = os.path.join(raw, o[:2], o + ".log")
        jobs.append((o, src, os.path.join(out, o + ".parquet"), k_test if sp == "test" else k_train))
    jobs.sort(key=lambda j: -os.path.getsize(j[1]))                               # largest first (load balance)
    log = open(os.path.join(out, "_parse_log.jsonl"), "a")
    with mp.Pool(workers) as pool:
        for i, res in enumerate(pool.imap_unordered(work, jobs)):
            log.write(json.dumps(res) + "\n"); log.flush()
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(jobs)}", flush=True)
    print("finished", len(jobs), flush=True)


if __name__ == "__main__":
    main()
