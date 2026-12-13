# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Resumable S5 job runner: runs the pending jobs of a stage in parallel worker processes and stops submitting new
ones when the next job would not finish inside the chunk budget (prompt: foreground chunks of at most 10 minutes,
checkpoints to disk). Finished jobs leave WORK/done/<job id>.json (time, peak RSS, job summary).

Usage: python -I run.py <stage> [budget_s=540] [workers=2] [threads=2] [filter]
filter: comma-separated substrings of job ids; a token starting with '!' excludes matching jobs.
"""
import concurrent.futures as cf
import importlib
import json
import multiprocessing as mp
import os
import resource
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from causalmal_tracex.s5.common import SEEDS, WORK, jdump, say  # noqa: E402

DONE = os.path.join(WORK, "done")
E1_GRAPHS = ("g_full", "g_empty", "g_nolag")                                      # E1 graph ablations that are verified


def _init(threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["CMT_NJOBS"] = str(threads)
    import torch
    torch.set_num_threads(threads)


def _run(job):
    t0 = time.time()
    mod = importlib.import_module(job["module"])
    info = getattr(mod, job["fn"])(*job.get("args", []), **job.get("kwargs", {}))
    return {"id": job["id"], "seconds": time.time() - t0,
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, "info": info}


def jobs_for(stage):
    J = []
    T = "causalmal_tracex.s5.train"
    if stage == "train":
        for s in SEEDS:
            for mod, est in (("E2", 60), ("E3", 120), ("E1", 420)):
                J.append({"id": f"cmt_{mod}_s{s}", "module": T, "fn": "job_cmt", "args": [mod, s, "cmt"], "est": est})
        for s in SEEDS:
            for mod, est in (("E2", 450), ("E1", 150)):
                J.append({"id": f"r0_{mod}_s{s}", "module": T, "fn": "job_r0", "args": [mod, s], "est": est})
            if os.path.exists(os.path.join(DONE, f"r0_E3_s{s}.json")):                # first seed ran as one job
                continue
            for name, est in (("LightGBM", 460), ("XGBoost", 460), ("LogReg", 150), ("MLP", 120)):  # E3: one model per job
                J.append({"id": f"r0_E3_{name}_s{s}", "module": T, "fn": "job_r0", "args": ["E3", s, [name]], "est": est})
        for s in SEEDS:
            for mod, est in (("E2", 200), ("E3", 150), ("E1", 300)):
                J.append({"id": f"r2_{mod}_s{s}", "module": T, "fn": "job_r2", "args": [mod, s], "est": est})
        for s in SEEDS:
            for mod, est in (("E2", 30), ("E3", 60), ("E1", 300)):
                if mod == "E1" and s not in SEEDS[:3]:                              # E1 ablations: 3 seeds (CPU budget)
                    continue
                for v in ("deep0", "cmt_noinv", "cmt_nocf"):
                    J.append({"id": f"{v}_{mod}_s{s}", "module": T, "fn": "job_cmt", "args": [mod, s, v], "est": est,
                              "after": [f"cmt_{mod}_s{s}"]})
        from causalmal_tracex.s5.train import GRAPHS_OF
        for s in SEEDS:
            for mod, est in (("E2", 30), ("E3", 15), ("E1", 150)):
                for gv in GRAPHS_OF[mod]:
                    if mod == "E1" and (gv not in E1_GRAPHS or s not in SEEDS[:2]):   # E1: verified variants only
                        continue
                    J.append({"id": f"{gv}_{mod}_s{s}", "module": T, "fn": "job_graph", "args": [mod, s, gv], "est": est,
                              "after": [f"cmt_{mod}_s{s}"]})
    else:
        mod = importlib.import_module(f"causalmal_tracex.s5.{stage}")
        J = mod.jobs()
    return J


def main():
    stage = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 540
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    threads = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    filt = sys.argv[5] if len(sys.argv) > 5 else ""
    os.makedirs(DONE, exist_ok=True)
    t0 = time.time()
    done = lambda i: os.path.exists(os.path.join(DONE, i + ".json"))  # noqa: E731
    inc = [t for t in filt.split(",") if t and not t.startswith("!")]
    exc = [t[1:] for t in filt.split(",") if t.startswith("!")]
    sel = lambda i: (not inc or any(t in i for t in inc)) and not any(t in i for t in exc)  # noqa: E731
    pending = [j for j in jobs_for(stage) if not done(j["id"]) and sel(j["id"])]
    say(f"stage {stage}: {len(pending)} pending jobs, budget {budget:.0f}s, {workers} workers x {threads} threads")
    failed = set()
    with cf.ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(threads,),
                                max_tasks_per_child=1) as ex:
        running = {}
        while True:
            submitted = True
            while len(running) < workers and submitted:
                submitted = False
                for j in pending:
                    if any(not done(a) for a in j.get("after", [])) or j["id"] in failed:
                        continue
                    if time.time() - t0 + j.get("est", 60) > budget:
                        continue
                    running[ex.submit(_run, j)] = j
                    pending.remove(j)
                    submitted = True
                    break
            if not running:
                break
            left_s = t0 + budget + 30 - time.time()
            fin, _ = cf.wait(running, timeout=max(1.0, left_s), return_when=cf.FIRST_COMPLETED)
            if not fin and time.time() > t0 + budget + 30:                       # hard deadline: stop the chunk
                say("hard deadline: terminating " + ", ".join(j["id"] for j in running.values()) + " (rerun next chunk)")
                for p in list(getattr(ex, "_processes", {}).values()):
                    p.terminate()
                ex.shutdown(wait=False, cancel_futures=True)
                pending += list(running.values())
                running = {}
                break
            for f in fin:
                j = running.pop(f)
                try:
                    r = f.result()
                    jdump({**r, "job": j}, os.path.join(DONE, j["id"] + ".json"))
                    say(f"done {j['id']} in {r['seconds']:.1f}s (est {j.get('est')}) peak {r['peak_rss_mb']:.0f} MB")
                except Exception:                                                   # noqa: BLE001
                    failed.add(j["id"])
                    say(f"FAILED {j['id']}\n{traceback.format_exc()}")
    left = [j["id"] for j in pending]
    say(f"chunk end after {time.time() - t0:.0f}s; {len(left)} jobs left" + (f"; failed {sorted(failed)}" if failed else ""))


if __name__ == "__main__":
    main()
