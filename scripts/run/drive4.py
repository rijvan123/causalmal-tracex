# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# Orchestration used for the S5 run (copied from the workspace's scratch folder; only the paths are made
# configurable: S5_ROOT = working tree, S5_PY = Python of the pinned environment).
"""Run S5 job runners asynchronously under a thread budget, re-reading code/run/lanes.json every loop. Running runners
are found from the process table (so runners started by an earlier driver count), each key has at most one runner,
and key filters are disjoint, so no job runs twice concurrently. Each runner stops itself inside 595 s (budget 540 s)
and checkpoints every finished job."""
import json, os, subprocess, sys, time
ROOT = os.environ.get("S5_ROOT", "/home/user/s5")
sys.path.insert(0, os.path.join(ROOT, "code"))
from causalmal_tracex.s5 import run

PY = os.environ.get("S5_PY", "/home/user/venv/bin/python")
CFG = os.path.join(ROOT, "code", "run", "lanes.json")


def ready(stage, filt):
    J = run.jobs_for(stage)
    done = lambda i: os.path.exists(os.path.join(run.DONE, i + ".json"))
    inc = [t for t in filt.split(",") if t and not t.startswith("!")]
    exc = [t[1:] for t in filt.split(",") if t.startswith("!")]
    sel = lambda i: (not inc or any(t in i for t in inc)) and not any(t in i for t in exc)
    return sum(1 for j in J if not done(j["id"]) and sel(j["id"]) and all(done(a) for a in j.get("after", [])))


def selected(stage, filt):
    """Pending job ids a key's filter selects (dependencies ignored)."""
    done = lambda i: os.path.exists(os.path.join(run.DONE, i + ".json"))
    inc = [t for t in filt.split(",") if t and not t.startswith("!")]
    exc = [t[1:] for t in filt.split(",") if t.startswith("!")]
    sel = lambda i: (not inc or any(t in i for t in inc)) and not any(t in i for t in exc)
    return {j["id"] for j in run.jobs_for(stage) if not done(j["id"]) and sel(j["id"])}


def running_keys():
    """{(stage, filter): threads} of the runner processes alive now."""
    out = {}
    ps = subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines()
    for line in ps:
        if not line.startswith(PY) or "s5/run.py" not in line:
            continue
        a = line.split()
        k = a.index("code/causalmal_tracex/s5/run.py")
        rest = a[k + 1:]
        stage, th = rest[0], int(rest[3])
        filt = rest[4] if len(rest) > 4 else ""
        out[(stage, filt)] = th
    return out


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


os.chdir(ROOT)
idle = 0
while True:
    cfg = json.load(open(CFG))
    run_k = running_keys()
    used = sum(run_k.values())
    started = 0
    for key in cfg["keys"]:
        st, f, th, lg = key[:4]
        reserve = len(key) > 4 and key[4]
        if (st, f) in run_k:
            continue
        if used + th > cfg["budget"]:
            if reserve and ready(st, f) > 0:                             # hold the next free threads for this key
                break
            continue
        mine = selected(st, f)                                          # never overlap a running key's jobs
        if any(st2 == st and (mine & selected(st2, f2)) for (st2, f2) in run_k):
            continue
        if ready(st, f) > 0:
            cmd = (f'timeout 595 {PY} -I -u code/causalmal_tracex/s5/run.py {st} 540 1 {th} "{f}" 2>&1 '
                   f'| grep --line-buffered -v "Warning\\|warn(" >> logs/{lg}.log; echo CHUNK_END >> logs/{lg}.log')
            subprocess.Popen(["bash", "-c", cmd], start_new_session=True)
            run_k[(st, f)] = th
            used += th
            started += 1
            log("runner started", (st, f), "threads", th, "busy", used)
    if not run_k:
        idle += 1
        if idle >= 3:
            log("nothing ready and nothing running; stop")
            break
    else:
        idle = 0
    time.sleep(5 if started == 0 else 3)
