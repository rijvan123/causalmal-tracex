# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# Orchestration used for the S5 run (copied from the workspace's scratch folder; only the paths are made
# configurable: S5_ROOT = working tree, S5_PY = Python of the pinned environment).
import os, sys, collections
sys.path.insert(0, os.path.join(os.environ.get("S5_ROOT", "/home/user/s5"), "code"))
from causalmal_tracex.s5 import run
stages = sys.argv[1:] or ["train"]
for st in stages:
    J = run.jobs_for(st)
    done = lambda i: os.path.exists(os.path.join(run.DONE, i + ".json"))
    pend = [j for j in J if not done(j["id"])]
    ready = [j for j in pend if all(done(a) for a in j.get("after", []))]
    print(f"{st}: total {len(J)} done {len(J)-len(pend)} pending {len(pend)} ready {len(ready)} est_pending {sum(j.get('est',60) for j in pend)}s")
    c = collections.Counter("_".join(j["id"].split("_")[:2]) for j in pend)
    print("  ", dict(c))
