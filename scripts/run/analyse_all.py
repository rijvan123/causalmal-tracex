# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
# Orchestration used for the S5 run (copied from the workspace's scratch folder; only the paths are made
# configurable: S5_ROOT = working tree, S5_PY = Python of the pinned environment).
"""S5 analysis steps, one per process (each well inside 10 min). usage: analyse_all.py <step> [...]
steps: attr_E1 attr_E2 attr_E3 tests p3 vanalysis supp p6 summaries"""
import os, sys, time
sys.path.insert(0, os.path.join(os.environ.get("S5_ROOT", "/home/user/s5"), "code"))
import torch
torch.set_num_threads(int(os.environ.get("NTH", "2")))
import pandas as pd
from causalmal_tracex.s5.common import RES, say

for step in sys.argv[1:]:
    t0 = time.time()
    if step.startswith("attr_"):
        from causalmal_tracex.s5 import analysis as A
        A.attribution_tables(step[5:], R=2000)
    elif step == "tests":
        from causalmal_tracex.s5 import tests as T
        T.run_all()
    elif step == "p3":
        from causalmal_tracex.s5 import tests as T
        T.p3_tests(R=2000)
    elif step == "vanalysis":
        from causalmal_tracex.s5 import vanalysis as VA
        VA.run_all()
    elif step == "supp":
        from causalmal_tracex.s5 import supp as S
        sel = pd.read_csv(os.path.join(RES, "tests", "baseline_selection_on_validation.csv"))
        best = {m: g[g.best_R0_R2].model.iloc[0] for m, g in sel.groupby("modality")}
        say(f"best baselines on validation: {best}")
        S.run_all(best)
    elif step == "p6":
        from causalmal_tracex.s5 import p6
        p6.summarise()
    elif step == "summaries":
        from causalmal_tracex.s5 import summaries
        summaries.run_all()
    else:
        raise SystemExit(f"unknown step {step}")
    say(f"analysis step {step} done in {time.time() - t0:.0f}s")
