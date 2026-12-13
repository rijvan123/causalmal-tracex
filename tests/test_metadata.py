# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.XXXXXXX
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_metadata_check_passes():
    r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_metadata.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout
