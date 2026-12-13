# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 shared set-up: paths, the S5 code tree, and the public code of the reproduced published methods.

The public repositories are cloned into PUB (one directory each, never executed from inside); their packages are
imported from those paths with `python -I`. Module stubs are registered only for imports that the reproduced code
paths never call (torchvision/timm in DomainBed's image networks; LIEF in EMBER's feature reader, which here only
reads stored vectors and parses no binary). Every value written by S6 code is 'measured'."""
import hashlib
import json
import os
import sys
import time
import types

S6 = os.environ.get("CMT_S6_ROOT", "/home/user/s6")
os.environ.setdefault("CMT_S5_ROOT", "/home/user/s5")
S5CODE = os.path.join(S6, "data", "s5res", "code")
PUB = os.path.join(S6, "pubcode")
PUBDATA = os.path.join(S6, "pubdata")
WORK = os.path.join(S6, "work")
RES = os.path.join(S6, "results")
SEED0 = 20261208
SEEDS = [SEED0 + k for k in range(5)]

REPOS = {   # name -> (clone directory, URL, licence file)
    "DomainBed": ("facebookresearch_DomainBed", "https://github.com/facebookresearch/DomainBed", "LICENSE"),
    "NOTEARS": ("xunzheng_notears", "https://github.com/xunzheng/notears", "LICENSE"),
    "CATENets": ("AliciaCurth_CATENets", "https://github.com/AliciaCurth/CATENets", "LICENSE"),
    "DiCE": ("interpretml_DiCE", "https://github.com/interpretml/DiCE", "LICENSE"),
    "MOTIF": ("boozallen_MOTIF", "https://github.com/boozallen/MOTIF", "LICENSE.md"),
    "EMBER": ("elastic_ember", "https://github.com/elastic/ember", "LICENSE.txt"),
}

if S5CODE not in sys.path:
    sys.path.insert(0, S5CODE)


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as fh:
        json.dump(obj, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(path + ".tmp", path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def repo_dir(name):
    return os.path.join(PUB, REPOS[name][0])


def _stub(name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    m.__s6_stub__ = True
    sys.modules[name] = m
    return m


def use_domainbed():
    """Import DomainBed's algorithms from the clone. torchvision and timm are imported at module level by
    domainbed/networks.py for the image featurizers only; the 1-D (tabular) featurizer is networks.MLP, so both are
    registered as empty stubs (recorded in the run log)."""
    if "torchvision" not in sys.modules:
        tv = _stub("torchvision")
        tv.models = _stub("torchvision.models")
    if "timm" not in sys.modules:
        _stub("timm")
    p = repo_dir("DomainBed")
    if p not in sys.path:
        sys.path.insert(0, p)
    from domainbed import algorithms, networks
    from domainbed.lib import fast_data_loader
    return algorithms, networks, fast_data_loader


def use_notears():
    p = repo_dir("NOTEARS")
    if p not in sys.path:
        sys.path.insert(0, p)
    from notears import linear
    return linear


def use_catenets():
    """Import CATENets' PyTorch TARNet without running catenets/__init__.py (which imports the dataset loaders and
    creates a data directory inside the clone): the package is registered with its path only."""
    p = os.path.join(repo_dir("CATENets"), "catenets")
    if "catenets" not in sys.modules:
        pkg = types.ModuleType("catenets")
        pkg.__path__ = [p]
        sys.modules["catenets"] = pkg
    import torch
    from catenets.models.torch.representation_nets import TARNet

    class TARNetS6(TARNet):
        """CATENets TARNet with one numerical guard: TARNet's loss adds penalty_disc x MMD(treated, control) with
        penalty_disc = 0, but the MMD is evaluated anyway and is infinite on a mini-batch without treated (or without
        control) records, so 0 x inf = NaN stops training. With penalty_disc = 0 the term is returned as an exact 0;
        the objective is unchanged."""

        def _maximum_mean_discrepancy(self, X, w):
            if self.penalty_disc == 0:
                return torch.zeros((), device=X.device)
            return super()._maximum_mean_discrepancy(X, w)
    return TARNetS6


def use_dice():
    p = repo_dir("DiCE")
    if p not in sys.path:
        sys.path.insert(0, p)
    import dice_ml
    assert os.path.realpath(dice_ml.__file__).startswith(os.path.realpath(p)), dice_ml.__file__
    return dice_ml


def use_ember():
    """EMBER's read_vectorized_features from the clone. ember/features.py imports LIEF (a PE parser) at module level;
    reading X_train.dat/y_train.dat needs no parser, so a stub with the version string MOTIF used (0.9.0) stands in."""
    if "lief" not in sys.modules:
        _stub("lief", __version__="0.9.0")
    p = repo_dir("EMBER")
    if p not in sys.path:
        sys.path.insert(0, p)
    import ember
    return ember


def provenance():
    """Commit, commit date and licence hash of every cloned repository (for the S6 record and README)."""
    import subprocess
    out = {}
    for name, (d, url, lic) in REPOS.items():
        p = os.path.join(PUB, d)
        if not os.path.isdir(p):
            continue
        c = subprocess.run(["git", "-C", p, "log", "-1", "--format=%H %cI"], capture_output=True, text=True).stdout.split()
        lp = os.path.join(p, lic)
        out[name] = {"url": url, "commit": c[0] if c else "", "commit_date": c[1] if len(c) > 1 else "",
                     "licence_file": lic, "licence_sha256": sha256(lp) if os.path.exists(lp) else "not checked out"}
    return out
