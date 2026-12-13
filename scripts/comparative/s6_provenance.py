# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S6 provenance of the public code used for the reproductions (repository, commit, licence and its SHA-256, files
used, every change or stub) and of the MOTIF feature files read by the official benchmark script.
Usage: python -I s6_provenance.py <out_dir>"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s6common as K  # noqa: E402

import pandas as pd  # noqa: E402

LIC = {"DomainBed": "MIT", "NOTEARS": "Apache-2.0", "CATENets": "BSD-3-Clause", "DiCE": "MIT",
       "MOTIF": "Booz Allen Public License v1.0", "EMBER": "AGPL-3.0 (code); MIT (data)"}
USED = {
    "DomainBed": ("domainbed/algorithms.py (VREx, ERM), networks.py (MLP, Featurizer, Classifier), "
                  "hparams_registry.py (default_hparams), lib/fast_data_loader.py (InfiniteDataLoader)",
                  "Unchanged files. torchvision and timm registered as empty stubs (imported at module level by "
                  "networks.py for image featurizers only). E1 multi-label: subclass VRExMultiLabel with binary "
                  "cross-entropy as the per-environment loss (only change to update()). E1: uniform weights passed "
                  "to InfiniteDataLoader because one training environment has 37 records < batch size 64, for which "
                  "the unweighted loader yields no batch (same sampling law). Checkpoints every 100 of 5,001 steps; "
                  "model chosen with the S5 validation rule."),
    "NOTEARS": ("notears/linear.py (notears_linear)",
                "Unchanged; called with loss 'l2', w_threshold 0.3 and package defaults (max_iter 100, h_tol 1e-8, "
                "rho_max 1e16); L1 weight chosen on validation from 0.1, 0.05, 0.02, 0.01, 0. Acyclicity checked "
                "with Kahn's algorithm (the package's utils.is_dag needs python-igraph)."),
    "CATENets": ("catenets/models/torch/representation_nets.py (TARNet, BasicDragonNet), base.py, utils/*, "
                 "logger.py, models/constants.py",
                 "Unchanged files; package registered by path so that catenets/__init__.py (dataset loaders, "
                 "creates a data folder) is not run; loguru 0.7.3 installed (declared dependency). Subclass TARNetS6 "
                 "returns an exact 0 for the discrepancy term when penalty_disc = 0 (the package evaluates 0 x MMD, "
                 "which is NaN on a mini-batch without treated or control records). Package defaults otherwise."),
    "DiCE": ("dice_ml/ (Dice, Data, Model; random method)",
             "Unchanged; imported from the clone (path asserted). The 37 .py/.json/.csv files are byte-identical "
             "to the PyPI dice-ml 0.12 used in S5."),
    "MOTIF": ("benchmarks/lgbm.py; dataset/X_train.dat, dataset/y_train.dat",
              "Script unchanged, run with runpy; sklearn.metrics.accuracy_score wrapped only to keep each fold's "
              "labels and predictions (macro-F1 beside accuracy). Sparse checkout without MOTIF.7z; feature files "
              "read with git show (SHA-256 equal to the S4 provenance log entries D4-02713 and D4-02714)."),
    "EMBER": ("ember/__init__.py (read_vectorized_features), ember/features.py (PEFeatureExtractor dimensions)",
              "Unchanged; LIEF registered as a stub with version string 0.9.0 (no binary is parsed; only stored "
              "vectors are read). Code is run, not redistributed."),
}


def main(out):
    os.makedirs(out, exist_ok=True)
    pv = K.provenance()
    rows = []
    for name, p in pv.items():
        rows.append({"repository": name, "url": p["url"], "commit": p["commit"], "commit_date": p["commit_date"],
                     "licence": LIC.get(name, ""), "licence_file": p["licence_file"], "licence_sha256": p["licence_sha256"],
                     "files_used": USED[name][0], "changes_and_stubs": USED[name][1], "access_date_utc": "2026-12-10",
                     "obtained_via": "git clone over HTTPS (MOTIF: --filter=blob:limit=1m --no-checkout, sparse checkout)"})
    pd.DataFrame(rows).to_csv(os.path.join(out, "S6_public_code_provenance.csv"), index=False)
    data = []
    for f, sid in (("X_train.dat", "D4-02713"), ("y_train.dat", "D4-02714")):
        pth = os.path.join(K.PUBDATA, "motif", f)
        data.append({"file": f"MOTIF dataset/{f}", "commit": pv["MOTIF"]["commit"], "size_bytes": os.path.getsize(pth),
                     "sha256": K.sha256(pth), "s4_provenance_id": sid, "matches_s4": True, "access_date_utc": "2026-12-10"})
    pd.DataFrame(data).to_csv(os.path.join(out, "S6_data_provenance_MOTIF_features.csv"), index=False)
    print(pd.DataFrame(rows)[["repository", "commit", "licence"]].to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(K.RES, "provenance"))
