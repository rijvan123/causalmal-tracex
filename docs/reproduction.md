# Reproduction guide

Author: Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India (rijvan.beg@gmail.com).

Run every script with `python -I`; keep downloads in their own folder and never execute them. Working folders default to `/home/user/...` and can be changed with the environment variables `CMT_S5_ROOT`, `S5_ROOT` and `CMT_S6_ROOT`. Seeds are fixed (base seed 20261208; at least five seeds per model).

1. Acquisition: `bash scripts/acquisition/s4_probe_hosts.sh`, then `bash scripts/acquisition/s4_clone.sh <raw_dir> <log>` (newest commits, `GIT_LFS_SKIP_SMUDGE=1`).
2. ATT&CK crosswalk: `python -I scripts/attack_crosswalk/attack_crosswalk.py` and `python -I scripts/attack_crosswalk/d1_coverage.py`; then `causalmal_tracex/fetch_lfs.py` (each LFS object accepted only if its SHA-256 equals the pointer oid).
3. Provenance and labels: `provenance.py` (Data Provenance Log and acquisition ledger), `d1_incidents.py` (v20.1 labels, de-duplication, groups, splits).
4. Features: `e1_parse_all.py`, `e1_build.py`, `d3_build.py`, `e2_build.py`, `e3_build.py`.
5. Interventions and checks: `replay_scan.py`, `replay.py`, `s4_interventions_run.py`, `leakage_rerandomise.py`, `splits.py`.
6. Experiments: `causalmal_tracex/s5/run.py` and the modules in `causalmal_tracex/s5/` (training, verification, metrics, tests, tamper, privacy, case study); `scripts/run/analyse_all.py` collects the results.
7. Comparison: scripts in `scripts/comparative/` (published-method reproductions and Table 4).
8. Figures: `scripts/figures/diagrams/fig*.py` (Figs. 1–6), `scripts/figures/results/` (Figs. 7–10 and Supplementary figures), and `panels_8item.py` / `stack_8item.py` for the 8-display-item version.

Every number in the article is read from the files in `results/`. Counterfactual values are labelled "counterfactual" in every output.
