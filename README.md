# CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25144969.svg)](https://doi.org/10.5281/zenodo.25144969)
[![Licence: MIT](https://img.shields.io/badge/Licence-MIT-blue.svg)](LICENSE)

**Author:** Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
**E-mail:** rijvan.beg@gmail.com · **GitHub / Zenodo:** rijvan123
**Release:** v1.0.0 · **Archive:** https://doi.org/10.5281/zenodo.25144969

CausalMal-TraceX, a causal counterfactual deep-learning framework for attributing and verifying malware activities, learns structural causal models of Windows event logs (E1), volatile-memory features (E2) and portable executable features (E3); attributes MITRE ATT&CK v20.1 techniques and malware families by interventional effects; tests each attribution for necessity, sufficiency and invariance with counterfactuals; and releases an attribution only through a conformal verification gate that may abstain. Every step is recorded in a hash-chained, locally signed ledger (no RFC 3161 service is used). Every counterfactual value, figure panel and report line is labelled "counterfactual"; it is never presented as observed evidence.

## Repository layout

| Folder | Contents |
|---|---|
| `src/causalmal_tracex/` | Python package: acquisition and provenance (`fetch_lfs.py`, `provenance.py`, `ledger.py`), parsing and features (E1, E2, E3, D3), intervention generators (`interventions.py`, `e1_intervene.py`), semi-synthetic injection, replays, leakage checks, splits, models (`models/`: CausalMal-TraceX, baselines) and the experiment code (`s5/`: training, verification, metrics, statistical tests, tamper and privacy tests, case study) |
| `scripts/acquisition/` | host probes and dataset clones at fixed commits (Git LFS skipped, then fetched and hash-checked) |
| `scripts/attack_crosswalk/` | ATT&CK legacy-to-v20.1 crosswalk and D1 anti-forensic coverage |
| `scripts/run/` | run drivers and analysis |
| `scripts/comparative/` | reproductions of published methods (MOTIF LightGBM, NOTEARS, V-REx, DiCE) and the comparison tables |
| `scripts/figures/` | diagram sources (Figs. 1–6), results figures (Figs. 7–10) and the 8-item panel builders |
| `scripts/math_checks/` | SymPy checks of the mathematical model |
| `results/` | result files (CSV/JSON) behind every figure and table: S4 harness summaries, S5 experiments, S6 comparisons |
| `provenance/` | SHA-256 Data Provenance Log and the ATT&CK v20.1 crosswalk |
| `docs/` | reproduction guide and data notes |
| `tools/` | `check_metadata.py` (author fields and placeholders) and `update_doi.py` (inserts the Zenodo DOI) |
| `tests/` | ledger and metadata tests (`pytest`) |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
pytest
```

All experiments were run on CPU only (2–4 vCPUs, under 16 GB RAM, no GPU), with fixed seeds.

## Data

No dataset is redistributed. The scripts download each public dataset at the commit listed below, verify every Git LFS object against its pointer hash and record the SHA-256 of every file in `provenance/Data_Provenance_Log.csv`.

| ID | Dataset | Source | Commit | Licence |
|---|---|---|---|---|
| D1 | Splunk attack_data | https://github.com/splunk/attack_data | 6bb3c1b8 | Apache-2.0 |
| D2 | MemMal-D2024 | https://github.com/mpasco/MemMal-D2024 | c0504581 | Apache-2.0 |
| D3 | OTRF Security-Datasets | https://github.com/OTRF/Security-Datasets | d9d40ef1 | MIT |
| D4 | MOTIF (feature files only) | https://github.com/boozallen/MOTIF | 68525d48 | Booz Allen Public License v1.0 |
| O2 | EVTX-ATTACK-SAMPLES (analysed in place) | https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES | 4ceed2f4 | see repository |
| — | MITRE ATT&CK Enterprise v20.1 | https://github.com/mitre-attack/attack-stix-data | a8db2f52 | ATT&CK terms of use |

No live malware is downloaded, unpacked or executed; only feature tables, telemetry logs and metadata are used. Trained model weights are not released because of the membership-inference results; they can be rebuilt from the scripts. HMAC pseudonymisation and signing keys are generated locally and never shipped.

See `docs/reproduction.md` for the run order.

## Citation

Please cite the software and the article (see `CITATION.cff` and `CITATION.bib`):

> Beg, R. CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities (v1.0.0). Zenodo https://doi.org/10.5281/zenodo.25144969 (2026).

## Licence

Code: MIT, Copyright (c) 2026 Rijvan Beg. Datasets keep their own licences.

## Contact

Rijvan Beg, Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India · rijvan.beg@gmail.com
