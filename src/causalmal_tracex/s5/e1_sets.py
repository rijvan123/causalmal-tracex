# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S5: intervened E1 test sets for every intervention family and rate (event level for the 9 anti-forensic
settings, window level for the 12 missingness settings), plus the E1 intervention-leakage re-randomisation (S4 D5).

Each set is stored ragged (valid windows only) in WORK/e1_sets/<setting>@<rate>.npz with lengths and footprints.
The intervention seed depends only on (setting, rate, incident), so every model seed sees the same intervened data.
Usage: python -I e1_sets.py [budget_seconds]    (resumable: finished sets are skipped)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from causalmal_tracex import interventions as iv  # noqa: E402
from causalmal_tracex.e1_features import FeatureSpec, load_incident_events, window_features  # noqa: E402
from causalmal_tracex.e1_intervene import apply_setting, artefacts  # noqa: E402
from causalmal_tracex.s5.common import DERIVED, E1_AF, E1_MISS, RATES, S4RES, WORK_SETS, say, sid  # noqa: E402

OUT = os.path.join(WORK_SETS, "e1_sets")
G = {}


def init():
    G["spec"] = FeatureSpec.from_json(os.path.join(DERIVED, "e1", "e1_feature_spec.json"))
    inc = pd.read_csv(os.path.join(S4RES, "e1", "d1_incidents.csv"), dtype=str).fillna("")
    G["oids"] = dict(zip(inc.incident_id, inc.oids))


def events(iid):
    return load_incident_events(G["oids"][iid].split(";"), os.path.join(DERIVED, "e1_events"))


def af_task(args):
    iid, fam, var, rate = args
    ev = events(iid)
    spec = G["spec"]
    collected = [bool((ev.ch == c).any()) for c in range(4)]
    rng = np.random.default_rng(sid("E1", fam, var, rate, iid))
    ev1, fp = apply_setting(ev, fam, var, rate, rng)
    X1, m1 = window_features(ev1, spec, collected=collected)
    fp.update({"rate": rate, "removed_share": fp.get("n_removed", 0) / max(len(ev), 1), "incident_id": iid,
               "n_events": int(len(ev)), "n_events_after": int(len(ev1))})
    return iid, X1.astype(np.float32), fp, artefacts(X1, spec, m1["tampered"])


def clean_task(iid):
    ev = events(iid)
    collected = [bool((ev.ch == c).any()) for c in range(4)]
    X0, m0 = window_features(ev, G["spec"], collected=collected)
    return iid, X0.astype(np.float32), artefacts(X0, G["spec"], m0["tampered"])


def save_set(name, ids, Xs, fps, arts):
    L = np.array([len(x) for x in Xs])
    np.savez_compressed(os.path.join(OUT, name + ".npz.tmp.npz"), X=np.concatenate(Xs) if len(Xs) else np.zeros((0, 72)),
                        lengths=L, ids=np.array(ids), art=np.array(arts, np.float32))
    os.replace(os.path.join(OUT, name + ".npz.tmp.npz"), os.path.join(OUT, name + ".npz"))
    pd.DataFrame(fps).to_csv(os.path.join(OUT, name + "_footprints.csv"), index=False)


def load_set(name, T=240):
    """Padded [N, T, d] array, lengths and incident ids of a stored set."""
    z = np.load(os.path.join(OUT, name + ".npz"))
    L, Xf = z["lengths"], z["X"]
    X = np.zeros((len(L), T, Xf.shape[1]), np.float32)
    o = 0
    for r, l_ in enumerate(L):
        X[r, :l_] = Xf[o:o + l_]
        o += l_
    return X, np.maximum(L, 1), z["ids"], z["art"]


def main():
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 540
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    init()
    sp = pd.read_csv(os.path.join(S4RES, "splits", "e1_splits.csv"), dtype=str).fillna("")
    test_ids = sp[(sp.split == "test") & (sp.usable == "1")].incident_id.tolist()
    spec = G["spec"]
    # ---- clean test set re-windowed (identity check against the S4 arrays)
    if not os.path.exists(os.path.join(OUT, "clean@0.npz")):
        with Pool(4, initializer=init) as pool:
            out = pool.map(clean_task, test_ids, chunksize=8)
        save_set("clean@0", [o[0] for o in out], [o[1] for o in out], [{"incident_id": o[0]} for o in out],
                 [o[2] for o in out])
        say("clean set saved")
    # ---- anti-forensic settings (event level)
    todo = [(f, v, r) for f, v in E1_AF for r in RATES if not os.path.exists(os.path.join(OUT, f"{f}:{v}@{r}.npz"))]
    with Pool(4, initializer=init) as pool:
        for f, v, r in todo:
            if time.time() - t0 > budget:
                say("budget reached; rerun to continue")
                return
            out = pool.map(af_task, [(i, f, v, r) for i in test_ids], chunksize=8)
            save_set(f"{f}:{v}@{r}", [o[0] for o in out], [o[1] for o in out], [o[2] for o in out], [o[3] for o in out])
            say("saved", f, v, r, round(time.time() - t0, 1))
    # ---- missingness settings (window level, visible NaN cells)
    Xc, Lc, ids, _ = load_set("clean@0")
    for u, m in E1_MISS:
        for r in RATES:
            name = f"missing:{u}:{m}@{r}"
            if os.path.exists(os.path.join(OUT, name + ".npz")):
                continue
            Xs, fps, arts = [], [], []
            for j, iid in enumerate(ids):
                rng = np.random.default_rng(sid("E1", "missing", u, m, r, iid))
                X1, M = iv.e1_missingness(Xc[j, :Lc[j]], Lc[j], spec, u, m, r, rng)
                Xs.append(X1.astype(np.float32))
                fps.append({"incident_id": iid, "family": "missing", "variant": f"{u}:{m}", "rate": r,
                            "removed_share": float(M.mean())})
                arts.append(artefacts(X1, spec, []))
            save_set(name, list(ids), Xs, fps, arts)
        say("saved missing", u, m, round(time.time() - t0, 1))
    say("all E1 sets done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
