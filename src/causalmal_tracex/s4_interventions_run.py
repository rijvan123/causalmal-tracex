# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""S4 run: semi-synthetic records, replay records and the intervention-leakage check (P6) for E1, E2 and E3.

Usage: python -I s4_interventions_run.py <derived_dir> <results_dir> <events_dir>
Seeds are fixed (SEED); every output records its setting so S5 can regenerate it.
"""
import functools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex import injection, interventions as iv, leakage, replay  # noqa: E402
from causalmal_tracex.e1_features import FeatureSpec, aggregate, load_incident_events, window_features  # noqa: E402
from causalmal_tracex.e1_intervene import ART_NAMES, SETTINGS_E1, run_incident  # noqa: E402

SEED = 20261208
AF_PREFIX = ("T1685", "T1070", "T1690")                                         # anti-forensic labels (v20.1)
G = {}


def init(events_dir, spec_json):
    G["events"], G["spec"] = events_dir, FeatureSpec.from_json(spec_json)


@functools.lru_cache(maxsize=64)
def events_of(oids):
    return load_incident_events(oids.split(";"), G["events"])


def e1_task(args):
    iid, oids, setting, seed = args
    ev = events_of(oids)
    r = run_incident(ev, G["spec"], setting, seed)
    fp = r["fp"]
    return iid, r["art0"], r["art1"], fp


def ss_task(split, inc_csv, meta_csv, seed):
    inc = pd.read_csv(inc_csv, dtype=str).fillna("")
    meta = pd.read_csv(meta_csv)
    rng = np.random.default_rng(seed)
    Xs, gt = injection.build(inc, lambda r: events_of(r.oids), G["spec"], split, rng, meta=meta)
    from causalmal_tracex.e1_intervene import artefacts
    arts = [artefacts(X, G["spec"], []) for X in Xs]
    T, d = G["spec"].T, G["spec"].d
    Xseq = np.stack([np.pad(X, ((0, T - len(X)), (0, 0))) for X in Xs]) if Xs else np.zeros((0, T, d), np.float32)
    agg = np.stack([aggregate(X) for X in Xs]) if Xs else np.zeros((0, 3 * d), np.float32)
    return split, Xseq.astype(np.float32), agg, np.array([len(X) for X in Xs]), gt, np.array(arts)


def main():
    derived, res, events_dir = sys.argv[1:4]
    e1d = os.path.join(derived, "e1")
    spec_json = os.path.join(e1d, "e1_feature_spec.json")
    inc_csv = os.path.join(res, "e1", "d1_incidents.csv")
    meta_csv = os.path.join(e1d, "e1_trace_meta.csv")
    inc = pd.read_csv(inc_csv, dtype=str).fillna("")
    tm = pd.read_csv(meta_csv)
    inc = inc.merge(tm[["incident_id", "n_events"]], on="incident_id")
    inc = inc[inc.n_events > 0].reset_index(drop=True)
    os.makedirs(os.path.join(res, "leakage"), exist_ok=True)
    os.makedirs(os.path.join(res, "semisyn"), exist_ok=True)
    os.makedirs(os.path.join(derived, "semisyn"), exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    # ---------------- E1 leakage set: matched selection (rho = 0.5) within anti-forensic-label strata
    af = inc.techniques_v20_1.map(lambda x: int(any(t.startswith(AF_PREFIX) for t in x.split(";") if t))).to_numpy()
    sel = iv.select_matched(af, 0.5, rng)
    tasks = []
    for i, r in inc.iterrows():
        setting = None
        if sel[i]:
            fam, var = SETTINGS_E1[rng.integers(len(SETTINGS_E1))]
            setting = (fam, var, float(rng.choice(iv.RATES)))
        tasks.append((r.incident_id, r.oids, setting, int(rng.integers(2**31))))
    with Pool(4, initializer=init, initargs=(events_dir, spec_json)) as pool:
        out = pool.map(e1_task, tasks, chunksize=4)
    A0 = np.array([o[1] for o in out])
    A1 = np.array([o[2] for o in out])
    fps = pd.DataFrame([o[3] for o in out])
    fam_code = pd.factorize(fps.family.fillna("none"))[0]
    var_code = pd.factorize(fps.get("variant", pd.Series([""] * len(fps))).fillna(""))[0]
    F = np.column_stack([A1 - A0, fps.get("rate", pd.Series(0.0, index=fps.index)).fillna(0).to_numpy(),
                         fps.get("removed_share", pd.Series(0.0, index=fps.index)).fillna(0).to_numpy(),
                         fps.get("n_added", pd.Series(0, index=fps.index)).fillna(0).to_numpy(),
                         fps.get("t_rel", pd.Series(0.0, index=fps.index)).fillna(0).to_numpy(), fam_code, var_code])
    grp = inc.group_id.to_numpy()
    targets = {"anti_forensic_label": af}
    labs = inc.techniques_v20_1.map(lambda x: {t.split(".")[0] for t in x.split(";") if t})
    top = pd.Series([t for L in labs for t in L]).value_counts().index[:5]
    for t in top:
        targets[f"technique_{t}"] = labs.map(lambda L: int(t in L)).to_numpy()
    for name, y in targets.items():
        r = leakage.artefact_only_auc(F, y, grp, seed=0)
        rows.append({"modality": "E1", "families": "all E1 settings (9 anti-forensic + 12 missingness)", "target": name, **r})
        # shortcut context: natural artefacts of the original records (not intervention leakage)
        r0 = leakage.artefact_only_auc(A0, y, grp, seed=0)
        rows.append({"modality": "E1", "families": "none (natural artefacts of the original records)", "target": name, **r0})
    # per-family E1 check (label = anti-forensic label)
    for fam in sorted(fps.family.fillna("none").unique()):
        if fam == "none":
            continue
        m = (fps.family.fillna("none") == fam).to_numpy() | (fps.family.fillna("none") == "none").to_numpy()
        r = leakage.artefact_only_auc(F[m], af[m], grp[m], seed=0)
        rows.append({"modality": "E1", "families": fam, "target": "anti_forensic_label", **r})
    fps.assign(incident_id=inc.incident_id).to_csv(os.path.join(res, "leakage", "e1_leakage_settings.csv"), index=False)
    pd.DataFrame(np.column_stack([A0, A1]), columns=[f"orig_{a}" for a in ART_NAMES] + [f"int_{a}" for a in ART_NAMES]) \
        .assign(incident_id=inc.incident_id).to_csv(os.path.join(res, "leakage", "e1_artefacts.csv"), index=False)
    # ---------------- semi-synthetic records per split (+ origin leakage)
    with Pool(4, initializer=init, initargs=(events_dir, spec_json)) as pool:
        ss = pool.starmap(ss_task, [(s, inc_csv, meta_csv, SEED + k) for k, s in
                                    enumerate(["fit", "validation", "calibration", "test"])])
    gts, arts_ss = [], []
    for split, Xseq, agg, lens, gt, arts in ss:
        np.save(os.path.join(derived, "semisyn", f"ss_{split}_X_seq.npy"), Xseq)
        np.save(os.path.join(derived, "semisyn", f"ss_{split}_X_agg.npy"), agg)
        np.save(os.path.join(derived, "semisyn", f"ss_{split}_lengths.npy"), lens)
        gts.append(gt)
        arts_ss.append(arts)
    gt = pd.concat(gts, ignore_index=True)
    gt.to_csv(os.path.join(res, "semisyn", "semisyn_ground_truth.csv"), index=False)
    gt.to_csv(os.path.join(derived, "semisyn", "semisyn_ground_truth.csv"), index=False)
    arts_ss = np.vstack([a for a in arts_ss if len(a)])
    gid = inc.set_index("incident_id").group_id
    Fo = np.vstack([A0, arts_ss])
    yo = np.r_[np.zeros(len(A0)), np.ones(len(arts_ss))]
    go = np.r_[grp, gt.background.map(gid).to_numpy()]
    r = leakage.artefact_only_auc(Fo, yo, go, seed=0)
    rows.append({"modality": "E1", "families": "semi-synthetic injection", "target": "origin (semi-synthetic vs real)", **r})
    # ---------------- replay records (log-destroying and file-deletion replays, fixed at S4)
    rep = pd.read_csv(os.path.join(res, "e1", "d1_replay_set.csv"))
    acts = pd.read_csv(os.path.join(res, "e1", "d1_antiforensic_action_events.csv"), dtype={"target": str}).fillna({"target": "unknown"})
    init(events_dir, spec_json)
    spec = G["spec"]
    rrows, RX0, RX1 = [], [], []
    af_ids = set(inc.incident_id[af == 1])
    for r in rep.itertuples():
        cls = "log" if r.eligible_log_replay else ("file_deletion" if (r.eligible_file_deletion_replay and r.incident_id in af_ids) else "")
        if not cls:
            continue
        o = inc[inc.incident_id == r.incident_id].iloc[0]
        ev = events_of(o.oids)
        collected = [bool((ev.ch == c).any()) for c in range(4)]
        if cls == "log":
            a = acts[(acts.incident_id == r.incident_id) & acts.action.isin(list(replay.LOG_ACTIONS))]
            la = [(replay.LOG_ACTIONS[x.action], int(x.ts), [c for c in replay.CHAN.get(str(x.target).lower(), [])
                                                             if collected[c]]) for x in a.itertuples()]
            kill = replay.replay_mask(ev, [x for x in la if x[2]])
        else:
            kill, _ = replay.file_delete_mask(ev)
        X0, m0 = window_features(ev, spec, collected=collected)
        X1, m1 = window_features(ev[~kill].reset_index(drop=True), spec, collected=collected)
        RX0.append(np.pad(X0, ((0, spec.T - len(X0)), (0, 0))))
        RX1.append(np.pad(X1, ((0, spec.T - len(X1)), (0, 0))))
        rrows.append({"incident_id": r.incident_id, "replay_class": cls, "split": o.split, "yml_path": o.yml_path,
                      "techniques_v20_1": o.techniques_v20_1, "n_events": len(ev), "n_destroyed": int(kill.sum()),
                      "windows_before": len(X0), "windows_after": len(X1), "tampered_before": len(m0["tampered"]),
                      "tampered_after": len(m1["tampered"])})
    rdf = pd.DataFrame(rrows)
    rdf.to_csv(os.path.join(res, "e1", "d1_replay_records.csv"), index=False)
    np.save(os.path.join(derived, "e1", "replay_X0_seq.npy"), np.stack(RX0).astype(np.float32))
    np.save(os.path.join(derived, "e1", "replay_X1_seq.npy"), np.stack(RX1).astype(np.float32))
    # ---------------- E2 leakage
    X2 = np.load(os.path.join(derived, "e2", "e2_X.npy"))
    m2 = pd.read_csv(os.path.join(derived, "e2", "e2_meta.csv"))
    g2 = json.load(open(os.path.join(derived, "e2", "e2_feature_groups.json")))
    feat = g2["features"]
    groups2 = {p: [feat.index(c) for c in cols] for p, cols in g2["groups"].items()}
    y2 = m2.malicious.to_numpy()
    benign_ref = X2[(m2.split == "fit").to_numpy() & (y2 == 0)]
    rows += e_tabular_leakage("E2", X2, y2, m2.group_id.to_numpy(), groups2, rng,
                              settings=[("missing", u, mch) for u in ("features", "groups") for mch in iv.MECHANISMS] +
                              [("hiding", "tamper", ""), ("hiding", "drop", "")], benign_ref=benign_ref)
    # ---------------- E3 leakage (label = head family, one-vs-rest for the five largest)
    X3 = np.load(os.path.join(derived, "e3", "e3_X.npy"))
    m3 = pd.read_csv(os.path.join(derived, "e3", "e3_meta.csv"), dtype={"family_head": str})
    b3 = json.load(open(os.path.join(derived, "e3", "e3_feature_groups.json")))["groups"]
    groups3 = {g: list(range(*v)) for g, v in b3.items()}
    fams = m3[m3.family_head != "other"].family_head.value_counts().index[:5]
    tmpl = iv.packer_template()
    for fam in fams:
        y3 = (m3.family_head == fam).astype(int).to_numpy()
        rows += e_tabular_leakage("E3", X3, y3, m3.group_id.to_numpy(), groups3, rng, target=f"family_{fam}",
                                  settings=[("missing", u, mch) for u in ("features", "groups") for mch in iv.MECHANISMS] +
                                  [("packing", "replace", ""), ("packing", "mask", ""), ("header", "tamper", "")],
                                  bounds=b3, template=tmpl)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(res, "leakage", "p6_leakage_check.csv"), index=False)
    print(out[["modality", "families", "target", "auc", "lo", "hi", "n", "pos", "supported"]].to_string())
    print(rdf.to_string())
    print(gt.groupby("split").size().to_dict())


def e_tabular_leakage(mod, X, y, groups_id, groups, rng, settings, target="malicious", benign_ref=None, bounds=None,
                      template=None):
    """Matched selection (rho = 0.5 within label strata), one random setting and rate per selected record,
    artefact vector = NaN share overall and per group, template-match share and zeroed-header share changes."""
    sel = iv.select_matched(y, 0.5, rng)
    Xi = X.copy()
    fam = np.full(len(X), -1)
    rate = np.zeros(len(X))
    idx = np.flatnonzero(sel)
    choice = rng.integers(len(settings), size=len(idx))
    rates = rng.choice(iv.RATES, size=len(idx))
    for k, (f, u, mch) in enumerate(settings):
        for r in iv.RATES:
            rr = idx[(choice == k) & (rates == r)]
            if not len(rr):
                continue
            sub = X[rr]
            if f == "missing":
                strata = y[rr]
                res = np.empty_like(sub)
                for s in np.unique(strata):                                       # stratified MNAR/MAR calibration
                    q = strata == s
                    res[q], _ = iv.e2_missingness(sub[q], groups, u, mch or "MCAR", r, rng)
                Xi[rr] = res
            elif f == "hiding":
                Xi[rr] = iv.e2_hiding(sub, groups, r, rng, benign_ref, mode=u)
            elif f == "packing":
                Xi[rr] = iv.e3_packing(sub, bounds, r, rng, template, mode=u)
            elif f == "header":
                Xi[rr] = iv.e3_header_tamper(sub, bounds, r, rng)
            fam[rr] = k
            rate[rr] = r
    def art(Z):
        cols = [np.isnan(Z).mean(1)] + [np.isnan(Z[:, c]).mean(1) for c in groups.values()]
        if template is not None:                                                  # packing: template's non-zero cells
            for g in ("strings", "section", "imports"):
                c = np.arange(*bounds[g])
                c = c[template[c] != 0]
                cols.append((Z[:, c] == template[c]).mean(1))
            h0, h1 = bounds["header"]
            cols.append((Z[:, h0 + 51:h1] == 0).all(1).astype(float))             # header: all version fields zero
        return np.column_stack(cols)
    F = np.column_stack([art(Xi) - art(X), fam, rate])
    out = [{"modality": mod, "families": "all " + mod + " settings", "target": target,
            **leakage.artefact_only_auc(F, y, groups_id, seed=0)}]
    for k, (f, u, mch) in enumerate(settings):
        m = (fam == k) | (fam == -1)
        out.append({"modality": mod, "families": f"{f}:{u}:{mch}".rstrip(":"), "target": target,
                    **leakage.artefact_only_auc(F[m], y[m], groups_id[m], seed=0)})
    return out


if __name__ == "__main__":
    main()
