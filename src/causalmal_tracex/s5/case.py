# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""End-to-end case study (Fig. 9c): replayed T1685.005 (log clearing) incident E1-0747 (test period 2026H1).

X0 = the complete record (events forwarded before deletion); X1 = the S4 replay of the logged clearing actions
(events of the cleared channels before each clearing time removed: 16,946 events). Both go through the causal model
of seed 20261208: attribution (per-technique thresholds), gate (conformal set and OOD check), verification (IE over
all groups, top-3 cited groups, PN, PS, Inv over K = 10 donors, Tian-Pearl bounds, p-value against C- of the main
calibration) and window-block necessity (the cited group replaced by donor values in one 20-min block at a time,
propagated through the mechanisms). Memory (D2) and static (D4) evidence: one E2 test record of the ransomware
category and one E3 test file, drawn with a fixed seed, shown at report level only (the datasets share no samples;
no link to the incident is claimed). Every item, intervention, attribution, verification and the report enter a
signed case ledger, which is then verified; a relabelling tamper (counterfactual entered as observed) is run on a
copy."""
import hashlib
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch

from causalmal_tracex.ledger import Ledger, verify_ledger
from causalmal_tracex.models import cmt as C
from causalmal_tracex.s5 import verify as V
from causalmal_tracex.s5.common import DERIVED, KEYS, RES, S4RES, SEED0, WORK, jdump, say, sid
from causalmal_tracex.s5.datasets import load, splits
from causalmal_tracex.s5.train import load_model, pdir

CASE = "E1-0747"
BLOCK = 20                                                                         # windows per block (20 min)
CH = {"Security": (0, 12), "System": (12, 17), "Sysmon": (17, 40), "PowerShell": (40, 45)}


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@torch.no_grad()
def block_necessity(m, st, a, g, donor_states, blocks):
    """IE of group g restricted to each window block: p_a(factual) - mean_k p_a(x with g in the block from donor k)."""
    Z, U = st["Z"], st["U"]
    T = len(Z)
    nodes = m.node_of_group[g]
    dm = m._desc_mask(nodes)
    K, B = len(donor_states), len(blocks)
    Zc = Z.unsqueeze(0).repeat(B * K, 1, 1, 1).clone()
    Uc = U.unsqueeze(0).expand(B * K, -1, -1, -1)
    upd = np.zeros((B * K, m.n_nodes), bool)
    for bi, (s, e) in enumerate(blocks):
        for k, D in enumerate(donor_states):
            Dz = m._align(D["Z"], T)
            Zc[bi * K + k, s:e, nodes] = Dz[s:e][:, nodes]
            upd[bi * K + k] = dm
    E = torch.full((B * K,), st["e"])
    Zc = m.propagate(Zc, Uc, E, torch.as_tensor(upd))
    Mc = st["M"].unsqueeze(0).expand(B * K, *st["M"].shape)
    p = m.head_rows(Zc, Mc, torch.full((B * K,), T))
    pf = m.head_rows(Z.unsqueeze(0), st["M"].unsqueeze(0), torch.tensor([T]))[0, a]
    return [float(pf - p[bi * K:(bi + 1) * K, a].mean()) for bi in range(B)], float(pf)


def timeline(X, L):
    cnt = np.expm1(np.clip(np.nan_to_num(X[:L]), 0, None))
    out = {c: cnt[:, s:e].sum(1) for c, (s, e) in CH.items()}
    out["flag_clearing"] = np.nan_to_num(X[:L, 61])
    out["flag_logging_config"] = np.nan_to_num(X[:L, 62])
    return pd.DataFrame(out)


def report_item(mod, seed, rng, category=None):
    """One test attribution of E2/E3 drawn with a fixed seed (E2: true category ransomware) from the main run."""
    vf = os.path.join(WORK, "verify", mod, f"cmt_K10_s{seed}.csv.gz")
    v = pd.read_csv(vf)
    v = v[v.split == "test"]
    d = load(mod)
    if category:
        v = v[d.meta.category.to_numpy()[v.record.to_numpy()] == category]
    r = v.iloc[int(rng.integers(len(v)))]
    keep = ["record", "label", "p_a", "correct", "period", "abstain", "set", "s_a", "g_best", "cited", "PN", "PS",
            "Inv", "IE_best", "p_v_gate", "verified_gate", "p_v_off", "verified_off"]
    out = {k: (r[k].item() if hasattr(r[k], "item") else r[k]) for k in keep if k in r}
    out["record_id"] = str(d.meta.record_id.iloc[int(r.record)])
    out["true_label"] = str(d.classes[int(d.Y[int(r.record)])]) if not d.multilabel else ""
    if mod == "E2":
        out["true_category"] = str(d.meta.category.iloc[int(r.record)])
    out["feature_sha256"] = sha(np.asarray(d.X[int(r.record)], np.float32))
    return out


def job_case(log=say):
    t0 = time.time()
    C.K_CF = 10
    out_dir = os.path.join(RES, "case")
    os.makedirs(out_dir, exist_ok=True)
    m = load_model("E1", SEED0, "cmt")
    d = m.d
    cal = json.load(open(os.path.join(WORK, "verify", "E1", f"cmt_K10_s{SEED0}.json")))
    inv_cls = {c: i for i, c in enumerate(d.classes)}
    m.bounds = {(inv_cls[k.split("|")[0]], k.split("|")[1]): v for k, v in cal["bounds"].items()}
    Cg = np.array(cal["C_minus_gate"]).reshape(-1, 2)
    Ca = np.array(cal["C_minus_all"]).reshape(-1, 2)
    rr = pd.read_csv(os.path.join(S4RES, "e1", "d1_replay_records.csv"))
    k = int(np.flatnonzero(rr.incident_id == CASE)[0])
    X0 = np.load(os.path.join(DERIVED, "e1", "replay_X0_seq.npy"))[k]
    X1 = np.load(os.path.join(DERIVED, "e1", "replay_X1_seq.npy"))[k]
    L0, L1 = int(rr.windows_before[k]), int(rr.windows_after[k])
    i_ds = int(np.flatnonzero(d.meta.incident_id.to_numpy() == CASE)[0])
    same_as_dataset = bool(np.allclose(np.nan_to_num(X0[:L0]), np.nan_to_num(np.asarray(d.X[i_ds])[:L0]), atol=1e-5))
    X = np.stack([X0, X1]).astype(np.float32)
    L = np.array([L0, L1])
    E = np.full(2, int(d.env[i_ds]))
    idx = np.arange(2)
    P = m.predict_proba(idx, X, L)
    nll = m.record_nll(idx, X, L)
    att = V.attributions(m, P)
    # diagnostic: a record without an attribution gets its top-ranked technique run through the same gate and
    # verification, marked as below its threshold and never reported as an attribution
    diag = [(r, int(np.argmax(P[r]))) for r in range(2) if not any(r_ == r for r_, _ in att)]
    allp = att + diag
    gate = m.gate(P, nll, allp)
    pr = np.load(os.path.join(pdir("E1"), f"cmt_s{SEED0}.npz"))
    donors = V.Donors(m, pr["fit"])
    rng = np.random.default_rng(sid("case", CASE))
    ver, _ = V.verify_e1(m, X, L, E, P, allp, donors, rng, K=10, comparators=False)
    blocks0 = [(s, min(s + BLOCK, L0)) for s in range(0, L0, BLOCK)]
    rows = []
    for (r, a), v in zip(allp, ver):
        stt, po, cs = gate[(r, a)]
        row = {"record": ["X0 complete record", "X1 after replayed clearing"][r], "technique": d.classes[a],
               "kind": ("attribution" if (r, a) in att else
                        "diagnostic: top-ranked technique below its threshold (not reported)"),
               "record_nll": float(nll[r]),
               "p_a": float(P[r, a]), "threshold": float(m.tau[a]), "gate": stt, "p_ood": po,
               "conformal_set": ";".join(map(str, cs))}
        if v is not None:
            pv_g = V.pval(Cg, np.array([v["s_a"]]), np.array([v["IE_best"]]))[0] if len(Cg) else np.nan
            pv_a = V.pval(Ca, np.array([v["s_a"]]), np.array([v["IE_best"]]))[0] if len(Ca) else np.nan
            sc = v["scores"][v["g_best"]]
            row.update({"cited": ";".join(v["cited"]), "g_best": v["g_best"], "s_a": v["s_a"], "IE_best": v["IE_best"],
                        "PN": sc["PN"], "PS": sc["PS"], "Inv": sc["Inv"], "PN_raw": sc["PN_raw"], "PS_raw": sc["PS_raw"],
                        "bounds_used": sc["bounds_used"], "p_v_gate": pv_g, "p_v_off": pv_a,
                        "verified": bool(stt != "abstain" and pv_g == pv_g and pv_g <= C.ALPHA_V),
                        "outcome": ("abstain" if stt == "abstain" else "not verified (C- < 19)" if pv_g != pv_g
                                    else "verified" if pv_g <= C.ALPHA_V else "not verified")
                        + ("" if (r, a) in att else " (diagnostic)"),
                        "IE_all": json.dumps({g: round(x, 4) for g, x in v.get("IE", {}).items()})})
            st = m.record_state(r, X, L, env=int(E[r]))
            chan = (1 - np.nan_to_num(X[r, 0, -4:])) > 0.5
            dI, _ = donors.nearest(a, V.e1_volume(X[r], L[r]), chan, 10)
            blocks = [(s, min(s + BLOCK, int(L[r]))) for s in range(0, int(L[r]), BLOCK)]
            for g in v["cited"]:
                ieb, _ = block_necessity(m, st, a, g, donors.states(dI), blocks)
                row[f"block_IE:{g}"] = json.dumps([round(x, 4) for x in ieb])
        rows.append(row)
    top = []
    for r in range(2):
        o = np.argsort(-P[r])[:5]
        top.append({"record": ["X0", "X1"][r], "top5": [(d.classes[j], float(P[r, j]), float(m.tau[j])) for j in o]})
    tl = pd.concat([timeline(X0, L0).add_prefix("X0_"), timeline(X1, L1).add_prefix("X1_")], axis=1)
    tl.insert(0, "window", np.arange(len(tl)))
    tl.to_csv(os.path.join(out_dir, "case_E1-0747_timeline.csv"), index=False)
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "case_E1-0747_attributions.csv"), index=False)
    # report-level items of the other modalities (separate datasets; no link to the incident)
    items = {"E2": report_item("E2", SEED0, np.random.default_rng(sid("case", "E2")), category="ransomware"),
             "E3": report_item("E3", SEED0, np.random.default_rng(sid("case", "E3")))}
    # ---------------- case ledger
    lp = os.path.join(out_dir, "case_ledger.jsonl")
    cp = os.path.join(out_dir, "case_ledger_close.json")
    for p in (lp, cp):
        if os.path.exists(p):
            os.replace(p, p + ".previous")
    led = Ledger(lp, os.path.join(KEYS, "s5_case_ed25519.pem"), actor="CausalMal-TraceX S5 case study")
    mh = m.model_hash()
    spec = json.dumps({"incident": CASE, "replay": "log clearing (T1685.005)", "events_destroyed": int(rr.n_destroyed[k]),
                       "source": "S4 replay (d1_replay_records.csv)"}, sort_keys=True)
    led.append(f"{CASE}:X0", sha(X0), "acquire", seed=SEED0)
    led.append(f"{CASE}:X1", sha(X1), "intervene", model_hash="", seed=SEED0,
               intervention_hash=hashlib.sha256(spec.encode()).hexdigest())
    for row in rows:
        h = hashlib.sha256(json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
        tag = "" if row["kind"] == "attribution" else ":diagnostic"
        if not tag:
            led.append(f"{CASE}:{row['record'][:2]}:{row['technique']}", h, "attribute", model_hash=mh, seed=SEED0)
        led.append(f"{CASE}:{row['record'][:2]}:{row['technique']}{tag}", h, "verify", model_hash=mh, seed=SEED0)
    for mod, it in items.items():
        led.append(f"{mod}:{it['record_id']}", it["feature_sha256"], "acquire", seed=SEED0)
        h = hashlib.sha256(json.dumps(it, sort_keys=True, default=str).encode()).hexdigest()
        led.append(f"{mod}:{it['record_id']}", h, "attribute", model_hash=f"{mod} cmt s{SEED0}", seed=SEED0)
        led.append(f"{mod}:{it['record_id']}", h, "verify", model_hash=f"{mod} cmt s{SEED0}", seed=SEED0)
    report = {"incident": CASE, "replay": json.loads(spec), "dataset_record_equals_X0": same_as_dataset,
              "windows": [L0, L1], "n_attributions": len(att), "record_nll": [float(x) for x in nll],
              "attributions": rows, "top5": top, "report_level_items": items,
              "note": "E2 and E3 items come from separate datasets; shown at report level only, no link claimed."}
    rh = hashlib.sha256(json.dumps(report, sort_keys=True, default=str).encode()).hexdigest()
    led.append(f"{CASE}:report", rh, "report", model_hash=mh, seed=SEED0)
    close = led.close_run(cp)
    problems = verify_ledger(lp, cp)
    tl_p = lp + ".tamper_copy"                                                      # relabel counterfactual as observed
    ent = [json.loads(l) for l in open(lp)]
    for e in ent:
        if e["action"] == "intervene":
            e["action"], e["intervention_hash"] = "acquire", ""
    with open(tl_p, "w") as fh:
        for e in ent:
            fh.write(json.dumps(e, sort_keys=True) + "\n")
    tamper_problems = verify_ledger(tl_p, cp)
    os.remove(tl_p)
    report.update({"ledger": {"n_entries": close["n_entries"], "merkle_root": close["merkle_root"],
                              "verification_problems": problems, "relabel_tamper_detected": bool(tamper_problems),
                              "relabel_tamper_problems": tamper_problems[:3]},
                   "seconds": time.time() - t0})
    jdump(report, os.path.join(out_dir, "case_E1-0747_report.json"))
    log(f"case study: {len(att)} attributions; " + "; ".join(f"{r_['record'][:2]} {r_['technique']} {r_.get('outcome', '-')}"
                                                             for r_ in rows) + f"; ledger ok {not problems}; {time.time() - t0:.0f}s")
    return {"seconds": time.time() - t0, "n_att": len(att), "n_diag": len(diag)}


def jobs():
    return [{"id": "case_E1-0747", "module": "causalmal_tracex.s5.case", "fn": "job_case", "est": 300,
             "after": [f"ver_cmt_E1_K10_s{SEED0}", f"ver_cmt_E2_K10_s{SEED0}", f"ver_cmt_E3_K10_s{SEED0}"]}]
