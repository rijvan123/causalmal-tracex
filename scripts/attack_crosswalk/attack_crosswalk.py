# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""S0: ATT&CK Enterprise crosswalk (legacy technique IDs -> current release).

Usage: python -I attack_crosswalk.py <enterprise-attack-X.json> <out_dir>

Reads the STIX 2.1 bundle published by MITRE (mitre-attack/attack-stix-data),
counts active techniques and sub-techniques, lists tactics, follows every
'revoked-by' relationship to the active replacement and writes:
  attack_v20_1_summary.json      counts, version, tactic table, spot checks
  attack_v20_1_revocations.txt   every revoked ID -> active replacement
  attack_v20_1_techniques.csv    every technique: ID, name, status, tactics
The module also exposes map_id() for the D1 coverage script.
"""
import csv
import hashlib
import json
import os
import sys


def ext_id(obj):
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"]
    return None


def load(path):
    with open(path, "rb") as fh:
        raw = fh.read()
    bundle = json.loads(raw)
    return bundle, hashlib.sha256(raw).hexdigest()


def build(bundle):
    objs = bundle["objects"]
    by_stix = {o["id"]: o for o in objs}
    collection = next((o for o in objs if o.get("type") == "x-mitre-collection"), {})
    tactics = {}
    for o in objs:
        if o.get("type") == "x-mitre-tactic" and not o.get("revoked") and not o.get("x_mitre_deprecated"):
            tactics[o["x_mitre_shortname"]] = (ext_id(o), o["name"])
    techniques = {}
    for o in objs:
        if o.get("type") != "attack-pattern":
            continue
        tid = ext_id(o)
        if not tid:
            continue
        status = "revoked" if o.get("revoked") else ("deprecated" if o.get("x_mitre_deprecated") else "active")
        phases = [p["phase_name"] for p in o.get("kill_chain_phases", []) if p.get("kill_chain_name") == "mitre-attack"]
        rec = techniques.get(tid)
        # keep the active object when an ID occurs twice
        if rec is None or (rec["status"] != "active" and status == "active"):
            techniques[tid] = {"id": tid, "stix": o["id"], "name": o.get("name", ""), "status": status,
                               "tactics": phases, "platforms": o.get("x_mitre_platforms", []),
                               "is_sub": bool(o.get("x_mitre_is_subtechnique"))}
    revoked_by = {}
    for o in objs:
        if o.get("type") == "relationship" and o.get("relationship_type") == "revoked-by":
            src, dst = by_stix.get(o["source_ref"]), by_stix.get(o["target_ref"])
            if src and dst and src.get("type") == "attack-pattern":
                revoked_by[ext_id(src)] = ext_id(dst)
    return collection, tactics, techniques, revoked_by


def map_id(tid, techniques, revoked_by, _depth=0):
    """Return (current_id, status_of_input, note)."""
    tid = tid.strip().upper()
    rec = techniques.get(tid)
    if rec is None:
        return "", "not_found", "ID not in this ATT&CK release"
    if rec["status"] == "active":
        return tid, "active", ""
    if rec["status"] == "deprecated":
        return "", "deprecated", "deprecated without replacement"
    nxt = revoked_by.get(tid)
    if not nxt or _depth > 5:
        return "", "revoked", "revoked; no revoked-by target found"
    cur, st, note = map_id(nxt, techniques, revoked_by, _depth + 1)
    return cur, "revoked", f"revoked-by {nxt}" + (f" ({note})" if note else "")


def main():
    src, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    bundle, digest = load(src)
    collection, tactics, techniques, revoked_by = build(bundle)
    active = [t for t in techniques.values() if t["status"] == "active"]
    tactic_name = {k: v[1] for k, v in tactics.items()}
    tactic_id = {k: v[0] for k, v in tactics.items()}

    with open(os.path.join(out_dir, "attack_v20_1_techniques.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["technique_id", "name", "status", "is_subtechnique", "tactics", "tactic_ids", "current_id", "mapping_note"])
        for tid in sorted(techniques):
            t = techniques[tid]
            cur, st, note = map_id(tid, techniques, revoked_by)
            w.writerow([tid, t["name"], t["status"], int(t["is_sub"]),
                        ";".join(tactic_name.get(p, p) for p in t["tactics"]),
                        ";".join(tactic_id.get(p, "") for p in t["tactics"]), cur, note])

    lines = []
    for old in sorted(revoked_by):
        cur, _, note = map_id(old, techniques, revoked_by)
        old_name = techniques.get(old, {}).get("name", "")
        new_name = techniques.get(cur, {}).get("name", "") if cur else ""
        lines.append(f"{old}\t{old_name}\t->\t{cur or '(none)'}\t{new_name}\t{note}")
    with open(os.path.join(out_dir, "attack_v20_1_revocations.txt"), "w") as fh:
        fh.write(f"# ATT&CK {collection.get('name','')} version {collection.get('x_mitre_version','')}, "
                 f"modified {collection.get('modified','')}; source SHA-256 {digest}\n")
        fh.write("# revoked_id\trevoked_name\t->\tcurrent_id\tcurrent_name\tnote\n")
        fh.write("\n".join(lines) + "\n")

    spot = ["T1070.001", "T1562", "T1562.001", "T1562.002", "T1562.003", "T1562.006", "T1562.004", "T1562.008",
            "T1562.009", "T1562.010", "T1562.011", "T1562.012", "T1070", "T1070.004", "T1070.006", "T1014",
            "T1027", "T1027.002", "T1036", "T1055", "T1055.012", "T1218", "T1564", "T1564.004", "T1685",
            "T1685.001", "T1685.005", "T1690", "T1112", "T1497", "T1620", "T1003.001", "T1059.001"]
    spot_rows = {}
    for s in spot:
        cur, st, note = map_id(s, techniques, revoked_by)
        t = techniques.get(cur) if cur else None
        spot_rows[s] = {"input_status": st, "current_id": cur, "current_name": t["name"] if t else "",
                        "current_tactics": [f"{tactic_id.get(p,'')} {tactic_name.get(p,p)}" for p in (t["tactics"] if t else [])],
                        "note": note}
    summary = {
        "collection": collection.get("name"), "version": collection.get("x_mitre_version"),
        "modified": collection.get("modified"), "source_sha256": digest,
        "active_total": len(active),
        "active_techniques": sum(1 for t in active if not t["is_sub"]),
        "active_subtechniques": sum(1 for t in active if t["is_sub"]),
        "revoked_total": sum(1 for t in techniques.values() if t["status"] == "revoked"),
        "deprecated_total": sum(1 for t in techniques.values() if t["status"] == "deprecated"),
        "tactics": {v[0]: v[1] for v in sorted(tactics.values())},
        "active_per_tactic": {f"{tactic_id[p]} {tactic_name[p]}": sum(1 for t in active if p in t["tactics"]) for p in sorted(tactics, key=lambda k: tactic_id[k])},
        "spot_checks": spot_rows,
    }
    with open(os.path.join(out_dir, "attack_v20_1_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "spot_checks"}, indent=1))
    for k, v in spot_rows.items():
        print(f"{k:10s} {v['input_status']:10s} -> {v['current_id']:10s} {v['current_name'][:45]:45s} {', '.join(v['current_tactics'])}")


if __name__ == "__main__":
    main()
