# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT - Copyright (c) 2026 Rijvan Beg
"""S0: D1 (Splunk attack_data) coverage count from YAML descriptors and LFS pointer stubs.

Usage: python -I d1_coverage.py <attack_data_clone> <enterprise-attack-20.1.json> <out_dir> <commit>

Only descriptors and pointer stubs are read (no log content, nothing executed).
Writes d1_descriptors.csv, d1_lfs_pointers.csv and d1_antiforensic_coverage.json.
"""
import collections
import csv
import glob
import json
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attack_crosswalk as ax  # noqa: E402

MEDIA_PREFIX = "https://media.githubusercontent.com/media/splunk/attack_data/master/"
# Evidence-destroying or evidence-suppressing techniques (legacy IDs as used in D1 labels).
ANTIFORENSIC = {
    "T1070": "Indicator Removal", "T1070.001": "Clear Windows Event Logs", "T1070.004": "File Deletion",
    "T1070.005": "Network Share Connection Removal", "T1070.006": "Timestomp",
    "T1562": "Impair Defenses", "T1562.001": "Disable or Modify Tools",
    "T1562.002": "Disable Windows Event Logging", "T1562.003": "Impair Command History Logging",
    "T1562.006": "Indicator Blocking",
    # current v20.1 IDs, in case D1 already uses them
    "T1685": "Disable or Modify Tools", "T1685.001": "Disable or Modify Windows Event Log",
    "T1685.005": "Clear Windows Event Logs", "T1690": "Prevent Command History Logging",
}
HIDING_PREFIXES = ("T1014", "T1027", "T1036", "T1055", "T1564", "T1620")
WIN4 = {"sysmon": "Sysmon", "security": "Security", "powershell": "PowerShell", "system": "System"}
TID_RE = re.compile(r"^T\d{4}(\.\d{3})?$")


def channel_family(source, fname):
    """Map a Splunk source string to (channel family, is_xml); (None, False) if not a Windows event log."""
    s = (source or "").lower()
    if "wineventlog" in s:
        is_xml = s.startswith("xmlwineventlog")
        ch = s.split(":", 1)[1] if ":" in s else ""
        if "sysmon" in ch and "linux" not in ch:
            return "Sysmon", is_xml
        if ch == "security":
            return "Security", is_xml
        if "powershell" in ch:
            return "PowerShell", is_xml
        if ch == "system":
            return "System", is_xml
        return "OtherWindows:" + (ch or "unspecified"), is_xml
    return None, False


def legacy_family(fname, sourcetypes):
    """Legacy descriptors list sources only per descriptor: infer each file's channel from its name."""
    f = fname.lower()
    wins = [str(st) for st in sourcetypes if "wineventlog" in str(st).lower()]
    if not wins:
        return None, False
    fam = None
    for key, val in (("sysmon", "Sysmon"), ("security", "Security"), ("powershell", "PowerShell"),
                     ("pwsh", "PowerShell"), ("system", "System")):
        if key in f and not ("linux" in f and key == "sysmon"):
            fam = val
            break
    cands = [channel_family(st, f) for st in wins]
    if fam is None:
        fams = {c[0] for c in cands} - {None}
        fam = fams.pop() if len(fams) == 1 else "OtherWindows:ambiguous"
    same = [c for c in cands if c[0] == fam] or cands
    return fam, any(c[1] for c in same)


def read_pointer(path):
    try:
        with open(path, "rb") as fh:
            head = fh.read(400).decode("utf-8", "replace")
    except FileNotFoundError:
        return None, None, "missing"
    if head.startswith("version https://git-lfs.github.com/spec/v1"):
        oid = re.search(r"oid sha256:([0-9a-f]{64})", head)
        size = re.search(r"\nsize (\d+)", head)
        return (oid.group(1) if oid else None), (int(size.group(1)) if size else None), "lfs_pointer"
    return None, os.path.getsize(path), "plain_file"


def main():
    repo, stix, out_dir, commit = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    bundle, _ = ax.load(stix)
    _, _, techniques, revoked_by = ax.build(bundle)

    rows, pointers = [], {}
    for yml in sorted(glob.glob(os.path.join(repo, "datasets", "**", "*.yml"), recursive=True)):
        rel = os.path.relpath(yml, repo)
        parts = rel.split(os.sep)
        if parts[-1] == "TEMPLATE.yml":
            continue
        try:
            d = yaml.safe_load(open(yml, encoding="utf-8", errors="replace"))
        except yaml.YAMLError:
            d = None
        if not isinstance(d, dict):
            rows.append({"yml_path": rel, "parse_error": 1})
            continue
        top = parts[1]
        folder_tid = parts[2] if top == "attack_techniques" and len(parts) > 2 and TID_RE.match(parts[2]) else ""
        explicit = [str(t).strip().upper() for t in (d.get("mitre_technique") or []) if TID_RE.match(str(t).strip().upper())]
        techs = list(dict.fromkeys(explicit + ([folder_tid] if folder_tid else [])))
        label_source = "explicit" if explicit else ("folder" if folder_tid else "none")
        date = str(d.get("date") or "")
        year = date[:4] if re.match(r"^\d{4}", date) else ""

        files = []  # (repo-relative path, channel family)
        if isinstance(d.get("datasets"), list):
            for ds in d["datasets"]:
                if not isinstance(ds, dict):
                    continue
                p = str(ds.get("path") or "").lstrip("/")
                if p:
                    files.append((p, *channel_family(ds.get("source"), p)))
            legacy = 0
        else:
            legacy = 1
            sts = d.get("sourcetypes") or []
            for url in d.get("dataset") or []:
                u = str(url)
                p = u[len(MEDIA_PREFIX):] if u.startswith(MEDIA_PREFIX) else ""
                if p:
                    files.append((p, *legacy_family(os.path.basename(p), sts)))
        win_fams, win4, win4_bytes, all_bytes, missing = set(), set(), 0, 0, 0
        win4x, win4x_bytes = set(), 0
        for p, fam, is_xml in files:
            oid, size, kind = read_pointer(os.path.join(repo, p))
            if kind == "missing":
                missing += 1
            all_bytes += size or 0
            if fam:
                win_fams.add(fam)
                if fam in WIN4.values():
                    win4.add(fam)
                    win4_bytes += size or 0
                    if is_xml:
                        win4x.add(fam)
                        win4x_bytes += size or 0
            key = oid or p
            rec = pointers.setdefault(key, {"path": p, "oid": oid or "", "size": size or 0, "kind": kind,
                                           "channel_family": fam or "", "xml": int(bool(is_xml)), "n_descriptors": 0})
            rec["n_descriptors"] += 1

        mapped = []
        for t in techs:
            cur, st, _ = ax.map_id(t, techniques, revoked_by)
            mapped.append(cur if cur else f"{t}({st})")
        af = [t for t in techs if t in ANTIFORENSIC]
        primary_af = folder_tid if folder_tid in ANTIFORENSIC else (af[0] if af else "")
        hiding = [t for t in techs if t.startswith(HIDING_PREFIXES)]
        rows.append({
            "yml_path": rel, "top_folder": top, "id": d.get("id", ""), "date": date, "year": year,
            "author": str(d.get("author", "")).replace("\n", " "), "environment": d.get("environment", ""),
            "legacy_format": legacy, "label_source": label_source,
            "techniques_legacy": ";".join(techs), "techniques_v20_1": ";".join(dict.fromkeys(mapped)),
            "n_files": len(files), "n_missing_files": missing,
            "windows_channel_families": ";".join(sorted(win_fams)),
            "win4_channels": ";".join(sorted(win4)), "n_win4_channels": len(win4),
            "win4_lfs_bytes": win4_bytes, "all_lfs_bytes": all_bytes,
            "win4_xml_channels": ";".join(sorted(win4x)), "n_win4_xml_channels": len(win4x),
            "win4_xml_lfs_bytes": win4x_bytes, "explicit_labels": ";".join(explicit),
            "antiforensic": int(bool(af)), "antiforensic_primary": primary_af,
            "antiforensic_primary_name": ANTIFORENSIC.get(primary_af, ""),
            "hiding_obfuscation": int(bool(hiding)),
            "malware_family": parts[2] if top == "malware" and len(parts) > 2 else "",
            "parse_error": 0,
        })

    cols = list(rows[0].keys()) if rows else []
    cols = [c for c in cols] + [c for c in ["parse_error"] if c not in cols]
    with open(os.path.join(out_dir, "d1_descriptors.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    with open(os.path.join(out_dir, "d1_lfs_pointers.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["path", "oid", "size", "kind", "channel_family", "xml", "n_descriptors"])
        w.writeheader()
        for rec in sorted(pointers.values(), key=lambda r: r["path"]):
            w.writerow(rec)

    ok = [r for r in rows if not r.get("parse_error")]
    win = [r for r in ok if r["n_win4_channels"] >= 1]
    multi = [r for r in win if r["n_win4_channels"] >= 2]
    af_win = [r for r in win if r["antiforensic"]]
    hid = [r for r in ok if r["hiding_obfuscation"]]
    hid_win = [r for r in hid if r["n_win4_channels"] >= 1]
    win_bytes_unique = sum(p["size"] for p in pointers.values() if p["channel_family"] in WIN4.values())
    single = collections.Counter(r["win4_channels"] for r in win if r["n_win4_channels"] == 1)
    legacy_ids = sorted({t for r in ok for t in r["techniques_legacy"].split(";") if t})
    status = collections.Counter(ax.map_id(t, techniques, revoked_by)[1] for t in legacy_ids)
    current_ids = sorted({ax.map_id(t, techniques, revoked_by)[0] for t in legacy_ids} - {""})
    fams = sorted({r["malware_family"] for r in ok if r["malware_family"]})
    winx = [r for r in ok if r["n_win4_xml_channels"] >= 1]
    multix = [r for r in winx if r["n_win4_xml_channels"] >= 2]
    af_winx = [r for r in winx if r["antiforensic"]]
    explicit_ids = sorted({t for r in ok for t in r["explicit_labels"].split(";") if t})
    id_status_lists = collections.defaultdict(list)
    for t in legacy_ids:
        cur, st, note = ax.map_id(t, techniques, revoked_by)
        if st != "active":
            id_status_lists[st].append(f"{t}->{cur or '-'}")
    summary = {
        "commit": commit,
        "descriptors": len(ok), "parse_errors": len(rows) - len(ok),
        "descriptors_by_year": dict(sorted(collections.Counter(r["year"] or "undated" for r in ok).items())),
        "descriptors_by_top_folder": dict(collections.Counter(r["top_folder"] for r in ok).most_common()),
        "label_source": dict(collections.Counter(r["label_source"] for r in ok)),
        "legacy_format_descriptors": sum(r["legacy_format"] for r in ok),
        "distinct_technique_ids_as_labelled": len(legacy_ids),
        "label_id_status_in_v20_1": dict(status),
        "distinct_v20_1_ids_after_mapping": len(current_ids),
        "windows_win4_descriptors": len(win),
        "windows_win4_lfs_gb_unique_files": round(win_bytes_unique / 1e9, 3),
        "windows_win4_lfs_gb_summed_over_descriptors": round(sum(r["win4_lfs_bytes"] for r in win) / 1e9, 3),
        "windows_multichannel_descriptors": len(multi),
        "windows_single_channel_breakdown": dict(single),
        "windows_descriptors_by_year": dict(sorted(collections.Counter(r["year"] or "undated" for r in win).items())),
        "antiforensic_with_windows_logs": len(af_win),
        "antiforensic_with_windows_logs_by_period": {
            "2020-2024": sum(1 for r in af_win if r["year"] and r["year"] <= "2024"),
            "2025-2026": sum(1 for r in af_win if r["year"] >= "2025"),
            "undated": sum(1 for r in af_win if not r["year"]),
        },
        "antiforensic_primary_label_counts": dict(collections.Counter(
            f"{r['antiforensic_primary']} {r['antiforensic_primary_name']}" for r in af_win).most_common()),
        "antiforensic_any_modality_or_source": sum(1 for r in ok if r["antiforensic"]),
        "timestomp_T1070_006_descriptors": sum(1 for r in ok if "T1070.006" in r["techniques_legacy"].split(";")),
        "indicator_blocking_T1562_006_descriptors": sum(1 for r in ok if "T1562.006" in r["techniques_legacy"].split(";")),
        "hiding_obfuscation_definition": "any label starting with " + ", ".join(HIDING_PREFIXES),
        "hiding_obfuscation_descriptors": len(hid),
        "hiding_obfuscation_with_windows_logs": len(hid_win),
        "malware_family_folders": len(fams), "malware_families": fams,
        "distinct_explicit_label_ids": len(explicit_ids),
        "non_active_label_ids": dict(id_status_lists),
        "xml_only": {
            "windows_xml_descriptors": len(winx),
            "windows_xml_lfs_gb_unique_files": round(sum(p["size"] for p in pointers.values() if p["channel_family"] in WIN4.values() and p.get("xml")) / 1e9, 3),
            "multichannel_xml_descriptors": len(multix),
            "single_channel_xml_breakdown": dict(collections.Counter(r["win4_xml_channels"] for r in winx if r["n_win4_xml_channels"] == 1)),
            "windows_xml_descriptors_by_year": dict(sorted(collections.Counter(r["year"] or "undated" for r in winx).items())),
            "antiforensic_with_windows_xml_logs": len(af_winx),
            "antiforensic_xml_by_period": {"2020-2024": sum(1 for r in af_winx if r["year"] and r["year"] <= "2024"),
                                           "2025-2026": sum(1 for r in af_winx if r["year"] >= "2025")},
            "antiforensic_xml_primary_label_counts": dict(collections.Counter(
                f"{r['antiforensic_primary']} {r['antiforensic_primary_name']}" for r in af_winx).most_common()),
            "hiding_obfuscation_with_windows_xml_logs": sum(1 for r in winx if r["hiding_obfuscation"]),
        },
        "antiforensic_incidents_with_windows_logs": [
            {k: r[k] for k in ("yml_path", "date", "techniques_legacy", "techniques_v20_1", "win4_channels",
                               "win4_xml_channels", "win4_lfs_bytes", "antiforensic_primary")} for r in sorted(af_win, key=lambda r: r["date"])],
    }
    with open(os.path.join(out_dir, "d1_antiforensic_coverage.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("antiforensic_incidents_with_windows_logs", "malware_families")}, indent=1))


if __name__ == "__main__":
    main()
