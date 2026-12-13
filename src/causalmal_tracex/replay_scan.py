# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Replay set (prompt Section 2.5, 'Replay (real incidents)'): find, in the forwarded D1 logs, the time and target
of each anti-forensic action, so that a replay can remove exactly what the action would have destroyed on a host
without log forwarding (all events of a cleared channel before the clearing; a channel after logging was disabled).

Usage: python -I replay_scan.py <d1_incidents.csv> <trace_meta.csv> <raw_logs_dir> <events_dir> <out_dir>
Only the action category, its time and the affected channel are stored; command lines are matched in memory and
never written out (minimisation).
"""
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex.e1_parse import CH_CODE, NS, PARSER, iter_events, parse_time_ms  # noqa: E402
from lxml import etree  # noqa: E402

CH = {"security": 0, "system": 1, "sysmon": 2, "microsoft-windows-sysmon/operational": 2,
      "powershell": 3, "microsoft-windows-powershell/operational": 3, "windows powershell": 3}
RULES = [  # (action, regex on command line or script block, affected channel or None = from the command)
    ("clear", re.compile(r"wevtutil(?:\.exe)?\s+(?:cl|clear-log)\s+\"?([\w\-/ ]+?)\"?(?:\s|$)", re.I), None),
    ("clear", re.compile(r"clear-eventlog\b.*?(?:-logname\s+)?\"?(security|system|application|windows powershell)", re.I), None),
    ("clear", re.compile(r"\.clearlog\(\s*['\"]?([\w\-/ ]+)", re.I), None),
    ("clear", re.compile(r"nteventlog.*cleareventlog", re.I), "all"),
    ("disable_channel", re.compile(r"wevtutil(?:\.exe)?\s+sl\s+\"?([\w\-/ ]+?)\"?\s+/e:false", re.I), None),
    ("disable_channel", re.compile(r"auditpol(?:\.exe)?\s+/(?:clear|remove)|auditpol(?:\.exe)?\s+/set\b.*(?:/success|/failure):disable", re.I), "security"),
    ("disable_channel", re.compile(r"(?:sc(?:\.exe)?\s+(?:stop|config)|net(?:1)?(?:\.exe)?\s+stop|stop-service)\s+.*\beventlog\b", re.I), "all"),
    ("disable_channel", re.compile(r"(?:sc(?:\.exe)?\s+(?:stop|config)|net(?:1)?(?:\.exe)?\s+stop|stop-service)\s+.*\bsysmon(?:64)?\b|fltmc(?:\.exe)?\s+(?:unload|detach)\s+sysmondrv|sysmon(?:64)?(?:\.exe)?\s+-u\b", re.I), "sysmon"),
    ("disable_channel", re.compile(r"\\wmi\\autologger\\eventlog-(security|system|application)", re.I), None),
    ("disable_channel", re.compile(r"scriptblocklogging.*(?:enablescriptblocklogging).*\b0\b|enablescriptblocklogging\D+0", re.I), "powershell"),
    ("disable_channel", re.compile(r"\\services\\eventlog\\(security|system|application)\b.*(?:customsd|restrictguestaccess)", re.I), None),
    ("disable_tool", re.compile(r"set-mppreference\s+.*-disable|add-mppreference\s+.*-exclusion|disableantispyware|disablerealtimemonitoring|(?:sc(?:\.exe)?\s+(?:stop|config)|net\s+stop)\s+.*windefend|taskkill\b", re.I), "tool"),
    ("file_delete", re.compile(r"(?:^|[\s\"'&|;(])(?:del|erase|rd|rmdir|remove-item|ri)\s|sdelete|cipher(?:\.exe)?\s+/w|fsutil(?:\.exe)?\s+file\s+setzerodata|clear-history|consolehost_history", re.I), "file"),
]


def scan_file(path):
    """Yield (ts, channel, eid, action, target_channel) for action events of one raw log."""
    for raw in iter_events(path):
        try:
            root = etree.fromstring(raw, PARSER)
        except Exception:  # noqa: BLE001
            continue
        if root is None:
            continue
        sysn = root.find(NS + "System")
        if sysn is None:
            continue
        ch = CH_CODE.get((sysn.findtext(NS + "Channel") or "").strip().lower(), -1)
        try:
            eid = int((sysn.findtext(NS + "EventID") or "-1").strip())
        except ValueError:
            continue
        tc = sysn.find(NS + "TimeCreated")
        ts = parse_time_ms(tc.get("SystemTime") if tc is not None else "")
        f = {}
        for el in root.iter():
            tag = el.tag if isinstance(el.tag, str) else ""
            if tag.endswith("}Data") or tag == "Data":
                if el.get("Name") and el.text:
                    f[el.get("Name")] = el.text
            elif len(el) == 0 and el.text and tag and not tag.startswith(NS):
                f[tag.split("}")[-1]] = el.text
        if ch == 0 and eid == 1102:
            yield ts, ch, eid, "clear_event", "security"
            continue
        if ch == 1 and eid == 104:
            yield ts, ch, eid, "clear_event", (f.get("Channel") or "unknown").strip().lower()
            continue
        if ch == 2 and eid == 4 and "stop" in (f.get("State") or "").lower():
            yield ts, ch, eid, "disable_channel_event", "sysmon"
            continue
        if ch == 2 and eid == 16:
            yield ts, ch, eid, "config_change_event", "sysmon"
            continue
        if ch == 0 and eid in (4719, 1100):
            yield ts, ch, eid, "disable_channel_event" if eid == 1100 else "config_change_event", "security"
            continue
        if ch == 1 and eid in (7036, 7040):
            p = " ".join(str(v) for v in f.values()).lower()
            if ("event log" in p or "eventlog" in p or "sysmon" in p) and ("stopped" in p or "disabled" in p):
                yield ts, ch, eid, "disable_channel_event", "sysmon" if "sysmon" in p else "all"
            continue
        if ch == 2 and eid in (23, 26):
            yield ts, ch, eid, "file_delete_event", "file"
            continue
        if ch == 2 and eid == 2:
            yield ts, ch, eid, "timestamp_change_event", "file"
            continue
        cmd = f.get("CommandLine") or f.get("ScriptBlockText") or f.get("Payload") or ""
        if (ch == 2 and eid == 1) or (ch == 0 and eid == 4688) or (ch == 3 and eid in (4103, 4104)):
            for action, rx, target in RULES:
                mm = rx.search(cmd)
                if mm:
                    tgt = target or (mm.group(1).strip().lower() if mm.groups() and mm.group(1) else "unknown")
                    yield ts, ch, eid, action, tgt
                    break
        elif ch == 2 and eid in (12, 13, 14):
            key = (f.get("TargetObject") or "").lower()
            if "\\wmi\\autologger\\eventlog-" in key or "\\services\\eventlog\\" in key:
                m2 = re.search(r"eventlog[-\\](security|system|application|microsoft-windows-sysmon)", key)
                yield ts, ch, eid, "registry_logging_change", (m2.group(1) if m2 else "unknown")


def main():
    inc_csv, meta_csv, raw, events_dir, out = sys.argv[1:6]
    inc = pd.read_csv(inc_csv, dtype=str).fillna("")
    meta = pd.read_csv(meta_csv)
    m = inc.merge(meta[["incident_id", "n_clearing_1102", "n_clearing_104", "n_logging_cfg"]], on="incident_id")

    def is_af(r):
        leg = [t.split(".")[0] for t in r.techniques_legacy.split(";") if t]
        cur = [t.split(".")[0] for t in r.techniques_v20_1.split(";") if t]
        return any(t in ("T1070", "T1562") for t in leg) or any(t in ("T1685", "T1686", "T1690", "T1070") for t in cur)
    m["af_label"] = m.apply(is_af, axis=1)
    cand = m[m.af_label | (m.n_clearing_1102 > 0) | (m.n_clearing_104 > 0) | (m.n_logging_cfg > 0)]
    rows = []
    for r in cand.itertuples():
        for o in r.oids.split(";"):
            for ts, ch, eid, action, tgt in scan_file(os.path.join(raw, o[:2], o + ".log")):
                rows.append({"incident_id": r.incident_id, "oid": o, "ts": ts, "ch": ch, "eid": eid, "action": action,
                             "target": tgt, "af_label": bool(r.af_label), "split": r.split})
    acts = pd.DataFrame(rows)
    acts.to_csv(os.path.join(out, "d1_antiforensic_action_events.csv"), index=False)
    json.dump({"candidates_scanned": int(len(cand)), "af_labelled": int(cand.af_label.sum()),
               "action_rows": int(len(acts))}, open(os.path.join(out, "d1_replay_scan_summary.json"), "w"), indent=1)
    print(len(cand), "candidates;", len(acts), "action events")
    if len(acts):
        print(acts.groupby(["action", "target"]).incident_id.nunique().to_string())


if __name__ == "__main__":
    main()
