# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""E1 streaming XML parser (Algorithm 1, lines 5-6 and 10): Windows event logs -> compact, pseudonymised event tables.

Each D1 log is a stream of <Event> documents (an event may span several lines). The file is read in 8 MB blocks,
cut at '</Event>', and every event is parsed on its own by lxml with entity resolution and network access off,
so memory stays constant and one malformed event cannot stop the file. User, host and IP identifiers are replaced
by HMAC-SHA-256 pseudonyms (equation (4)) inside the parser, before any feature is computed; command lines and
script blocks are kept only as a keyed hash, a length and a character entropy (minimisation).
"""
import collections
import hashlib
import hmac
import math
import re

import numpy as np
import pandas as pd
from lxml import etree

NS = "{http://schemas.microsoft.com/win/2004/08/events/event}"
PARSER = etree.XMLParser(recover=True, resolve_entities=False, no_network=True, huge_tree=True)

# channel codes (S2: Security, System, Sysmon, PowerShell)
CH_NAMES = ("Security", "System", "Sysmon", "PowerShell")
CH_CODE = {"security": 0, "system": 1, "microsoft-windows-sysmon/operational": 2,
           "microsoft-windows-powershell/operational": 3, "windows powershell": 3, "powershellcore/operational": 3}

# 12 activity groups (S2 design parameters)
GROUPS = ("process_execution", "script_command", "network", "file", "registry", "process_access_injection",
          "module_driver_load", "service_task", "logon_privilege", "wmi_pipes", "logging_sensor_control", "other")
G = {name: i for i, name in enumerate(GROUPS)}
_SYSMON = {1: "process_execution", 5: "process_execution", 2: "file", 9: "file", 11: "file", 15: "file", 23: "file",
           26: "file", 27: "file", 28: "file", 29: "file", 3: "network", 22: "network", 6: "module_driver_load",
           7: "module_driver_load", 8: "process_access_injection", 10: "process_access_injection",
           25: "process_access_injection", 12: "registry", 13: "registry", 14: "registry", 17: "wmi_pipes",
           18: "wmi_pipes", 19: "wmi_pipes", 20: "wmi_pipes", 21: "wmi_pipes", 4: "logging_sensor_control",
           16: "logging_sensor_control", 255: "logging_sensor_control", 24: "other"}
_SECURITY = {4688: "process_execution", 4689: "process_execution", 4696: "process_execution",
             4657: "registry", 4697: "service_task", 4698: "service_task", 4699: "service_task", 4700: "service_task",
             4701: "service_task", 4702: "service_task", 5140: "network", 5145: "network", 5156: "network",
             5157: "network", 5158: "network", 5152: "network", 5154: "network", 5155: "network",
             1102: "logging_sensor_control", 1100: "logging_sensor_control", 4719: "logging_sensor_control",
             4906: "logging_sensor_control", 4907: "logging_sensor_control", 4715: "logging_sensor_control",
             4616: "logging_sensor_control", 5861: "wmi_pipes", 4663: "file", 4656: "file", 4658: "file",
             4660: "file", 4670: "file", 4661: "file", 5136: "other", 5137: "other", 5141: "other", 4662: "other"}
for _e in (4624, 4625, 4634, 4647, 4648, 4672, 4776, 4768, 4769, 4770, 4771, 4778, 4779, 4720, 4722, 4723, 4724,
           4725, 4726, 4728, 4732, 4738, 4740, 4756, 4767, 4781, 4798, 4799, 4673, 4674, 4703, 4704, 4705, 4964):
    _SECURITY[_e] = "logon_privilege"
_SYSTEM = {7045: "service_task", 7036: "service_task", 7040: "service_task", 7034: "service_task",
           7035: "service_task", 7031: "service_task", 7009: "service_task", 7000: "service_task",
           104: "logging_sensor_control", 1: "logging_sensor_control"}
_PWSH = {4103: "script_command", 4104: "script_command", 4105: "script_command", 4106: "script_command",
         40961: "script_command", 40962: "script_command", 53504: "script_command", 400: "script_command",
         403: "script_command", 600: "script_command", 800: "script_command"}


def activity_group(ch, eid):
    """Activity group code of one event (channel code, event ID); 'other' when unknown."""
    table = (_SECURITY, _SYSTEM, _SYSMON, _PWSH)[ch]
    return G[table.get(eid, "other")]


LOGGING_SERVICES = ("eventlog", "windows event log", "sysmon", "sysmon64", "sysmondrv", "windefend",
                    "microsoft defender antivirus service", "windows defender", "wecsvc", "sense")
LOGGING_KEYS = ("\\services\\eventlog", "\\control\\wmi\\autologger", "\\windows defender", "\\services\\sysmon",
                "\\scriptblocklogging", "\\modulelogging", "\\winevt\\channels", "\\services\\windefend",
                "\\services\\sysmondrv", "\\microsoft-windows-sysmon")
_USER_SEG = re.compile(r"\\users\\([^\\]+)", re.I)
_DEVICE = re.compile(r"^\\device\\harddiskvolume\d+\\", re.I)


def norm_path(p, psd):
    """Lower-case Windows path; volume device prefix -> drive c; the user-profile segment pseudonymised."""
    if not p or p.strip() in ("-", "null"):
        return ""
    p = _DEVICE.sub("c:\\\\", p.strip().strip('"').lower())
    return _USER_SEG.sub(lambda m: "\\users\\" + (psd(m.group(1)) if m.group(1) not in ("public", "default") else m.group(1)), p)


def dir_class(path):
    """Coarse location class of a file path: 1 system, 2 program files, 3 programdata, 4 user/temp/other, 0 none."""
    if not path:
        return 0
    if path.startswith("c:\\windows\\"):
        return 1
    if path.startswith("c:\\program files"):
        return 2
    if path.startswith("c:\\programdata\\"):
        return 3
    return 4


def entropy(s):
    """Shannon entropy (bits per character) of a string."""
    if not s:
        return 0.0
    c = collections.Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def parse_time_ms(t):
    """'2023-11-01T17:06:38.021934900Z' -> epoch milliseconds (UTC)."""
    if not t:
        return -1
    t = t.strip().rstrip("Z")
    if "." in t:
        base, frac = t.split(".", 1)
        frac = (frac + "000")[:3]
    else:
        base, frac = t, "000"
    try:
        return int(np.datetime64(base, "s").astype(np.int64)) * 1000 + int(frac)
    except ValueError:
        return -1


class EventParser:
    """Turn raw event XML into one compact record; holds the HMAC key of its split (equation (4))."""

    def __init__(self, key):
        self.key = key

    def psd(self, v):
        v = (v or "").strip().lower()
        if not v or v in ("-", "null", "n/a", "null sid"):
            return ""
        return hmac.new(self.key, v.encode("utf-8", "replace"), hashlib.sha256).hexdigest()[:16]

    def record(self, raw):
        root = etree.fromstring(raw, PARSER)
        if root is None:
            return None
        sysn = root.find(NS + "System")
        if sysn is None:
            return None
        chan = (sysn.findtext(NS + "Channel") or "").strip().lower()
        ch = CH_CODE.get(chan, -1)
        if ch < 0:
            return ("other_channel", chan)
        try:
            eid = int((sysn.findtext(NS + "EventID") or "-1").strip())
        except ValueError:
            eid = -1
        tc = sysn.find(NS + "TimeCreated")
        ts = parse_time_ms(tc.get("SystemTime") if tc is not None else "")
        try:
            rec = int((sysn.findtext(NS + "EventRecordID") or "-1").strip())
        except ValueError:
            rec = -1
        prov = sysn.find(NS + "Provider")
        provider = prov.get("Name", "") if prov is not None else ""
        computer = sysn.findtext(NS + "Computer") or ""
        f = {}
        for el in root.iter():                                                   # EventData and UserData leaves
            if el is sysn:
                continue
            tag = el.tag if isinstance(el.tag, str) else ""
            if tag.endswith("}Data") or tag == "Data":
                nm = el.get("Name")
                if nm and el.text:
                    f[nm] = el.text
            elif len(el) == 0 and el.text and tag and not tag.startswith(NS):
                f[tag.split("}")[-1]] = el.text
        return self.from_fields(ch, eid, ts, rec, provider, computer, f)

    def from_fields(self, ch, eid, ts, rec, provider, computer, f):
        """Shared by the XML (D1) and JSON (D3) readers: field dictionary -> compact pseudonymised record."""
        host = self.psd(computer)
        g = f.get
        image = norm_path(g("Image") or g("NewProcessName") or g("SourceImage") or g("Application") or
                          g("ProcessName") or "", self.psd)
        parent = norm_path(g("ParentImage") or g("ParentProcessName") or "", self.psd)
        user_raw = g("User") or (g("TargetUserName") if eid in (4624, 4625, 4648, 4634, 4672) else "") or \
            g("SubjectUserName") or ""
        user = self.psd(user_raw if user_raw not in ("-",) else "")
        try:
            lt = int(g("LogonType") or -1)
        except ValueError:
            lt = -1
        dip = self.psd(g("DestinationIp") or g("DestAddress") or (g("IpAddress") if eid in (4624, 4625, 4648) else "") or "")
        try:
            dpt = int(g("DestinationPort") or g("DestPort") or -1)
        except ValueError:
            dpt = -1
        obj_type = (g("ObjectType") or "").lower()
        fpath = norm_path(g("TargetFilename") or (g("ObjectName") if obj_type == "file" else "") or "", self.psd)
        regk = norm_path(g("TargetObject") or (g("ObjectName") if obj_type == "key" or eid == 4657 else "") or "",
                         self.psd)
        module = norm_path(g("ImageLoaded") or "", self.psd)
        signed = {"true": 1, "false": 0}.get((g("Signed") or "").lower(), -1)
        svc = (g("ServiceName") or g("TaskName") or (g("param1") if ch == 1 and eid in (7036, 7040, 7034, 7031, 7035) else "")
               or "").strip().lower()
        cmd = g("CommandLine") or g("ScriptBlockText") or ""
        cmd_h = hmac.new(self.key, cmd.encode("utf-8", "replace"), hashlib.sha256).hexdigest()[:16] if cmd else ""
        clear = int((ch == 0 and eid == 1102) or (ch == 1 and eid == 104 and "eventlog" in provider.lower()))
        cleared = (g("Channel") or "").strip().lower() if clear and ch == 1 else ("security" if clear else "")
        cfg = 0
        if (ch == 2 and eid in (4, 16, 255)) or (ch == 0 and eid in (1100, 4719, 4906, 4907, 4715)):
            cfg = 1
        elif ch == 1 and eid in (7036, 7040, 7034, 7031, 7035) and any(s in svc for s in LOGGING_SERVICES):
            cfg = 1
        elif (ch == 2 and eid in (12, 13, 14)) or (ch == 0 and eid == 4657):
            cfg = int(any(k in regk for k in LOGGING_KEYS))
        tsx = int((ch == 2 and eid == 2) or (ch == 0 and eid == 4616))           # recorded time-change events
        return (ts, ch, eid, activity_group(ch, eid), rec, host, image, parent, user, lt, dip, dpt, fpath,
                dir_class(fpath), regk, module, signed, svc, cmd_h, len(cmd), entropy(cmd), clear,
                CH_CODE.get(cleared, -1) if cleared else -1, cfg, tsx, provider)


COLUMNS = ("ts", "ch", "eid", "grp", "rec", "host", "img", "par", "usr", "lt", "dip", "dpt", "fil", "fdir", "reg",
           "mod", "sgn", "svc", "cmd", "clen", "cent", "clr", "clr_ch", "cfg", "tsx", "prov")


def iter_events(path, block=8 << 20):
    """Yield raw <Event>...</Event> byte strings from a concatenated event log, in constant memory."""
    buf = b""
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(block)
            if not chunk:
                break
            buf += chunk
            end = buf.rfind(b"</Event>")
            if end < 0:
                continue
            cut = end + len(b"</Event>")
            head, buf = buf[:cut], buf[cut:]
            for part in head.split(b"</Event>"):
                start = part.find(b"<Event")
                if start >= 0:
                    yield part[start:] + b"</Event>"
    if buf.strip():
        start = buf.find(b"<Event")
        if start >= 0:
            yield buf[start:]                                                     # truncated tail (recover mode)


def parse_file(path, key):
    """Parse one log file -> (DataFrame of events, statistics dict)."""
    ep = EventParser(key)
    recs, stats = [], collections.Counter()
    for raw in iter_events(path):
        stats["raw_events"] += 1
        try:
            r = ep.record(raw)
        except Exception:                                                         # noqa: BLE001 - logged, not fatal
            stats["parse_errors"] += 1
            continue
        if r is None:
            stats["parse_errors"] += 1
        elif r[0] == "other_channel":
            stats["other_channel:" + r[1]] += 1
        elif r[0] < 0:
            stats["no_timestamp"] += 1
        else:
            recs.append(r)
    df = pd.DataFrame.from_records(recs, columns=COLUMNS)
    if len(df):
        df = df.astype({"ts": "int64", "ch": "int8", "eid": "int32", "grp": "int8", "rec": "int64", "lt": "int16",
                        "dpt": "int32", "fdir": "int8", "sgn": "int8", "clen": "int32", "cent": "float32",
                        "clr": "int8", "clr_ch": "int8", "cfg": "int8", "tsx": "int8"})
    stats["events"] = len(df)
    return df, dict(stats)
