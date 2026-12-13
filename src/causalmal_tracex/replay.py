# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Replay set of real anti-forensic incidents (Section 2.5) and the replay operator.

An incident is replay-eligible when its forwarded logs contain the anti-forensic action AND at least one event that
the action would have destroyed on a host without log forwarding, in a channel D1 collected for that incident:
  clear   (1102, 104, wevtutil cl, Clear-EventLog): every event of the cleared channel before the action time;
  disable (auditpol, wevtutil sl /e:false, service stop, Sysmon unload, EventLog stopped): the channel after it;
  file deletion (Sysmon 23/26 with the path of a file created earlier in the trace; T1070.004 operator):
          the file-creation artefacts (Sysmon 11, 15, 2) of that path before the deletion.
The removed events are the ground truth of the necessity tests. Replays are counterfactual evidence and are labelled.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from causalmal_tracex.e1_features import load_incident_events  # noqa: E402

CHAN = {"security": [0], "system": [1], "microsoft-windows-sysmon/operational": [2], "sysmon": [2],
        "microsoft-windows-powershell/operational": [3], "powershell": [3], "windows powershell": [3],
        "all": [0, 1, 2, 3]}
LOG_ACTIONS = {"clear": "clear", "clear_event": "clear", "disable_channel": "disable",
               "disable_channel_event": "disable"}
CREATE_EIDS = (11, 15, 2)                                                        # Sysmon file-creation artefacts


def replay_mask(ev, actions):
    """Boolean mask of events the actions would destroy; actions = list of (kind, ts, channels)."""
    kill = np.zeros(len(ev), bool)
    ts, ch = ev.ts.to_numpy(), ev.ch.to_numpy()
    for kind, t, chans in actions:
        inch = np.isin(ch, chans)
        if kind == "clear":
            kill |= inch & (ts < t) & ~((ev.clr.to_numpy() == 1))               # the clearing record itself stays
        elif kind == "disable":
            kill |= inch & (ts > t)
    return kill


def file_delete_mask(ev):
    """Creation artefacts of files whose deletion (Sysmon 23/26) is recorded later in the same trace."""
    dele = ev[(ev.ch == 2) & ev.eid.isin([23, 26]) & (ev.fil != "")]
    if not len(dele):
        return np.zeros(len(ev), bool), 0
    first_del = dele.groupby("fil").ts.min()
    cre = (ev.ch == 2) & ev.eid.isin(CREATE_EIDS) & ev.fil.isin(first_del.index)
    kill = cre.to_numpy() & (ev.ts.to_numpy() < ev.fil.map(first_del).fillna(-1).to_numpy())
    return kill, int(len(first_del))


def main():
    inc_csv, acts_csv, events_dir, out = sys.argv[1:5]
    inc = pd.read_csv(inc_csv, dtype=str).fillna("")
    acts = pd.read_csv(acts_csv, dtype={"target": str}).fillna({"target": "unknown"})
    rows = []
    cand = set(acts.incident_id) | set(inc.incident_id)
    for r in inc[inc.incident_id.isin(cand)].itertuples():
        ev = load_incident_events(r.oids.split(";"), events_dir)
        if not len(ev):
            continue
        collected = sorted(set(ev.ch.astype(int)))
        a = acts[(acts.incident_id == r.incident_id) & acts.action.isin(list(LOG_ACTIONS))]
        log_actions = []
        for x in a.itertuples():
            chans = [c for c in CHAN.get(str(x.target).lower(), []) if c in collected]
            if chans:
                log_actions.append((LOG_ACTIONS[x.action], int(x.ts), chans))
        kill_log = replay_mask(ev, log_actions) if log_actions else np.zeros(len(ev), bool)
        kill_fd, n_deleted_paths = file_delete_mask(ev)
        if kill_log.sum() == 0 and kill_fd.sum() == 0 and not log_actions:
            continue
        rows.append({"incident_id": r.incident_id, "yml_path": r.yml_path, "split": r.split,
                     "techniques_v20_1": r.techniques_v20_1, "collected_channels": ";".join(map(str, collected)),
                     "log_actions": ";".join(f"{k}@{t}:{'/'.join(map(str, c))}" for k, t, c in log_actions),
                     "n_log_actions": len(log_actions), "n_destroyed_by_log_actions": int(kill_log.sum()),
                     "n_deleted_paths": n_deleted_paths, "n_destroyed_by_file_deletion": int(kill_fd.sum()),
                     "n_events": int(len(ev)),
                     "eligible_log_replay": bool(kill_log.sum() > 0),
                     "eligible_file_deletion_replay": bool(kill_fd.sum() > 0)})
    rep = pd.DataFrame(rows)
    rep.to_csv(os.path.join(out, "d1_replay_set.csv"), index=False)
    summ = {"incidents_with_log_action_in_collected_channel": int((rep.n_log_actions > 0).sum()),
            "eligible_log_replays": int(rep.eligible_log_replay.sum()),
            "eligible_log_replays_by_split": rep[rep.eligible_log_replay].split.value_counts().to_dict(),
            "eligible_file_deletion_replays": int(rep.eligible_file_deletion_replay.sum()),
            "eligible_file_deletion_by_split": rep[rep.eligible_file_deletion_replay].split.value_counts().to_dict(),
            "events_destroyed_log_replays": int(rep.n_destroyed_by_log_actions.sum()),
            "events_destroyed_file_deletion": int(rep.n_destroyed_by_file_deletion.sum())}
    json.dump(summ, open(os.path.join(out, "d1_replay_summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print(rep[rep.eligible_log_replay][["incident_id", "yml_path", "split", "log_actions", "n_destroyed_by_log_actions", "n_events"]].to_string())


if __name__ == "__main__":
    main()
