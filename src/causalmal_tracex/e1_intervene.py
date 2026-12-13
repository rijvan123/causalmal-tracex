# Project : CausalMal-TraceX: Causal Counterfactual Deep Learning for Attribution and Verification of Malware Activities
# Author  : Rijvan Beg <rijvan.beg@gmail.com>
# Affil.  : Department of Computer Science and Engineering, SRM University-AP, Amaravati-522240, Andhra Pradesh, India
# Code    : https://github.com/rijvan123/causalmal-tracex
# Archive : https://doi.org/10.5281/zenodo.25144969
# Licence : MIT — Copyright (c) 2026 Rijvan Beg
"""Apply E1 intervention settings to incidents (event level), re-window, and describe the visible artefacts.

A setting is (family, variant, rate). Families: clear (keep_event | remove_event), disable (channel | provider |
event_types, each silent | visible), file_delete (unlogged | logged), timestomp (-), replay (recorded actions).
artefacts() gives the observable artefact vector used by the intervention-leakage check (P6): zero-activity window
share, longest zero run and its position, volume change points, flag counts, absence count, tampered share, length.
"""
import numpy as np

from causalmal_tracex import interventions as iv
from causalmal_tracex.e1_features import aggregate, window_features

SETTINGS_E1 = [("clear", "keep_event"), ("clear", "remove_event"), ("disable", "channel:silent"),
               ("disable", "channel:visible"), ("disable", "provider:silent"), ("disable", "event_types:silent"),
               ("file_delete", "unlogged"), ("file_delete", "logged"), ("timestomp", "-")] + \
              [("missing", f"{u}:{m}") for u in ("cells", "event_types", "windows", "channels") for m in ("MCAR", "MAR", "MNAR")]
ART_NAMES = ["zero_window_share", "longest_zero_run", "first_zero_pos", "last_zero_pos", "n_change_points",
             "max_jump", "max_jump_pos", "flag_clearing", "flag_logging_config", "flag_silence_security",
             "flag_silence_system", "flag_silence_sysmon", "flag_silence_powershell", "flag_time_inconsistency",
             "absent_channels", "tampered_share", "length_share", "nan_share", "nan_window_share"]
JUMP = 2.0                                                                         # |delta log1p(volume)| threshold


def apply_setting(ev, family, variant, rate, rng):
    """Event table -> (intervened event table, footprint)."""
    if family == "clear":
        return iv.e1_clear(ev, rate, rng, keep_event=(variant == "keep_event"))
    if family == "disable":
        scope, vis = variant.split(":")
        return iv.e1_disable(ev, rate, rng, scope=scope, visible=(vis == "visible"))
    if family == "file_delete":
        return iv.e1_file_delete(ev, rate, rng, logged=(variant == "logged"))
    if family == "timestomp":
        return iv.e1_timestomp(ev, rate, rng)
    raise ValueError(family)


def artefacts(X, spec, tampered):
    """Observable artefact vector of one windowed record (activity content is not used)."""
    T = len(X)
    a = np.zeros(len(ART_NAMES), np.float32)
    if T == 0:
        return a
    act = np.nan_to_num(X[:, :spec.flag_start]).sum(1)
    z = act == 0
    a[0] = z.mean()
    runs, best, cur, first, last = [], 0, 0, -1, -1
    for i, v in enumerate(z):
        cur = cur + 1 if v else 0
        best = max(best, cur)
        if v and first < 0:
            first = i
        if v:
            last = i
    a[1], a[2], a[3] = best / spec.T, (first if first >= 0 else T) / spec.T, (last + 1) / spec.T
    vol = np.nan_to_num(X[:, spec.stat_start + 15])
    d = np.abs(np.diff(vol)) if T > 1 else np.zeros(1)
    a[4] = (d > JUMP * vol.std() + 1e-9).sum() if T > 1 else 0
    a[5] = d.max() if len(d) else 0
    a[6] = (int(np.argmax(d)) / spec.T) if len(d) else 0
    a[7:14] = X[:, spec.flag_start:spec.flag_start + 7].sum(0)
    a[14] = X[0, spec.flag_start + 7:spec.flag_start + 11].sum()
    a[15] = len(tampered) / T
    a[16] = T / spec.T
    nan = np.isnan(X[:, :spec.flag_start])
    a[17], a[18] = nan.mean(), nan.any(1).mean()
    return a


def window(ev, spec, collected):
    X, meta = window_features(ev, spec, collected=collected)
    return X, meta


def run_incident(ev, spec, setting, seed):
    """One incident and one setting -> dict with original and intervened windows, artefacts and footprint."""
    collected = [bool((ev.ch == c).any()) for c in range(4)]
    X0, m0 = window(ev, spec, collected)
    out = {"X0": X0, "art0": artefacts(X0, spec, m0["tampered"])}
    if setting is None:
        out.update({"X1": X0, "art1": out["art0"], "fp": {"family": "none"}})
        return out
    family, variant, rate = setting
    rng = np.random.default_rng(seed)
    if family == "missing":                                                   # visible nuisance loss on windows
        unit, mech = variant.split(":")
        X1, M = iv.e1_missingness(np.pad(X0, ((0, 0), (0, 0))), len(X0), spec, unit, mech, rate, rng)
        fp = {"family": "missing", "variant": variant, "rate": rate, "removed_share": float(M.mean()), "n_added": 0}
        out.update({"X1": X1, "art1": artefacts(X1, spec, m0["tampered"]), "fp": fp, "agg1": aggregate(np.nan_to_num(X1))})
        return out
    ev1, fp = apply_setting(ev, family, variant, rate, rng)
    X1, m1 = window(ev1, spec, collected)
    fp.update({"rate": rate, "removed_share": fp.get("n_removed", 0) / max(len(ev), 1)})
    out.update({"X1": X1, "art1": artefacts(X1, spec, m1["tampered"]), "fp": fp, "agg1": aggregate(X1)})
    return out
