"""Detector adapters for failure-drill: ``detector(batch, baseline, state, **params) -> bool`` (True = alert)."""
from __future__ import annotations

import pandas as pd

from .monitor import build_profile, check_drift, check_performance


def _profile(baseline: pd.DataFrame, state: dict, features, prediction, target, metric):
    if "profile" not in state:
        state["profile"] = build_profile(baseline, list(features), prediction, target, metric)
    return state["profile"]


def detect_drift(batch: pd.DataFrame, baseline: pd.DataFrame, state: dict, features=("vibration_rms", "temperature_c"),
                 prediction: str | None = None, psi_fail: float = 0.25, group_by: str | None = None,
                 bins: int = 10) -> bool:
    """Alert when any monitored input (or the prediction) drifts past the PSI failure limit.

    With ``group_by`` (for example ``"plant"``) each group is compared with its own baseline, so a change at one
    site is not diluted by the sites that did not change.
    """
    if group_by is None:
        prof = _profile(baseline, state, features, prediction, None, "mae")
        return any(r.status == "fail" for r in check_drift(prof, batch, psi_fail=psi_fail))
    profiles = state.setdefault("profiles", {})
    for key, cur in batch.groupby(group_by):
        if key not in profiles:
            ref = baseline[baseline[group_by] == key]
            profiles[key] = build_profile(ref, list(features), prediction, None, "mae", bins=bins)
        if any(r.status == "fail" for r in check_drift(profiles[key], cur, psi_fail=psi_fail)):
            return True
    return False


def detect_degradation(batch: pd.DataFrame, baseline: pd.DataFrame, state: dict, prediction: str = "predicted_wear",
                       target: str = "actual_wear", metric: str = "mae", suspend_pct: float = 50.0) -> bool:
    """Alert when the model's error on newly labelled outcomes exceeds the suspension limit."""
    prof = _profile(baseline, state, [], prediction, target, metric)
    return check_performance(prof, batch, suspend_pct=suspend_pct).status == "fail"
