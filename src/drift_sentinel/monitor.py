"""Baseline profiles, drift checks, performance checks, and the continue / warn / suspend / roll back decision."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from .stats import ks_statistic, proportions, psi, psi_critical, quantile_edges

NIST = "MEASURE 2.4 (monitored in production); MANAGE (suspend or roll back on failure)"
METRICS = {
    "mae": lambda y, p: float(np.mean(np.abs(y - p))),
    "rmse": lambda y, p: float(np.sqrt(np.mean((y - p) ** 2))),
    "accuracy": lambda y, p: float(np.mean(y == p)),
}
HIGHER_IS_BETTER = {"accuracy"}


@dataclass
class Result:
    control_id: str
    subject: str
    status: str  # "pass" | "warn" | "fail"
    detail: str
    family: str = "Data and model drift"
    failure_action: str = ""
    owner: str = ""
    nist_ai_rmf: str = NIST
    value: float | None = None
    checked_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_profile(df: pd.DataFrame, features: list[str], prediction: str | None = None, target: str | None = None,
                  metric: str = "mae", bins: int = 10, model_id: str = "model", owner: str = "") -> dict[str, Any]:
    """Record the reference distribution of each feature and of the predictions, and the baseline performance."""
    prof: dict[str, Any] = {"model_id": model_id, "owner": owner, "created_at": datetime.now(timezone.utc).isoformat(),
                            "n_rows": int(len(df)), "bins": bins, "features": {}, "metric": metric}
    cols = list(features) + ([prediction] if prediction else [])
    for c in cols:
        edges = quantile_edges(df[c], bins)
        prof["features"][c] = {"edges": [float(e) if np.isfinite(e) else None for e in edges],
                               "proportions": proportions(df[c], edges).tolist(),
                               "sample": df[c].dropna().sample(min(len(df), 2000), random_state=0).astype(float).tolist(),
                               "is_prediction": c == prediction}
    if prediction and target:
        prof["prediction"], prof["target"] = prediction, target
        prof["baseline_metric"] = METRICS[metric](df[target].to_numpy(float), df[prediction].to_numpy(float))
    return prof


def _edges(stored) -> np.ndarray:
    e = np.array([np.nan if x is None else x for x in stored], dtype=float)
    e[0], e[-1] = -np.inf, np.inf
    return e


def check_drift(profile: dict[str, Any], current: pd.DataFrame, psi_warn: float = 0.1, psi_fail: float = 0.25,
                ks_fail: float | None = None, min_rows: int = 30, alpha: float | None = 0.001) -> list[Result]:
    """Compare each profiled column of ``current`` with the baseline (PSI, plus KS when ``ks_fail`` is set).

    With ``alpha`` set (default 0.001), the warn and fail limits are raised to the PSI that sampling noise alone
    would exceed with probability ``alpha`` for this batch size, so small batches do not raise false alarms.
    Set ``alpha=None`` to use the fixed limits only.
    """
    out = []
    owner = profile.get("owner", "")
    for col, ref in profile["features"].items():
        kind = "prediction drift" if ref.get("is_prediction") else "input drift"
        cid = "DRIFT-02" if ref.get("is_prediction") else "DRIFT-01"
        if col not in current.columns:
            out.append(Result(cid, col, "fail", "column missing from current data", owner=owner,
                              failure_action="Suspend scoring; the input contract has changed"))
            continue
        vals = current[col].dropna()
        if len(vals) < min_rows:
            out.append(Result(cid, col, "warn", f"only {len(vals)} rows; need {min_rows} for a drift test", owner=owner))
            continue
        p = psi(ref["proportions"], proportions(vals, _edges(ref["edges"]), pseudo_count=0.5))
        ks = ks_statistic(ref["sample"], vals) if ks_fail is not None else None
        fail_at, warn_at = psi_fail, psi_warn
        if alpha is not None:
            crit = psi_critical(profile.get("n_rows", len(vals)), len(vals), len(ref["proportions"]), alpha)
            fail_at, warn_at = max(psi_fail, crit), max(psi_warn, crit / 2)
        status = "fail" if p > fail_at or (ks is not None and ks > ks_fail) else ("warn" if p > warn_at else "pass")
        detail = (f"{kind}: PSI {p:.3f} (warn {warn_at:.3f}, fail {fail_at:.3f} for n={len(vals)})"
                  + (f"; KS {ks:.3f}" if ks is not None else ""))
        out.append(Result(cid, col, status, detail, owner=owner, value=p,
                          failure_action="" if status == "pass" else
                          "Review whether the model still applies to current conditions; consider retraining"))
    return out


def check_performance(profile: dict[str, Any], current: pd.DataFrame, warn_pct: float = 20.0,
                      suspend_pct: float = 50.0) -> Result:
    """Compare the model's metric on newly labelled data with its baseline.

    Degradation of ``warn_pct`` percent or more warns; ``suspend_pct`` or more fails with a suspend/roll-back action.
    """
    metric, base = profile["metric"], profile.get("baseline_metric")
    y, pred = profile.get("target"), profile.get("prediction")
    if base is None or y not in current.columns or pred not in current.columns:
        return Result("PERF-01", profile["model_id"], "warn", "no labelled outcomes or no baseline metric yet",
                      family="Model performance", owner=profile.get("owner", ""))
    lab = current.dropna(subset=[y, pred])
    value = METRICS[metric](lab[y].to_numpy(float), lab[pred].to_numpy(float))
    worse = (base - value) / base * 100 if metric in HIGHER_IS_BETTER else (value - base) / max(base, 1e-12) * 100
    status = "fail" if worse >= suspend_pct else ("warn" if worse >= warn_pct else "pass")
    return Result("PERF-01", profile["model_id"], status,
                  f"{metric} {value:.4g} vs baseline {base:.4g} ({worse:+.0f}% {'worse' if worse > 0 else 'better'}; "
                  f"warn at {warn_pct:g}%, suspend at {suspend_pct:g}%)",
                  family="Model performance", owner=profile.get("owner", ""), value=value,
                  failure_action={"fail": "Suspend the model; fall back to the last approved version or a manual rule",
                                  "warn": "Increase review frequency; prepare retraining"}.get(status, ""))


def decide(results: list[Result]) -> str:
    """Turn check results into one operating decision for the model."""
    perf = [r for r in results if r.control_id == "PERF-01"]
    if any(r.status == "fail" for r in perf):
        return "suspend_and_roll_back"
    if any(r.status == "fail" for r in results):
        return "suspend_pending_review"
    if any(r.status == "warn" for r in results):
        return "continue_with_warning"
    return "continue"
