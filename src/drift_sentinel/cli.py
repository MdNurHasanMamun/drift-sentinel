"""Command line: drift-sentinel {baseline,check}."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .monitor import build_profile, check_drift, check_performance, decide


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="drift-sentinel", description="Drift and performance checks for deployed models.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline", help="profile the data a model was approved on")
    b.add_argument("data"); b.add_argument("--features", required=True, help="comma-separated feature columns")
    b.add_argument("--prediction"); b.add_argument("--target"); b.add_argument("--metric", default="mae")
    b.add_argument("--model-id", default="model"); b.add_argument("--owner", default="")
    b.add_argument("-o", "--out", default="profile.json")
    c = sub.add_parser("check", help="compare a new batch with the baseline profile")
    c.add_argument("profile"); c.add_argument("data")
    c.add_argument("--psi-warn", type=float, default=0.1); c.add_argument("--psi-fail", type=float, default=0.25)
    c.add_argument("--warn-pct", type=float, default=20.0); c.add_argument("--suspend-pct", type=float, default=50.0)
    c.add_argument("--json", action="store_true")
    a = p.parse_args(argv)

    if a.cmd == "baseline":
        prof = build_profile(pd.read_csv(a.data), a.features.split(","), a.prediction, a.target, a.metric,
                             model_id=a.model_id, owner=a.owner)
        Path(a.out).write_text(json.dumps(prof), encoding="utf-8")
        print(f"baseline for {a.model_id}: {len(prof['features'])} columns, {prof['n_rows']} rows -> {a.out}")
        return 0
    prof = json.loads(Path(a.profile).read_text(encoding="utf-8"))
    df = pd.read_csv(a.data)
    res = check_drift(prof, df, a.psi_warn, a.psi_fail) + [check_performance(prof, df, a.warn_pct, a.suspend_pct)]
    decision = decide(res)
    if a.json:
        print(json.dumps({"decision": decision, "results": [r.to_dict() for r in res]}, indent=2))
    else:
        for r in res:
            print(f"[{r.status.upper():4}] {r.control_id} {r.subject}: {r.detail}"
                  + (f"  -> {r.failure_action}" if r.status != "pass" and r.failure_action else ""))
        print(f"DECISION: {decision}")
    return 0 if decision in ("continue", "continue_with_warning") else 1


if __name__ == "__main__":
    sys.exit(main())
