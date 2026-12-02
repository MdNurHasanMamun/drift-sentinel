# drift-sentinel

**Input drift, prediction drift, and performance checks for deployed predictive models, with a clear decision:
continue, warn, suspend, or roll back.**

A maintenance model trained on vibration and temperature readings before a press was rebuilt keeps scoring the
rebuilt press as if nothing had changed, and the maintenance schedule follows it. `drift-sentinel` records a baseline
profile when a model is approved, compares each new batch with it, and turns the comparison into an operating
decision that names its failure action.

It is one of four open tools for keeping AI-enabled business-intelligence and predictive-analytics systems reliable
in the production, maintenance, and supply-chain decisions of small and medium-sized manufacturers:

| Tool | Control family |
|---|---|
| [kpi-guard](https://github.com/MdNurHasanMamun/kpi-guard) | KPI definitions and change control |
| [feed-check](https://github.com/MdNurHasanMamun/feed-check) | Data freshness and completeness |
| **drift-sentinel** | Data and model drift; model performance |
| [failure-drill](https://github.com/MdNurHasanMamun/failure-drill) | Validation of the controls by deliberate failure |

## Install

```bash
pip install git+https://github.com/MdNurHasanMamun/drift-sentinel.git
```

Requires Python 3.10+, pandas, and NumPy (no SciPy).

## Quick start

```bash
python examples/make_example_data.py          # synthetic press data before and after a rebuild

drift-sentinel baseline examples/baseline.csv --features vibration_rms,temperature_c,load_pct \
    --prediction predicted_wear --target actual_wear --model-id press-wear --owner "Maintenance engineer" -o profile.json

drift-sentinel check profile.json examples/after_rebuild.csv
#  [FAIL] DRIFT-01 vibration_rms: input drift: PSI 8.159 ...
#  [PASS] DRIFT-01 temperature_c: input drift: PSI 0.048 ...
#  [FAIL] DRIFT-02 predicted_wear: prediction drift: PSI 5.458 ...
#  [FAIL] PERF-01 press-wear: mae 1.036 vs baseline 0.117 (+786% worse; warn at 20%, suspend at 50%)
#  DECISION: suspend_and_roll_back
```

## Controls

| ID | Check | Default limits | Failure action |
|---|---|---|---|
| DRIFT-01 | Input drift per feature (Population Stability Index; optional Kolmogorov-Smirnov) | warn 0.10, fail 0.25, raised for small batches (see below) | Review whether the model still applies; consider retraining |
| DRIFT-02 | Prediction drift | same as DRIFT-01 | same |
| PERF-01 | Error on newly labelled outcomes vs baseline (MAE, RMSE, or accuracy) | warn at 20% worse, fail at 50% worse | Suspend the model; fall back to the last approved version or a manual rule |

`decide()` returns `continue`, `continue_with_warning`, `suspend_pending_review` (a drift failure), or
`suspend_and_roll_back` (a performance failure).

**Small batches.** PSI is noisy when a batch is small: with 72 rows and 10 bins, sampling noise alone often exceeds
the textbook 0.25 limit. By default the fail limit is raised to the PSI that noise would exceed with probability
0.001 for that batch size (a chi-square bound), and empty bins in the current batch get a half-count, so one empty
bin cannot inflate PSI through log(0). Both changes came out of the `failure-drill` validation runs, where the plain
0.25 limit produced false alarms on about half of clean per-plant batches; with them, the false-alarm rate fell to
about 1% of batches while a one-standard-deviation input shift at one plant was still caught in all 20 trials,
within one day of the change. Set `alpha=None` to use fixed limits.

Results map to MEASURE 2.4 (monitoring in production) and the MANAGE function of the NIST AI Risk Management
Framework, and share one JSON format with the other three tools.

## Python API

```python
from drift_sentinel import build_profile, check_drift, check_performance, decide
profile = build_profile(train_df, ["vibration_rms", "temperature_c"], "predicted_wear", "actual_wear", "mae")
results = check_drift(profile, batch_df) + [check_performance(profile, batch_df)]
decision = decide(results)
```

`drift_sentinel.drill.detect_drift` and `detect_degradation` are the adapters used by `failure-drill`;
`detect_drift(group_by="plant")` compares each site with its own baseline so a change at one plant is not diluted.

## Status and limitations

Version 0.1.0, an early release tested on synthetic data only. PSI and KS detect changes in the distribution of each
input separately; they do not detect a change in the relationship between inputs and outcomes until labelled
outcomes arrive (PERF-01). Thresholds should be set per model and written down before monitoring starts.

## License

MIT. See [LICENSE](LICENSE). Citation details are in [CITATION.cff](CITATION.cff).
