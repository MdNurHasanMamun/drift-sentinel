"""drift-sentinel: input drift, prediction drift, and performance checks for deployed predictive models.

A maintenance or demand model keeps producing confident numbers after the machine is rebuilt, the supplier changes,
or the product mix shifts. drift-sentinel records a baseline profile when a model is approved, compares each new
batch with it, and turns the comparison into a decision: continue, warn, suspend, or roll back.
"""
from .stats import ks_statistic, psi
from .monitor import Result, build_profile, check_drift, check_performance, decide

__version__ = "0.1.0"
__all__ = ["Result", "build_profile", "check_drift", "check_performance", "decide", "ks_statistic", "psi", "__version__"]
