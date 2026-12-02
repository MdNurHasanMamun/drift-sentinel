"""Distribution-comparison statistics implemented with NumPy only."""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def quantile_edges(values, bins: int = 10) -> np.ndarray:
    """Bin edges at baseline quantiles; outer edges are open so new extreme values still land in a bin."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    edges = np.unique(np.quantile(v, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant feature
        edges = np.array([v.min() - 0.5, v.min() + 0.5]) if len(v) else np.array([-0.5, 0.5])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def proportions(values, edges, pseudo_count: float = 0.0) -> np.ndarray:
    """Share of values in each bin. ``pseudo_count`` (e.g. 0.5) is added to every bin so that an empty bin in a small
    batch does not inflate PSI through log(0); use it for the current batch, not for a large baseline."""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    counts, _ = np.histogram(v, bins=edges)
    counts = counts + pseudo_count
    total = counts.sum()
    return counts / total if total else np.zeros(len(counts))


def psi(expected, actual) -> float:
    """Population Stability Index between two binned distributions (proportions summing to 1).

    Common reading: below 0.1 stable, 0.1 to 0.25 moderate shift, above 0.25 major shift.
    """
    e = np.clip(np.asarray(expected, dtype=float), EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_critical(n_ref: int, n_cur: int, bins: int, alpha: float = 0.001) -> float:
    """PSI value that sampling noise alone exceeds with probability ``alpha``.

    Under no drift, PSI / (1/n_ref + 1/n_cur) is approximately chi-square with (bins - 1) degrees of freedom, so small
    batches produce large PSI values by chance. Using max(fixed limit, this value) keeps false alarms near ``alpha``
    per test. The chi-square quantile uses the Wilson-Hilferty approximation (no SciPy needed).
    """
    from statistics import NormalDist
    k = max(bins - 1, 1)
    z = NormalDist().inv_cdf(1 - alpha)
    q = k * (1 - 2 / (9 * k) + z * (2 / (9 * k)) ** 0.5) ** 3
    return float(q * (1 / max(n_ref, 1) + 1 / max(n_cur, 1)))


def ks_statistic(sample_a, sample_b) -> float:
    """Two-sample Kolmogorov-Smirnov statistic (largest gap between the empirical CDFs)."""
    a = np.sort(np.asarray(sample_a, dtype=float)); a = a[~np.isnan(a)]
    b = np.sort(np.asarray(sample_b, dtype=float)); b = b[~np.isnan(b)]
    if not len(a) or not len(b):
        return float("nan")
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / len(a)
    cdf_b = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(cdf_a - cdf_b)))
