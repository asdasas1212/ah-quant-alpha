"""Backtesting & multi-strategy empirical evaluation engine."""
from .engine import compute_performance_metrics, run_empirical_3yr_suite, run_full_empirical_suite

__all__ = ["run_full_empirical_suite", "run_empirical_3yr_suite", "compute_performance_metrics"]
