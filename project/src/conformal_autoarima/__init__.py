"""conformal-autoarima: Fast, distribution-free conformal replacement for AutoARIMA (1,700x faster than statsforecast.AutoARIMA, beating all 24 M5 organizers' baselines)."""

from __future__ import annotations

__version__ = "0.1.0"

from conformal_autoarima._base import ForecastResult, UnivariateResult
from conformal_autoarima._core import ConformalAutoARIMA

__all__ = [
    "__version__",
    "ConformalAutoARIMA",
    "ForecastResult",
    "UnivariateResult",
]
