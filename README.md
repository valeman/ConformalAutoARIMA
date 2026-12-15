# ConformalAutoARIMA

**Fast, distribution-free conformal replacement for AutoARIMA (1,700x faster than statsforecast.AutoARIMA, beating all 24 M5 organizers' baselines).**

[![PyPI](https://img.shields.io/pypi/v/ConformalAutoARIMA.svg)](https://pypi.org/project/ConformalAutoARIMA/)
[![CI](https://github.com/valeman/ConformalAutoARIMA/actions/workflows/tests.yml/badge.svg)](https://github.com/valeman/ConformalAutoARIMA/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)

Built as a pure-NumPy (+ optional Numba JIT) drop-in replacement for `statsforecast.AutoARIMA` — zero `statsmodels`, `scipy`, or `R` dependencies, guaranteed **0% quantile crossing**, and also included in the unified [conformalforecasting](https://github.com/valeman/conformalforecasting) library.

---

## Highlights

- **New in v0.3.1 — Dual-Timescale Volatility, Short-Window Conformal Twins & Opt-In `regime_adapt=True`:** cuts real-world streaming geometric-mean sWIS by **−2.91%** vs v0.3.0 (`p = 0.0002` across 237 cross-domain series / 27 datasets, 0 faults) and lifts abrupt regime-shift `[+1..+10]` local 90% coverage by **+5.3 pp** (`p < 0.0001`, with zero stationary WIS cost). Enabling opt-in `regime_adapt=True` activates fast-forgetting drift experts and a zero-drift split-tail Conformal-PID layer (**+8.2 pp** post-break coverage, **−8.8%** WIS `50W/0L` on slope breaks).
- **Full-Corpus 2,782-Dataset Online Streaming Benchmark (v0.3.0):** ranks **#3 out of 84 methods overall** with **0 failures / 0 NaNs**, cutting collection-balanced WIS by **−39.0%** vs SplitConformal (0.610, 95% CI [0.558, 0.658]) and **−34.0%** vs Laplace skaters (0.660, 95% CI [0.607, 0.714], **90.6%** win rate, MAE **0.655×**, W90 **0.518×**, **95.1% / 91.0%** empirical 95% / 90% coverage). On the **zero-BOOM 130-dataset classic/benchmark core** (LOTSA, TIME, fev/GiftEval/Chronos), achieves **0.658** rel WIS vs Laplace (**96.2%** win rate, 94.1% / 89.9% coverage, 0 faults). Also ranks **#2 on UCFB Track A** (336 units, 7 equal-weight pillars, 0.6404 rel WIS, 0.26 s median) and **#2 open-source on UCFB Track B** (242 multi-step views, 0.6617 rel CRPS, 0.032 s — 81× faster than Laplace): [conformalbenchmark.org](https://conformalbenchmark.org).
- **1,720× faster** than statsforecast AutoARIMA on seasonal m=12 series (16.4 ms vs 28,273 ms per series) with tighter 90% coverage (**90.6%** vs 88.1%).
- **M5 Competition (All 42,840 Official Series, 71.4s on 6 CPU cores):** achieves **0.6698 WRMSSE** (Dir+BU — beating all 24 official M5 organizers' baselines, −15.8% vs ARIMA_td and −26.2% vs ARIMA_bu) and **0.1979 WSPL** (beating both official ETS 0.2059 and ARIMA 0.2046; beating **24/50** Kaggle Top-50 ML winners on L10, **28/50** on L11, and **39/50** on L12!).
- **Exact Multiplicative CSS + 2-Pass Hannan–Rissanen SARIMA + Online Leaky-SPD RLS-SAR:** zero Kalman-filter MLE failures, exact finite-sample split conformal calibration (`conformal_rule="split_exact_capped"`, zero infinite intervals), Conformal Hurdle intermittent guard, optional exogenous regressors (`X`, `X_future`), and **0% quantile crossing**.

---

## Installation

```bash
pip install ConformalAutoARIMA
# Optional Numba JIT acceleration (10x-100x faster):
pip install "ConformalAutoARIMA[fast]"
```

## Quick Start

```python
import numpy as np
from conformal_autoarima import ConformalAutoARIMA

rng = np.random.default_rng(0)
t = np.arange(180, dtype=float)
y = 100.0 + 0.25 * t + 12.0 * np.sin(2.0 * np.pi * t / 12.0) + rng.normal(0.0, 2.5, size=180)

# Multi-step point + distribution-free conformal intervals
model = ConformalAutoARIMA(season_length=12).fit(y)
fc = model.forecast(h=12, level=(80, 95))
print(fc.predictions)  # shape (12,)
print(fc.intervals)    # shape (12, 2, 2) -> non-crossing 80% and 95% intervals

# Arbitrary multi-quantile grid (e.g., M5 9-quantile competition grid)
pt, Q = model.forecast_quantiles(h=12, quantiles=(0.05, 0.25, 0.5, 0.75, 0.95))

# Strictly causal online streaming 1-step-ahead conformal intervals (v0.3.0)
stream_res = ConformalAutoARIMA(season_length=12).fit(y[:140]).run(
    y[140:], alpha=(0.05, 0.10, 0.50), batch_size=10
)

# Optional exogenous regressors (e.g., promotions, SNAP, holidays)
# model = ConformalAutoARIMA(season_length=7, nonnegative=True).fit(y_train, X=X_train)
# fc_x = model.forecast(h=28, level=(80, 95), X_future=X_future)
```

---

## Verified Benchmarks

| Benchmark | Model | ms/ser | Point Error | Probabilistic | Coverage |
| --- | --- | :---: | :---: | :---: | :---: |
| 4-Regime Stress Suite (m=12, H=12) | **ConformalAutoARIMA** | **16.44** | MAE 9.317 | Pinball 3.031 | **90.6%** *(target 90%)* |
| 4-Regime Stress Suite (m=12, H=12) | statsforecast AutoARIMA | 28,272.59 | MAE 9.099 | Pinball 2.897 | 88.1% |
| M5 Official All 42,840 Series (m=7, H=28) | **ConformalAutoARIMA** | **1.67** *(6-core wall)* | WRMSSE **0.6698** | WSPL **0.1979** | Upper q995 **98.5%** |
| M5 Official Organizers (Scores and Ranks) | ARIMA_td / ARIMA_bu / ARIMA | — | WRMSSE 0.7957 / 0.9075 | WSPL 0.2046 | Upper q995 97.3% |
| Full-Corpus Streaming (2,782 datasets, 4 equal-weight collections, 11 levels) | **ConformalAutoARIMA v0.3.0** | **0 faults / 0 NaN** | MAE **0.655×** Laplace | WIS **0.610** vs Split / **0.660** vs Laplace (**90.6%** wins, W90 **0.518×**) | **95.1% / 91.0%** *(95% / 90%)* |
| Zero-BOOM Classic Core (130 datasets: LOTSA, TIME, fev/GiftEval/Chronos) | **ConformalAutoARIMA v0.3.0** | **0 faults / 0 NaN** | MAE **0.780×** Laplace | WIS **0.636** vs Split / **0.658** vs Laplace (**96.2%** wins) | **94.1% / 89.9%** *(95% / 90%)* |
| Full-Corpus Streaming Reference Baselines (2,782 datasets) | Laplace (skaters) / SplitConformal | 0 faults | MAE 1.000× / 1.332× | WIS 0.912 / 1.000 vs Split | 94.8% / 92.5% *(cov95)* |

---

## Conformal Methodology

ConformalAutoARIMA replaces Gaussian parametric prediction intervals with **horizon-specific, signed (asymmetric), locally scaled sequential conformal quantiles**:

1. **Signed Per-Horizon Nonconformity Scores:** Computes analytical k-step-ahead rollouts at causal historical origins and takes separate lower/upper empirical quantiles at each lead time k = 1, ..., H — capturing skew, zero boundaries, and heavy tails natively without random-walk √k inflation.
2. **Recency-Center + GEB-Stabilized Tails:** Recency-weights center quantiles (ρ = 0.993) to adapt to volatility shifts while blending extreme tails (0.005, 0.025, 0.975, 0.995) with full-history unweighted quantiles via Guided Empirical Bayes (GEB) shrinkage so tail effective sample size never collapses.
3. **Causal Scale Floor & Intermittent Hurdle Guard:** Protects dense series from EWMA volatility underflow during zero-stretches and routes zero-inflated intermittent series to exact Conformal Hurdle quantiles.
4. **Causal Multi-Step Original-Scale CV Hedge:** Combines candidate specifications via exponentially weighted Hedge on causal multi-step pinball and RMSE holdout loss rather than single-model AICc selection.

---

## Paper & References

- **Research Paper:** [*ConformalAutoARIMA: 1,700× Faster Distribution-Free Seasonal ARIMA with Conformal Hurdle Routing and GEB-Stabilized Tails*](project/paper/conformal_autoarima_paper.pdf) ([LaTeX source](project/paper/conformal_autoarima_paper.tex)).
- Valery Manokhin, B. Nurmatov, S. Sreenivas, and Y. Liang (2026). *Conformal Forecasting Benchmark Study*. Zenodo. [doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782)
- Also included in the unified Python conformal forecasting library: [valeman/conformalforecasting](https://github.com/valeman/conformalforecasting) and companion [valeman/conformal-ets](https://github.com/valeman/conformal-ets).

## License

MIT License — see [LICENSE](LICENSE).
