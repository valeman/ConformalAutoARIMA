"""Unit tests for conformal-autoarima (ConformalAutoARIMA)."""

from __future__ import annotations

import pickle
import numpy as np
import pytest

from conformal_autoarima import ConformalAutoARIMA, ForecastResult


def _seasonal(n: int = 160, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    return 80.0 + 0.25 * t + 12.0 * np.sin(2.0 * np.pi * t / m) + rng.normal(0.0, 2.0, size=n)


def test_forecast_shapes_non_crossing_and_immutability():
    y = _seasonal(160, 12, 0)
    model = ConformalAutoARIMA(season_length=12).fit(y)
    fc1 = model.forecast(h=12, alpha=0.1)
    assert isinstance(fc1, ForecastResult)
    assert fc1.predictions.shape == (12,)
    assert fc1.intervals.shape == (12, 2)
    assert np.all(np.isfinite(fc1.predictions))
    assert np.all(fc1.lower <= fc1.predictions + 1e-9)
    assert np.all(fc1.predictions <= fc1.upper + 1e-9)

    fc_lv = model.forecast(h=12, level=[50, 80, 95])
    assert fc_lv.intervals.shape == (12, 2, 3)
    assert np.all(fc_lv.intervals[:, 0, 2] <= fc_lv.intervals[:, 0, 1] + 1e-9)
    assert np.all(fc_lv.intervals[:, 1, 0] <= fc_lv.intervals[:, 1, 1] + 1e-9)

    pt, Q = model.forecast_quantiles(h=12, quantiles=(0.95, 0.05, 0.5))
    assert pt.shape == (12,) and Q.shape == (12, 3)
    assert np.all(Q[:, 1] <= Q[:, 2] + 1e-9) and np.all(Q[:, 2] <= Q[:, 0] + 1e-9)

    fc_again = model.forecast(h=12, alpha=0.1)
    np.testing.assert_array_equal(fc1.predictions, fc_again.predictions)


def test_strict_causality_and_out_of_stock_safety():
    y = _seasonal(120, 12, 4)
    y_test = y[112:].copy()
    y_pert = y_test.copy()
    y_pert[4:] += 1e4
    r1 = ConformalAutoARIMA(season_length=12).fit(y[:112]).run(y_test, alpha=[0.1, 0.2], batch_size=2)
    r2 = ConformalAutoARIMA(season_length=12).fit(y[:112]).run(y_pert, alpha=[0.1, 0.2], batch_size=2)
    np.testing.assert_array_equal(r1.predictions[:4], r2.predictions[:4])
    np.testing.assert_array_equal(r1.intervals[:4], r2.intervals[:4])

    # Out-of-stock zero stretch must never blow up upper quantiles
    rng = np.random.default_rng(5)
    y_oos = np.zeros(240, dtype=np.float64)
    y_oos[:40] = rng.poisson(2.0, size=40)
    y_oos[190:] = rng.poisson(3.0, size=50)
    pt, Q = ConformalAutoARIMA(season_length=7, nonnegative=True).fit(y_oos).forecast_quantiles(
        h=14, quantiles=(0.005, 0.5, 0.995)
    )
    assert np.all(np.isfinite(Q)) and float(Q.max()) < 50.0 * max(1.0, float(y_oos.max()))


def test_exogenous_pickle_and_validation():
    rng = np.random.default_rng(11)
    t = np.arange(180, dtype=np.float64)
    X = ((t % 14) == 0).astype(np.float64)[:, None]
    y = (100.0 + 8.0 * np.sin(2.0 * np.pi * t / 7.0)) * np.exp(0.3 * X[:, 0]) + rng.normal(0.0, 2.0, size=180)
    m = ConformalAutoARIMA(season_length=7, nonnegative=True).fit(y[:166], X=X[:166])
    fc = m.forecast(h=14, alpha=0.1, X_future=X[166:])
    assert np.all(np.isfinite(fc.predictions))

    m2 = pickle.loads(pickle.dumps(ConformalAutoARIMA(seasonal_period=7).fit(_seasonal(90, 7, 2))))
    assert np.isfinite(m2.predict())
    with pytest.raises(RuntimeError):
        ConformalAutoARIMA().forecast(h=4)
