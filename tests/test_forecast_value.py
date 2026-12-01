import numpy as np

from carbonshift import forecast_value as FV


def _signal(days=500, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(days * 24)
    level = 300 + np.cumsum(rng.normal(0, 5, days)).repeat(24)
    return level + 80 * np.sin(2 * np.pi * t / 24) + rng.normal(0, 20, len(t))


def test_decomposition_is_exact():
    rng = np.random.default_rng(1)
    T = rng.normal(300, 50, (40, 24))
    F = T + rng.normal(0, 30, (40, 24)) + rng.normal(0, 40, (40, 1))
    d = FV.decompose(F, T)
    assert abs(d["level_mse"] + d["shape_mse"] - d["mse"]) < 1e-8
    assert 0 < d["level_share"] < 1


def test_level_errors_cost_nothing():
    rng = np.random.default_rng(2)
    T = rng.normal(300, 50, (30, 24))
    F = T + rng.normal(0, 25, (30, 24))
    shifted = F + rng.normal(0, 500, (30, 1))  # arbitrary per-day level error
    for cap in (1.2, 1.42, np.inf):
        assert FV.value(F, T, 0.5, cap) == FV.value(shifted, T, 0.5, cap)
    assert FV.mape(shifted, T) > FV.mape(F, T)


def test_perfect_forecast_keeps_everything_and_rho_one():
    T = _signal(30).reshape(-1, 24)
    assert abs(FV.value(T, T, 0.5, 1.42) - 1) < 1e-12
    assert abs(FV.shape_corr(T, T) - 1) < 1e-12
    assert FV.concordance(T, T) == 1.0


def test_forecasters_use_only_the_past():
    c = _signal(200)
    D, F = FV.day_ahead_forecasts(c, train_days=100)
    c2 = c.copy()
    c2[150 * 24:] += 1000  # change the future after day 150
    _, F2 = FV.day_ahead_forecasts(c2, train_days=100)
    for name in FV.FORECASTERS:
        a, b = F[name][:151], F2[name][:151]  # day 150's forecast uses days <= 149
        assert np.allclose(np.nan_to_num(a), np.nan_to_num(b)), name


def test_climatology_is_the_28_day_mean():
    c = _signal(60)
    D, F = FV.day_ahead_forecasts(c, train_days=40)
    assert np.allclose(F["clim28"][40], D[12:40].mean(axis=0))
    assert np.allclose(F["persist24"][40], D[39])


def test_evaluate_rows_and_value_tracks_rho():
    rows = FV.evaluate(_signal(500), 0.5, caps=(1.42,), train_days=366)
    names = [r["forecaster"] for r in rows]
    assert names == list(FV.FORECASTERS)
    by = {r["forecaster"]: r for r in rows}
    assert by["shape"]["kept_1.42"] == by["shape_nolevel"]["kept_1.42"]
    assert by["shape_nolevel"]["mape"] > 0.9
    for r in rows:
        assert abs(r["kept_1.42"] - r["rho"]) < 0.2
