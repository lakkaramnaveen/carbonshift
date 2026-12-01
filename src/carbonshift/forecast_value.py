"""Forecast quality is not forecast value: the level/shape split of day-ahead carbon forecasts (F39).

Carbon-intensity forecasters (CarbonCast, EnsembleCI, provider APIs) are scored by
MAPE or RMSE. A carbon-aware scheduler with a day of slack does not use the
forecast's grams; it uses the forecast's within-day *shape*.

Level/shape decomposition. Write a day-ahead forecast error e_t = f_t - c_t on day d
as a daily level error ebar_d (the day mean of e) plus a shape error e_t - ebar_d.
Because the two parts are orthogonal within each day,

    MSE = mean_d(ebar_d^2) + mean_t((e_t - ebar_d)^2)       (exact; Pythagoras per day).

Level invariance (F15 lemma, F38 ordinal invariance): any schedule whose decisions
are taken inside a day (daily blocks, any power cap) depends on the forecast only
through the order of its hours within the day, which a per-day constant cannot
change. The level part of the error therefore costs *nothing*, however large; a
forecast with no level at all (MAPE near 100%) schedules exactly as well as the
same forecast with a perfect level.

Value law (F36, applied to forecasts). With the water-filling schedule the share of
the perfect-forecast saving that a forecast keeps is close to rho, the correlation
of the forecast's and the truth's within-day deviations, i.e. a correlation of
*shapes*, not an error of levels. Forecast value is a property of the shape error
relative to the day's swing, not of the error relative to the level, which is what
MAPE measures.

This is Murphy's (1993) distinction between forecast *quality* (agreement with the
outcome) and *value* (the benefit to a decision maker), and the
predict-then-optimise argument of decision-focused learning (Elmachtoub & Grigas
2022), made exact for carbon-aware shifting.

Forecasters (issued at 00:00 UTC for the 24 hours of the day, using data up to the
end of the previous day):

* ``persist24``: yesterday, same hour;
* ``persist168``: one week ago, same hour;
* ``clim28``: mean of the same hour over the previous 28 days (a clock);
* ``ridge``: least squares of today's value on yesterday's value, last week's, the
  28-day climatology and yesterday's last hour, with an hour-of-day intercept;
  trained on the first year (MSE objective: the "accurate" forecaster);
* ``shape``: least squares of today's *within-day deviations* on the deviations of
  the three simple forecasts (a decision-focused objective), plus yesterday's mean
  as its level;
* ``shape_nolevel``: the same shape with level zero (MAPE about 100%).
"""

from __future__ import annotations

import numpy as np

from .provenance import saving_of, waterfill_schedule

FORECASTERS = ("persist24", "persist168", "clim28", "ridge", "shape", "shape_nolevel")


def _days(ci: np.ndarray) -> np.ndarray:
    ci = np.asarray(ci, dtype=float)
    return ci[: len(ci) // 24 * 24].reshape(-1, 24)


def _dm(a: np.ndarray) -> np.ndarray:
    return a - a.mean(axis=1, keepdims=True)


def _lstsq(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def day_ahead_forecasts(ci: np.ndarray, train_days: int = 366) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Truth as (days, 24) and each forecaster's (days, 24) forecast (NaN where it has no history).

    Fitted forecasters use only days ``< train_days`` for training; evaluate them on later days.
    """
    D = _days(ci)
    n = len(D)
    F: dict[str, np.ndarray] = {}
    p24 = np.full_like(D, np.nan)
    p24[1:] = D[:-1]
    p168 = np.full_like(D, np.nan)
    p168[7:] = D[:-7]
    clim = np.full_like(D, np.nan)
    cs = np.concatenate([np.zeros((1, 24)), np.cumsum(D, axis=0)])
    clim[28:] = (cs[28:n] - cs[: n - 28]) / 28.0
    F["persist24"], F["persist168"], F["clim28"] = p24, p168, clim

    last = np.full(n, np.nan)
    last[1:] = D[:-1, 23]
    X = np.stack([p24, p168, clim, np.repeat(last[:, None], 24, axis=1)], axis=-1)
    X = np.concatenate([X, np.broadcast_to(np.eye(24), (n, 24, 24))], axis=-1)
    ok = ~np.isnan(X).any(axis=-1)
    tr = ok.copy()
    tr[train_days:] = False
    ridge = np.full_like(D, np.nan)
    if tr.any():
        w = _lstsq(X[tr], D[tr])
        ridge[ok] = X[ok] @ w
    F["ridge"] = ridge

    Xs = np.stack([_dm(p24), _dm(p168), _dm(clim)], axis=-1)
    oks = ~np.isnan(Xs).any(axis=-1)
    trs = oks.copy()
    trs[train_days:] = False
    shape = np.full_like(D, np.nan)
    if trs.any():
        ws = _lstsq(Xs[trs], _dm(D)[trs])
        shape[oks] = Xs[oks] @ ws
    F["shape_nolevel"] = shape
    F["shape"] = shape + p24.mean(axis=1, keepdims=True)  # NaN on day 0, as persist24
    return D, F


def decompose(forecast: np.ndarray, truth: np.ndarray) -> dict:
    """Exact split of the squared error into the daily level and the within-day shape."""
    e = np.asarray(forecast, float) - np.asarray(truth, float)
    lvl = e.mean(axis=1, keepdims=True)
    mse = float((e ** 2).mean())
    level = float((lvl ** 2).mean())
    shape = float(((e - lvl) ** 2).mean())
    return {"mse": mse, "level_mse": level, "shape_mse": shape,
            "level_share": level / mse if mse > 0 else np.nan}


def mape(forecast: np.ndarray, truth: np.ndarray, floor: float = 1.0) -> float:
    t = np.asarray(truth, float)
    return float(np.mean(np.abs(np.asarray(forecast, float) - t) / np.maximum(np.abs(t), floor)))


def shape_corr(forecast: np.ndarray, truth: np.ndarray) -> float:
    """rho: correlation of the within-day deviations (the decision-relevant part)."""
    a, b = _dm(np.asarray(forecast, float)).ravel(), _dm(np.asarray(truth, float)).ravel()
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def concordance(forecast: np.ndarray, truth: np.ndarray) -> float:
    """Share of within-day hour pairs ordered the same way (ties in the truth skipped)."""
    f, t = np.asarray(forecast, float), np.asarray(truth, float)
    i, j = np.triu_indices(24, 1)
    dt = t[:, i] - t[:, j]
    df = f[:, i] - f[:, j]
    m = dt != 0
    return float(np.mean((np.sign(df) == np.sign(dt))[m])) if m.any() else float("nan")


def value(forecast: np.ndarray, truth: np.ndarray, phi: float, cap) -> float:
    """Share of the perfect-forecast saving kept by scheduling each day on the forecast."""
    t = np.asarray(truth, float).ravel()
    best = saving_of(t, waterfill_schedule(t, phi, cap), phi)
    if best <= 1e-12:
        return float("nan")
    got = saving_of(t, waterfill_schedule(np.asarray(forecast, float).ravel(), phi, cap), phi)
    return got / best


def evaluate(ci: np.ndarray, phi: float = 0.5, caps=(1.42, np.inf), train_days: int = 366) -> list[dict]:
    """Quality and value of every forecaster on the days after ``train_days``."""
    D, F = day_ahead_forecasts(ci, train_days)
    T = D[train_days:]
    rows = []
    for name in FORECASTERS:
        f = F[name][train_days:]
        ok = ~np.isnan(f).any(axis=1)
        if not ok.all():
            f, Tk = f[ok], T[ok]
        else:
            Tk = T
        d = decompose(f, Tk)
        row = {"forecaster": name, "mape": mape(f, Tk), "rmse": d["mse"] ** 0.5, **d,
               "rho": shape_corr(f, Tk), "concordance": concordance(f, Tk),
               "swing_sd": float(_dm(Tk).std())}
        for cap in caps:
            row[f"kept_{'inf' if np.isinf(cap) else f'{cap:.2f}'}"] = value(f, Tk, phi, cap)
        rows.append(row)
    return rows
