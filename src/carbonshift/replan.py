"""Nervous schedulers: re-planning on forecast revisions moves energy at first order and saves at second order (F47).

A carbon-aware scheduler that re-optimises whenever its carbon forecast is revised
(model-predictive control, "use the freshest signal") is the textbook design. Each
re-plan moves flexible energy between hours relative to the plan it replaces, and,
for a large load that buys or commits its consumption day-ahead, relative to the
day-ahead commitment the grid planned around. This module asks what that movement
buys.

Re-planning yield bound (exact). Let plan ``x_f`` be optimal for forecast ``f`` over a
feasible set X (any linear constraints: cap, deadline, work), and let the revised
forecast be ``g``. The re-plan ``x_g`` gains, as measured by ``g``,

    g.x_f - g.x_g = (g - f).(x_f - x_g) + f.(x_f - x_g)
                 <= (g - f).(x_f - x_g)                       (x_f optimal under f)
                 <= ||g - f||_inf * ||x_f - x_g||_1.

So a re-plan can never gain more per kWh it moves (||x_f - x_g||_1 / 2 kWh moved)
than twice the largest forecast revision. Hourly revisions are a few g/kWh; the
day-ahead plan itself moves energy at a yield set by the day's swing (tens to
hundreds of g/kWh). If ``g`` is the conditional expectation of the truth, the
expected *true* gain equals the expected ``g`` gain, so the bound holds in
expectation for realised carbon too.

Envelope corollary. For a revision of size delta, only hours within delta of the
water level can swap, so the moved energy is O(delta) (whole hour-blocks flip, an LP
is bang-bang) while the gain is O(delta^2): the yield of re-planning goes to zero
as forecasts improve smoothly. This is MRP "nervousness" (Steele 1975) and the
reason manufacturing planners freeze a horizon ("time fence"); a deadband rule
(adopt a re-plan only when its forecast gain per kWh moved exceeds theta) is the
carbon-aware time fence.

Setup. Daily blocks (UTC day), flexible share phi of a flat load, cap 1 + h, the
day's flexible work 24 phi must run inside the day. Forecaster: a 28-day
hour-of-day clock plus a damped anomaly, f(t | s) = m(t) + a_L (c(s) - m(s)),
L = t - s, with a_L fitted per zone on the training year (least squares of the
anomaly at lead L on the anomaly now). The day-ahead plan is issued with data to
the end of the previous day; the model-predictive scheduler re-plans every hour
with data to the previous hour and executes the current hour.
"""

from __future__ import annotations

import numpy as np

MAX_LEAD = 48


def _days(ci: np.ndarray) -> np.ndarray:
    ci = np.asarray(ci, dtype=float)
    return ci[: len(ci) // 24 * 24].reshape(-1, 24)


def clock(ci: np.ndarray, window: int = 28) -> np.ndarray:
    """Hour-of-day mean of the previous ``window`` days (NaN for the first days), flattened."""
    D = _days(ci)
    n = len(D)
    cs = np.concatenate([np.zeros((1, 24)), np.cumsum(D, axis=0)])
    m = np.full_like(D, np.nan)
    m[window:] = (cs[window:n] - cs[: n - window]) / window
    return m.ravel()


def fit_decay(ci: np.ndarray, m: np.ndarray, train_hours: int, max_lead: int = MAX_LEAD) -> np.ndarray:
    """a_L, L = 0..max_lead: least-squares slope of the anomaly at lead L on the anomaly now (a_0 = 1)."""
    r = np.asarray(ci, float)[: len(m)] - m
    a = np.ones(max_lead + 1)
    for L in range(1, max_lead + 1):
        x, y = r[: train_hours - L], r[L:train_hours]
        ok = ~(np.isnan(x) | np.isnan(y))
        den = float((x[ok] ** 2).sum())
        a[L] = float((x[ok] * y[ok]).sum() / den) if den > 0 else 0.0
    return a


def forecast(ci: np.ndarray, m: np.ndarray, a: np.ndarray, s: int, hours: np.ndarray) -> np.ndarray:
    """f(t | s) for t in ``hours`` (all > s): clock plus the damped anomaly observed at hour s."""
    c = np.asarray(ci, float)
    anom = c[s] - m[s]
    lead = np.clip(hours - s, 0, len(a) - 1)
    return m[hours] + a[lead] * anom


def fill(f: np.ndarray, work: float, rate: float) -> np.ndarray:
    """Water-fill ``work`` into the cheapest hours of ``f`` at ``rate`` per hour (stable ties)."""
    f = np.asarray(f, float)
    x = np.zeros_like(f)
    if work <= 1e-12:
        return x
    order = np.argsort(f, kind="stable")
    k = work / rate
    kf = int(np.floor(k + 1e-12))
    if kf > len(f) or (kf == len(f) and k - kf > 1e-9):
        raise ValueError("infeasible: remaining work exceeds the remaining capacity")
    x[order[:kf]] = rate
    if kf < len(f) and k - kf > 1e-12:
        x[order[kf]] = (k - kf) * rate
    return x


def run_day(c: np.ndarray, fc: np.ndarray, phi: float, cap: float, theta=None) -> dict:
    """One day of re-planning.

    ``c``: true intensity (24,). ``fc``: (25, 24) forecasts; row 0 is the day-ahead
    forecast, row k (k >= 1) the forecast available at the start of hour k (data to
    hour k - 1); only entries for hours >= k are used. ``theta``: None = no
    re-planning (day-ahead plan executed as is); a number = deadband in g/kWh
    (0 = model-predictive control: adopt every re-plan with positive forecast gain).
    Returns the executed schedule, the day-ahead plan and bookkeeping for the bound.
    """
    rate = phi + (cap - 1.0)
    work = 24.0 * phi
    plan = fill(fc[0], work, rate)
    da = plan.copy()
    x = np.zeros(24)
    done = 0.0
    churn = 0.0
    bound_slack = np.inf  # min over re-plans of (bound - forecast gain); >= 0 by the theorem
    prev_f = fc[0].copy()
    for k in range(24):
        if theta is not None and k >= 1:
            g = fc[k][k:]
            cur = plan[k:]
            new = fill(g, work - done, rate)
            moved = float(np.abs(new - cur).sum())
            if moved > 1e-9:
                gain = float(g @ cur - g @ new)
                # the plan we hold was optimal under the forecast it was made with (prev_f)
                rev = float(np.max(np.abs(g - prev_f[k:])))
                bound_slack = min(bound_slack, rev * moved - gain + 1e-9 * max(1.0, abs(gain)))
                if gain > theta * moved / 2.0:
                    plan[k:] = new
                    churn += moved / 2.0
                    prev_f = fc[k].copy()
        x[k] = plan[k]
        done += plan[k]
    return {"x": x, "da": da, "churn": churn, "bound_slack": bound_slack}


def zone_forecasts(ci: np.ndarray, train_days: int, max_lead: int = MAX_LEAD,
                   nowcast: int = 0, anchored: bool = False, clock_only: bool = False):
    """Clock, fitted decay and a function returning the (25, 24) forecast stack for day d.

    Row 0 is the day-ahead forecast (data to the end of the previous day). Row k >= 1
    is what the scheduler sees at the start of hour k:

    * ``nowcast = 0``: the model issued with data to hour k - 1 (a consistent forecast);
    * ``nowcast = H > 0, anchored = False`` (*splice*): the truth for hours k .. k+H-1
      (a perfect real-time reading / nowcast) and, beyond, the model issued at k - 1:
      the common "compare the measured intensity now with the forecast for later" rule;
    * ``nowcast = H > 0, anchored = True``: the same truth, and the model for later
      hours re-issued from the last observed hour k + H - 1 (forecast anchored to the
      reading, so present and future share one level).

    ``clock_only``: a_L = 0 for L >= 1 (the 28-day clock, larger level error).
    """
    c = np.asarray(ci, float)
    c = c[: len(c) // 24 * 24]
    m = clock(c)
    a = fit_decay(c, m, train_days * 24, max_lead)
    if clock_only:
        a = np.zeros_like(a)
        a[0] = 1.0

    def stack(d: int) -> np.ndarray:
        t0 = 24 * d
        hours = np.arange(t0, t0 + 24)
        fc = np.empty((25, 24))
        fc[0] = forecast(c, m, a, t0 - 1, hours)
        for k in range(1, 25):
            if nowcast > 0 and k < 24:
                hi = min(24, k + nowcast)
                s = t0 + hi - 1 if anchored else t0 + k - 1
                fc[k] = forecast(c, m, a, s, hours)
                fc[k, k:hi] = c[t0 + k: t0 + hi]
            else:
                fc[k] = forecast(c, m, a, t0 + k - 1, hours)
        return fc

    return c, m, a, stack


def evaluate(ci: np.ndarray, phi: float = 0.5, cap: float = 1.42, train_days: int = 366,
             thetas=(0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0), nowcast: int = 0,
             anchored: bool = False, clock_only: bool = False) -> dict:
    """Saving kept, deviation from the day-ahead commitment and churn for each policy.

    Units: savings in g per kW of mean load summed over the scored days; energy in
    kWh per kW of mean load. ``dev`` is the energy executed in a different hour than
    committed day-ahead (half the L1 distance), ``yield`` is the re-planning gain over
    the day-ahead plan per kWh deviated (g/kWh).
    """
    c, m, a, stack = zone_forecasts(ci, train_days, nowcast=nowcast, anchored=anchored,
                                       clock_only=clock_only)
    n = len(c) // 24
    days = [d for d in range(max(train_days, 29), n)]
    rate = phi + (cap - 1.0)
    res = {"perfect": 0.0, "da": 0.0, "work": 0.0, "da_moved": 0.0}
    pol = {th: {"saving": 0.0, "dev": 0.0, "churn": 0.0, "bound_slack": np.inf} for th in thetas}
    revs = []
    for d in days:
        cd = c[24 * d: 24 * d + 24]
        fc = stack(d)
        base = float(cd.sum() * phi)
        best = fill(cd, 24 * phi, rate)
        res["perfect"] += base - float(cd @ best)
        r0 = run_day(cd, fc, phi, cap, None)
        res["da"] += base - float(cd @ r0["x"])
        res["work"] += 24 * phi
        res["da_moved"] += float(np.abs(r0["da"] - phi).sum()) / 2.0
        revs.append(_hourly_revisions(fc))
        for th in thetas:
            r = run_day(cd, fc, phi, cap, th)
            p = pol[th]
            p["saving"] += base - float(cd @ r["x"])
            p["dev"] += float(np.abs(r["x"] - r0["da"]).sum()) / 2.0
            p["churn"] += r["churn"]
            p["bound_slack"] = min(p["bound_slack"], r["bound_slack"])
    rv = np.concatenate(revs)
    out = {"perfect": res["perfect"], "da": res["da"], "work": res["work"],
           "kept_da": res["da"] / res["perfect"] if res["perfect"] > 0 else np.nan,
           "da_yield": res["da"] / res["da_moved"] if res["da_moved"] > 0 else np.nan,
           "rev_mean": float(np.mean(rv)), "rev_p95": float(np.quantile(rv, 0.95)),
           "decay_a1": float(a[1]), "decay_a24": float(a[24]), "days": len(days), "policies": {}}
    for th, p in pol.items():
        gain = p["saving"] - res["da"]
        out["policies"][th] = {
            "kept": p["saving"] / res["perfect"] if res["perfect"] > 0 else np.nan,
            "dev_share": p["dev"] / res["work"],
            "churn_share": p["churn"] / res["work"],
            "yield": gain / p["dev"] if p["dev"] > 1e-9 else np.nan,
            "gain_share": gain / res["perfect"] if res["perfect"] > 0 else np.nan,
            "bound_slack": p["bound_slack"],
        }
    return out


def _hourly_revisions(fc: np.ndarray) -> np.ndarray:
    """|f(t | k) - f(t | k - 1)| for every hour t >= k, k = 1..23 (one hourly update)."""
    out = []
    for k in range(1, 24):
        out.append(np.abs(fc[k + 1][k + 1:] - fc[k][k + 1:]))
    return np.concatenate(out) if out else np.zeros(0)


def envelope(ci: np.ndarray, phi: float, cap: float, deltas, rng: np.random.Generator, reps: int = 1) -> list[dict]:
    """Second-order gain, first-order movement: perturb the truth by delta * N(0, 1) per hour.

    For each day, plan on the perturbed signal ``f = c + delta e`` and re-plan on the
    truth. Returns the mean gain (g per kW-day) and the mean moved energy (kWh per kW-day).
    """
    D = _days(ci)
    rate = phi + (cap - 1.0)
    rows = []
    for delta in deltas:
        gains, moves = [], []
        for _ in range(reps):
            E = rng.standard_normal(D.shape)
            for c, e in zip(D, E):
                xt = fill(c, 24 * phi, rate)
                xf = fill(c + delta * e, 24 * phi, rate)
                gains.append(float(c @ xf - c @ xt))
                moves.append(float(np.abs(xf - xt).sum()) / 2.0)
        rows.append({"delta": float(delta), "gain": float(np.mean(gains)), "moved": float(np.mean(moves))})
    return rows
