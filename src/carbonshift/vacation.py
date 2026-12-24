"""F64: a carbon threshold is a server vacation.

A threshold rule ("run when the grid is below X g/kWh") turns the grid's dirty spells into
server vacations. A job arriving at a random hour lands in a dirty spell with probability
proportional to the spell's length (the inspection paradox), and then waits out the rest of
it. With hourly slots and a circular series of T hours whose dirty spells have lengths V_i
(hours), the exact mean wait of a unit job arriving uniformly at the start of an hour is

    E[W] = sum_i V_i (V_i + 1) / 2 / T                       (renewal identity)

i.e. it is set by the second moment of the spell lengths, not by the share of clean hours.
A clock rule with the same share q of runnable hours has one spell of 24 (1 - q) hours a day.
A deadline rule (run in the cleanest hour of the next D hours) bounds the wait at D - 1.

Everything here is on a circular hourly series, so every arrival finds a runnable hour.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def dirty_spells(runnable: np.ndarray) -> np.ndarray:
    """Lengths of the maximal runs of non-runnable hours on a circular series."""
    r = np.asarray(runnable, dtype=bool)
    if r.all():
        return np.zeros(0, dtype=int)
    if not r.any():
        raise ValueError("no runnable hour: every arrival waits forever")
    k = int(np.argmax(r))                      # rotate so the series starts at a runnable hour
    d = ~np.roll(r, -k)
    # run lengths of True in d
    edges = np.diff(np.concatenate(([0], d.astype(int), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return (ends - starts).astype(int)


def wait_times(runnable: np.ndarray) -> np.ndarray:
    """Direct count: hours from each arrival hour to the next runnable hour (0 if runnable)."""
    r = np.asarray(runnable, dtype=bool)
    if not r.any():
        raise ValueError("no runnable hour")
    T = r.size
    w = np.empty(T, dtype=int)
    # scan backwards twice around the circle
    nxt = None
    for t in range(2 * T - 1, -1, -1):
        i = t % T
        if r[i]:
            nxt = t
        if t < T:
            w[i] = nxt - t
    return w


def mean_wait_renewal(spells: np.ndarray, T: int) -> float:
    """Renewal identity: E[W] = sum V(V+1)/2 / T."""
    v = np.asarray(spells, dtype=float)
    return float(np.sum(v * (v + 1.0) / 2.0) / T)


def clock_mean_wait(q: float, period: int = 24) -> float:
    """Mean wait of a clock rule with k = round(q * period) runnable hours in one block a day."""
    k = int(round(q * period))
    v = period - k
    return v * (v + 1.0) / 2.0 / period


def tail_share(spells: np.ndarray, frac: float = 0.05) -> float:
    """Share of all waiting caused by the longest `frac` of dirty spells."""
    v = np.sort(np.asarray(spells, dtype=float))[::-1]
    if v.size == 0:
        return 0.0
    n = max(1, int(np.ceil(frac * v.size)))
    cost = v * (v + 1.0) / 2.0
    return float(cost[:n].sum() / cost.sum())


@dataclass
class PolicyResult:
    mean_wait: float
    p99_wait: float
    max_wait: float
    c_run: float          # mean carbon of the hour each job runs in
    saving: float         # 1 - c_run / mean(c): saving vs running on arrival


def _summarise(ci: np.ndarray, run_at: np.ndarray, waits: np.ndarray) -> PolicyResult:
    c_run = float(np.mean(ci[run_at % ci.size]))
    return PolicyResult(float(np.mean(waits)), float(np.percentile(waits, 99)), float(np.max(waits)),
                        c_run, 1.0 - c_run / float(np.mean(ci)))


def threshold_runnable(ci: np.ndarray, q: float) -> np.ndarray:
    """Runnable hours of an absolute threshold at the q-quantile of the year's signal."""
    return np.asarray(ci) <= np.quantile(ci, q)


def clock_runnable(ci: np.ndarray, q: float, period: int = 24) -> np.ndarray:
    """Runnable hours of a clock rule: the round(q*24) hours of day cleanest on average."""
    ci = np.asarray(ci, dtype=float)
    T = ci.size - ci.size % period
    prof = ci[:T].reshape(-1, period).mean(axis=0)
    k = max(1, int(round(q * period)))
    hours = np.argsort(prof)[:k]
    return np.isin(np.arange(ci.size) % period, hours)


def rule_policy(ci: np.ndarray, runnable: np.ndarray, timeout: int | None = None) -> PolicyResult:
    """Run at the next runnable hour; with a timeout, run at arrival + timeout at the latest."""
    w = wait_times(runnable)
    if timeout is not None:
        w = np.minimum(w, timeout)
    t = np.arange(ci.size)
    return _summarise(np.asarray(ci, dtype=float), t + w, w)


def deadline_policy(ci: np.ndarray, D: int) -> PolicyResult:
    """Each job runs in the cleanest hour of [t, t + D - 1] (circular), the earliest on ties."""
    ci = np.asarray(ci, dtype=float)
    T = ci.size
    ext = np.concatenate([ci, ci[: D - 1]]) if D > 1 else ci
    win = np.lib.stride_tricks.sliding_window_view(ext, D)[:T]
    w = np.argmin(win, axis=1)
    return _summarise(ci, np.arange(T) + w, w)


def deadline_curve(ci: np.ndarray, Ds) -> tuple[np.ndarray, np.ndarray]:
    """Mean wait and saving of the deadline rule for each window D."""
    res = [deadline_policy(ci, int(D)) for D in Ds]
    return np.array([r.mean_wait for r in res]), np.array([r.saving for r in res])


def saving_at_wait(waits: np.ndarray, savings: np.ndarray, w: float) -> float:
    """Deadline saving at a given mean wait (linear interpolation on the monotone hull)."""
    order = np.argsort(waits)
    ws, ss = waits[order], np.maximum.accumulate(savings[order])
    return float(np.interp(w, ws, ss))


def rolling_threshold_runnable(ci: np.ndarray, q: float, window: int = 168) -> np.ndarray:
    """Causal adaptive threshold: runnable if c_t is at or below the q-quantile of the
    previous `window` hours (the first window uses its own quantile)."""
    ci = np.asarray(ci, dtype=float)
    T = ci.size
    thr = np.empty(T)
    thr[:window] = np.quantile(ci[:window], q)
    win = np.lib.stride_tricks.sliding_window_view(ci, window)[: T - window]
    thr[window:] = np.quantile(win, q, axis=1)
    r = ci <= thr
    if not r.any():
        raise ValueError("no runnable hour")
    return r


def persistence_forecast_index(T: int, D: int) -> np.ndarray:
    """Index matrix (T x D): the forecast issued at t for hour t + k is yesterday's value at
    the same hour of day, c[t + (k mod 24) - 24] (circular)."""
    t = np.arange(T)[:, None]
    k = np.arange(D)[None, :]
    return (t + (k % 24) - 24) % T


def deadline_policy_forecast(ci: np.ndarray, D: int) -> PolicyResult:
    """Causal deadline rule: pick the hour of [t, t + D - 1] with the lowest persistence
    forecast (earliest on ties), pay the realised carbon of that hour."""
    ci = np.asarray(ci, dtype=float)
    T = ci.size
    f = ci[persistence_forecast_index(T, D)]
    w = np.argmin(f, axis=1)
    return _summarise(ci, np.arange(T) + w, w)


def continuous_mean_wait_mc(runnable: np.ndarray, n: int = 200_000, seed: int = 0) -> float:
    """Monte Carlo: arrivals at uniform real times; a job waits until the start of the next
    runnable hour (0 if it arrives inside a runnable hour). Closed form: sum V^2 / 2 / T."""
    r = np.asarray(runnable, dtype=bool)
    T = r.size
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, T, n)
    h = np.floor(x).astype(int)
    w_next = wait_times(np.roll(r, -1))       # hours from h+1 to the next runnable hour
    wait = np.where(r[h], 0.0, (h + 1 - x) + w_next[h])
    return float(wait.mean())


def continuous_mean_wait(spells: np.ndarray, T: int) -> float:
    v = np.asarray(spells, dtype=float)
    return float(np.sum(v * v) / 2.0 / T)
