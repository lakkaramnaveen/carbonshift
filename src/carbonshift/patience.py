"""The price of patience: who bears the delay of carbon-aware shifting (F37).

Every earlier result counts what shifting saves and what capacity it needs. The
users pay in a third currency, waiting time. This module measures it, using two
exact identities on the virtual battery of F22 (backlog ``B_t`` = flexible work
that has arrived but not yet been served, at the end of hour ``t``).

1. Little's law, discrete form: under any service order, the total delay of all
   flexible work, in job-hours, is ``sum_t B_t``. So the mean delay per unit of
   flexible work is ``D = sum_t B_t / sum_t a_t``: the delay *is* the virtual
   battery's mean state of charge divided by the flexible arrival rate. It is a
   property of the power schedule alone, not of the queue discipline.

2. Abel summation: with ``B_0 = B_T = 0``, the carbon saved versus running on
   arrival is ``sum_t B_t (c_t - c_{t+1})``. Each unit of work held over the end
   of hour ``t`` earns the signal's drop from ``t`` to ``t+1``, as inventory earns
   the change in price. Hence the *price of patience*, grams saved per job-hour
   of delay, is the backlog-weighted mean hourly decline of the signal, and it
   can never exceed the steepest hourly drop.

A waiting cost ``w`` (g per kWh of work per hour of delay) adds ``w sum_t B_t`` to
the objective, which equals scheduling on the tilted signal ``c_t + w t``
(:func:`frontier`): impatience is a grid that gets dirtier by ``w`` every hour.
Work is held only across stretches where the grid falls faster than ``w``.

Sine day (closed form, daily water-filling, q = phi/(phi+h)): mean delay
``12 (1 - q)`` h and saving ``phi A sinc(pi q)``, so the price of patience is
``A sinc(pi q) / (12 (1 - q))``, between ``A/12`` (both limits) and ``A/(3 pi)``
at q = 1/2.

Half-slack law (empirical, F37): on real signals the carbon-optimal schedule (least
delay among optima) makes work wait a median s/2, whatever the cap (exact for an
exchangeable signal uncapped, where the window minimum is uniformly placed), not the
sine's 12 (1 - q). The second half of that waiting chases hour-to-hour noise and buys
only ~7% of the saving; a small waiting cost w removes it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .facility import _cumulative_bounds, _uncapped_profile


@dataclass(frozen=True)
class PatienceResult:
    saving: float        # g/kWh of mean facility load (baseline - optimised), as CappedResult
    delay_h: float       # mean delay per unit of flexible work (hours), Little's law
    backlog: np.ndarray  # B_t, end of each hour
    served: np.ndarray

    @property
    def price(self) -> float:
        """Grams saved per kWh of flexible work per hour of mean delay (g/kWh/h)."""
        return 0.0 if self.delay_h <= 0 else self.saving_per_flex / self.delay_h

    @property
    def saving_per_flex(self) -> float:
        return self.saving * len(self.served) / self.served.sum()


def backlog(arrivals: np.ndarray, served: np.ndarray) -> np.ndarray:
    """B_t = cumulative arrivals - cumulative service at the end of hour t."""
    return np.cumsum(arrivals) - np.cumsum(served)


def mean_delay(arrivals: np.ndarray, served: np.ndarray) -> float:
    """Little's law: total job-hours of waiting / total work (hours)."""
    return float(backlog(arrivals, served).sum() / np.sum(arrivals))


def fifo_delay(arrivals: np.ndarray, served: np.ndarray) -> float:
    """Independent route: track FIFO cohorts explicitly and average their waits.

    Work arriving at the start of hour t and served during hour t+k waits k hours.
    """
    arrivals = np.asarray(arrivals, float)
    left = arrivals.copy()
    total, j = 0.0, 0
    for t, y in enumerate(np.asarray(served, float)):
        while y > 1e-12:
            while j <= t and left[j] <= 1e-12:
                j += 1
            if j > t:
                if y > 1e-9:
                    raise ValueError("schedule serves work before it arrives")
                break
            take = min(y, left[j])
            total += take * (t - j)
            y -= take
            left[j] -= take
    return total / arrivals.sum()


def abel_saving(ci: np.ndarray, arrivals: np.ndarray, served: np.ndarray) -> float:
    """sum_t B_t (c_t - c_{t+1}) / L: the saving as inventory gains (g/kWh of mean load)."""
    ci = np.asarray(ci, float)
    B = backlog(arrivals, served)
    drop = ci - np.append(ci[1:], ci[-1])
    return float((B * drop).sum() / len(ci))


def descent_bound(ci: np.ndarray, arrivals: np.ndarray, served: np.ndarray) -> float:
    """Upper bound on the saving from the same backlog: only down-ramps can pay."""
    ci = np.asarray(ci, float)
    B = backlog(arrivals, served)
    drop = np.clip(ci - np.append(ci[1:], ci[-1]), 0, None)
    return float((B * drop).sum() / len(ci))


def _solve(ci, phi, cap, slack, w=0.0, min_delay=False, tol=1e-7):
    ci = np.asarray(ci, float)
    L = len(ci)
    arrivals = np.full(L, phi)
    lo, hi = _cumulative_bounds(arrivals, slack)
    if not np.isfinite(cap):
        cap = 1.0 + phi * (slack + 1)  # never binds
    room = np.full(L, cap - (1 - phi))
    carbon = ci - np.append(ci[1:], 0.0)  # objective in Y (cumulative service)
    D = sparse.diags([np.ones(L), -np.ones(L - 1)], [0, -1], format="csr")
    A_ub = sparse.vstack([D, -D], format="csr")
    b_ub = np.concatenate([room, np.zeros(L)])
    bounds = np.column_stack([lo, hi])
    # sum_t B_t = const - sum_t Y_t, so a waiting cost w subtracts w from every coefficient
    res = linprog(carbon - w, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    Y = res.x
    if min_delay:  # lexicographic: least delay among carbon-optimal schedules
        best = float(carbon @ Y)
        A2 = sparse.vstack([A_ub, sparse.csr_matrix(carbon)], format="csr")
        b2 = np.concatenate([b_ub, [best + tol * max(1.0, abs(best))]])
        res2 = linprog(-np.ones(L), A_ub=A2, b_ub=b2, bounds=bounds, method="highs")
        if res2.status == 0:
            Y = res2.x
    served = np.clip(np.diff(Y, prepend=0.0), 0, None)
    return arrivals, served


def schedule(ci: np.ndarray, phi: float, cap: float, slack: int = 24, min_delay: bool = True,
             w: float = 0.0) -> PatienceResult:
    """Carbon-optimal capped schedule (``cap`` in units of mean load; inf = uncapped).

    ``min_delay`` breaks ties by the least total waiting; ``w`` adds a waiting cost
    (g per kWh of flexible work per hour), i.e. schedules on the tilted signal c_t + w t.
    """
    ci = np.asarray(ci, float)
    if np.isinf(cap) and w == 0.0:
        # each arrival to the cheapest hour of its window; argmin takes the earliest = least delay
        arrivals = np.full(len(ci), phi)
        served = _uncapped_profile(ci, arrivals, slack)
    else:
        arrivals, served = _solve(ci, phi, cap, slack, w=w, min_delay=min_delay)
    saving = float((ci * arrivals).sum() - (ci * served).sum()) / len(ci)
    return PatienceResult(saving, mean_delay(arrivals, served), backlog(arrivals, served), served)


def frontier(ci: np.ndarray, phi: float, cap: float, slack: int = 24, ws=(0, 0.5, 1, 2, 4, 8, 16, 32)) -> list[tuple]:
    """(w, saving, delay_h) for a range of waiting costs: the carbon-delay frontier."""
    cap = cap if np.isfinite(cap) else 1.0 + phi * (slack + 1)  # never binds
    out = []
    for w in ws:
        r = schedule(ci, phi, cap, slack, min_delay=(w == 0), w=w)
        out.append((w, r.saving, r.delay_h))
    return out


def tilted_equivalence(ci: np.ndarray, phi: float, cap: float, w: float, slack: int = 24) -> tuple[float, float]:
    """Delay-cost schedule vs a carbon-only schedule on c_t + w t: their served profiles' gap."""
    a, s1 = _solve(ci, phi, cap, slack, w=w)
    t = np.arange(len(ci), dtype=float)
    _, s2 = _solve(np.asarray(ci, float) + w * t, phi, cap, slack, w=0.0)
    c = np.asarray(ci, float)
    obj = lambda s: float(c @ s) + w * backlog(a, s).sum()
    return obj(s1), obj(s2)


# ------------------------------------------------------------------ sine closed form
def sine_delay(q) -> np.ndarray:
    """Mean delay (h) of FIFO daily water-filling on a sine day, q = phi/(phi+h)."""
    return 12.0 * (1.0 - np.asarray(q, float))


def sine_price(amplitude, q) -> np.ndarray:
    """g/kWh saved per hour of mean delay on a sine day: A sinc(pi q) / (12 (1 - q))."""
    q = np.asarray(q, float)
    return amplitude * np.sinc(q) / (12.0 * (1.0 - q))


def mean_descent(ci: np.ndarray) -> float:
    """Mean positive hourly decline of the signal, (1/L) sum (c_t - c_{t+1})^+ (g/kWh per h)."""
    d = np.asarray(ci, float)[:-1] - np.asarray(ci, float)[1:]
    return float(np.clip(d, 0, None).mean())
