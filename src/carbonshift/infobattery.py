"""F63: an information battery's round-trip efficiency is its hit rate.

Every model in this repository (and in Sukprasert et al.) treats flexible work as
*deferrable*: the work is known and only its timing moves. The other way to move
work is to *advance* it speculatively: precompute results, warm caches, prefetch,
or run an 'information battery' (Switzer & Raghavan, HotCarbon'21), which spends
cheap or clean energy now on computation that is *likely* to be needed later.

Speculation is a battery whose round-trip efficiency is the hit rate p: a fraction
1 - p of the eagerly computed work is never used. It beats lazy (on-demand)
computation iff

    p > p* = k * E[c_eager] / E[c_need]

where c_eager is the intensity of the hour in which the work is precomputed,
c_need the intensity at the (random) time the result would otherwise be computed
on demand, and k the energy of an eager unit relative to a lazy one (k < 1 if
precomputation batches more efficiently). With k = 1 the threshold is the
carbon ratio of the cleanest hour to the need-weighted day, which is close to 1
on most grids.

With an uncertain *quantity* D of needed results, choosing how many to prepare is
a newsvendor problem (Arrow, Harris & Marschak 1951): each unused prepared unit
wastes k c_e, each unit short is computed lazily at c_l instead of eagerly at k c_e.
The carbon-optimal stock is the (1 - r) quantile of D, r = k c_e / c_l: with r
near 0.84 one prepares the 16th percentile of demand, not its mean.

Conventions: ``ci`` is an hourly series starting 00 UTC; ``offset`` converts UTC
to local time; days are local days. Eager work for need day d is done on day
d - 1 (prepare yesterday for today).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

T = 24
PHI0 = 1.0 / np.sqrt(2.0 * np.pi)  # standard normal density at 0


def local_days(ci: np.ndarray, offset: int = 0) -> np.ndarray:
    """(days, 24) array of local days (column h = local hour h); partial days dropped."""
    ci = np.asarray(ci, dtype=float)
    start = (-offset) % T
    n = (len(ci) - start) // T
    return ci[start:start + T * n].reshape(n, T)


def need_clock(kind: str = "uniform", peak_local: float = 15.0, amplitude: float = 0.8) -> np.ndarray:
    """Weights (mean 1) over local hours 0..23 at which results are needed.

    'uniform': needs arrive evenly; 'human': raised cosine peaking at ``peak_local``.
    """
    h = np.arange(T)
    if kind == "uniform":
        return np.ones(T)
    if kind == "human":
        return 1.0 + amplitude * np.cos(2 * np.pi * (h - peak_local) / T)
    raise ValueError(kind)


def eager_intensity(days: np.ndarray, rule: str = "oracle") -> np.ndarray:
    """Intensity paid by work precomputed on day d-1 for need day d (length days-1 or days-2).

    'oracle': the cleanest hour of day d-1 (hindsight, an upper bound on value).
    'persistence': the hour that was cleanest on day d-2, run on day d-1 (causal).
    'blind': a fixed local hour, 03:00 (the classic 'run it overnight' batch slot).
    """
    if rule == "oracle":
        return days[:-1].min(axis=1)
    if rule == "persistence":
        h = days[:-2].argmin(axis=1)
        return days[1:-1][np.arange(len(h)), h]
    if rule == "blind":
        return days[:-1, 3]
    raise ValueError(rule)


def need_intensity(days: np.ndarray, clock: np.ndarray) -> np.ndarray:
    """Need-weighted intensity of each day (the carbon of lazy, on-demand computation)."""
    w = np.asarray(clock, dtype=float)
    return days @ w / w.sum()


@dataclass
class Breakeven:
    c_eager: float      # mean intensity of the eager slot (g/kWh)
    c_need: float       # mean need-weighted intensity (g/kWh)
    ratio: float        # r = c_eager / c_need
    p_star: float       # break-even hit rate = k * r
    max_saving: float   # saving vs lazy at p = 1 (no waste): 1 - k r


def breakeven(ci: np.ndarray, offset: int = 0, clock: str | np.ndarray = "uniform", rule: str = "oracle",
              k: float = 1.0) -> Breakeven:
    """Break-even hit rate of an information battery on one zone's hourly series.

    Volumes are equal every day, so the ratio of totals is the ratio of means.
    """
    days = local_days(ci, offset)
    w = need_clock(clock) if isinstance(clock, str) else np.asarray(clock, dtype=float)
    ce = eager_intensity(days, rule)
    cn = need_intensity(days, w)[-len(ce):]
    r = float(ce.mean() / cn.mean())
    return Breakeven(float(ce.mean()), float(cn.mean()), r, k * r, 1.0 - k * r)


def speculative_change(p: float, r: float) -> float:
    """Relative emission change of precomputing everything vs lazy, at hit rate p.

    Lazy emits c_l per needed result; eager emits c_e per *prepared* result, i.e.
    c_e / p per needed one. Change = r / p - 1 (negative = saving).
    """
    return r / p - 1.0


# ---------------------------------------------------------------- newsvendor


def gamma_params(mean: float, cv: float) -> tuple[float, float]:
    """Shape and scale of a gamma demand with the given mean and CV."""
    shape = 1.0 / cv ** 2
    return shape, mean / shape


def expected_shortfall(q: float | np.ndarray, mean: float, cv: float) -> np.ndarray:
    """E[(D - q)^+] for gamma demand (closed form)."""
    a, s = gamma_params(mean, cv)
    q = np.asarray(q, dtype=float)
    return mean * stats.gamma.sf(q, a + 1, scale=s) - q * stats.gamma.sf(q, a, scale=s)


def emissions(q, r: float, mean: float, cv: float) -> np.ndarray:
    """Emissions (units of c_l * mean) of preparing q eagerly and serving the shortfall lazily."""
    return (r * np.asarray(q, dtype=float) + expected_shortfall(q, mean, cv)) / mean


def optimal_stock(r: float, mean: float, cv: float) -> float:
    """Newsvendor critical fractile: the (1 - r) quantile of demand (0 if r >= 1)."""
    if r >= 1.0:
        return 0.0
    a, s = gamma_params(mean, cv)
    return float(stats.gamma.ppf(1.0 - r, a, scale=s))


@dataclass
class Newsvendor:
    r: float
    cv: float
    q_opt_over_mean: float       # optimal stock as a share of mean demand
    saving_opt: float            # saving vs lazy at the optimal stock
    saving_at_mean: float        # saving vs lazy when preparing the mean (the intuitive rule)
    saving_perfect: float        # saving if demand were known (= 1 - r)


def newsvendor(r: float, cv: float, mean: float = 1.0) -> Newsvendor:
    if r <= 0.0:   # free eager energy: prepare everything that could be needed
        return Newsvendor(r, cv, np.inf, 1.0, float(1 - emissions(mean, r, mean, cv)), 1.0)
    q = optimal_stock(r, mean, cv)
    return Newsvendor(r, cv, q / mean, float(1 - emissions(q, r, mean, cv)),
                      float(1 - emissions(mean, r, mean, cv)), 1.0 - r)


def backfire_cv_normal(r: float) -> float:
    """Demand CV above which preparing the mean emits more than lazy (normal approximation).

    Emissions at q = mean: r + phi(0) * cv (in units of c_l * mean); backfire iff > 1.
    """
    return (1.0 - r) / PHI0


def backfire_cv(r: float, mean: float = 1.0) -> float:
    """Exact backfire CV for gamma demand (bisection on emissions(mean) = 1)."""
    if r <= 0.0:
        return np.inf
    lo, hi = 1e-4, 20.0
    if emissions(mean, r, mean, hi) <= 1.0:
        return np.inf
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if emissions(mean, r, mean, mid) > 1.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- simulation (second derivation)


def simulate_breakeven(ci: np.ndarray, offset: int, clock: np.ndarray, rule: str, n_items: int = 200,
                       seed: int = 0) -> float:
    """Monte Carlo break-even hit rate, independent of the closed form.

    Each day, n_items results are prepared in the eager slot of the previous day;
    each is needed with probability p at an hour drawn from ``clock``; needed results
    that were not prepared would be computed at the need hour. For one set of draws
    the emissions of eager and lazy are linear in p, so the break-even p is found by
    simulating needed items at p = 1 and scaling (lazy: sum of need-hour intensities
    of the needed items; eager: all prepared items at the eager intensity).
    """
    rng = np.random.default_rng(seed)
    days = local_days(ci, offset)
    ce = eager_intensity(days, rule)
    need_days = days[-len(ce):]
    w = np.asarray(clock, dtype=float) / np.sum(clock)
    hours = rng.choice(T, size=(len(ce), n_items), p=w)
    lazy = need_days[np.arange(len(ce))[:, None], hours].sum()   # per unit hit rate
    eager = (ce * n_items).sum()
    return float(eager / lazy)


def simulate_newsvendor(r: float, cv: float, qs: np.ndarray, n: int = 200_000, seed: int = 1) -> np.ndarray:
    """Monte Carlo emissions (units of c_l * mean) for each stock in ``qs`` (mean demand 1)."""
    rng = np.random.default_rng(seed)
    a, s = gamma_params(1.0, cv)
    d = rng.gamma(a, s, size=n)
    return np.array([r * q + np.maximum(d - q, 0).mean() for q in qs])
