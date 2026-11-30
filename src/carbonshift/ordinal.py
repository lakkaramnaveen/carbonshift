"""The carbon signal is an ordering: how many bits does a carbon-aware scheduler need? (F38)

Ordinal invariance theorem. Serve flexible arrivals a_i within their slack windows
under hourly room r_t (the facility cap minus the inflexible load). The set of
achievable hourly service vectors x with sum(x) = sum(a) is the base polytope of a
polymatroid (the rank function f(T) = the most work that can be served in the hour
set T is the max-flow of a bipartite transportation network, which is submodular;
Rado / McDiarmid). Minimising a linear cost sum_t c_t x_t over a polymatroid base is
solved by Edmonds' greedy algorithm: visit hours in increasing c and give each the
largest increment f(T_k) - f(T_{k-1}). The optimum therefore depends on the signal
only through the *order* of the hours. Any strictly increasing transform of c
(affine as in F15, but also log, rank, a per-provider calibration) leaves the
carbon-optimal schedule unchanged, for any slack and any cap. The grams in a
signal matter only for the claim (how much was saved), never for the decision.

Consequence: a public carbon signal can be compressed to a few bits per hour
without changing decisions, *if* the bits code the order that matters. This
module compares three b-bit codes with 2^b equal-count levels:

* ``dayrank``: the hour's rank within its (UTC) day; a "traffic light" relative to
  the day.
* ``trailing``: the hour's percentile among the previous 30 days (as relative
  indices that are rescaled to a trailing month do).
* ``absolute``: fixed gram thresholds (the zone-year's own quantiles), as index
  bands with fixed g/kWh cut-offs do.
* ``minmax14``: the hour's position between the min and max of the previous two
  weeks (a relative 0-100 index of the kind some signal providers publish).
* ``window``: the hour's percentile within the centred window of +-24 h, i.e.
  among exactly the hours it can compete with under a 24 h slack.

Ties inside a level are broken at random (``tiebreak='random'``) or by serving
earliest (``'earliest'``, the least-delay rule of F37). The coded schedule is
scored on the true signal.

Closed form (daily blocks, equal-count day-rank levels of m = 24 / 2^b hours,
random tie-break). The water-filling schedule serves the k = 24 phi / (phi + h)
cleanest hours at rate phi + h. With the code it fills every level wholly below
the k-th rank, then spends the remaining work u in the boundary level at the
level's *mean* instead of its u/(phi+h) cleanest hours. The expected loss per day
is u (mean of level - mean of its cleanest u/(phi+h) hours) (``expected_loss_dayrank``),
an exact expectation that needs no optimiser. If the signal is locally linear in
rank with slope g per rank-hour, the loss is (phi + h) g j (m - j) / 2 for
j = u/(phi + h) hours, so its average over the boundary position is
(phi + h) g m^2 / 12: quantisation loss falls as m^2, i.e. as 4^-b. Uncapped, the work
goes to the single cleanest hour of each window, an extreme rather than an interior
boundary, and a tie costs the band's mean minus its minimum, proportional to m: the
loss only halves per bit (2^-b).
"""

from __future__ import annotations

import numpy as np

from .facility import capped_shift

TRAILING_HOURS = 30 * 24


def _days(ci: np.ndarray) -> np.ndarray:
    ci = np.asarray(ci, dtype=float)
    return ci[: len(ci) // 24 * 24].reshape(-1, 24)


def code_dayrank(ci: np.ndarray, bits: int) -> np.ndarray:
    """Level 0..2^b-1 of each hour by its rank within its 24 h block (0 = cleanest)."""
    ci = np.asarray(ci, dtype=float)
    n = len(ci) // 24 * 24
    days = ci[:n].reshape(-1, 24)
    rank = np.argsort(np.argsort(days, axis=1, kind="stable"), axis=1, kind="stable")
    lev = (rank * (2 ** bits)) // 24
    out = np.empty(len(ci), dtype=float)
    out[:n] = lev.ravel()
    if n < len(ci):  # trailing partial day: rank within it
        tail = ci[n:]
        r = np.argsort(np.argsort(tail, kind="stable"), kind="stable")
        out[n:] = (r * (2 ** bits)) // len(tail)
    return out


def code_absolute(ci: np.ndarray, bits: int) -> np.ndarray:
    """Fixed gram thresholds: equal-count bands of the whole series."""
    ci = np.asarray(ci, dtype=float)
    edges = np.quantile(ci, np.arange(1, 2 ** bits) / 2 ** bits)
    return np.searchsorted(edges, ci, side="right").astype(float)


def code_trailing(ci: np.ndarray, bits: int, window: int = TRAILING_HOURS) -> np.ndarray:
    """Percentile of each hour among the previous ``window`` hours (itself included)."""
    ci = np.asarray(ci, dtype=float)
    L = len(ci)
    pct = np.empty(L)
    for t in range(L):
        past = ci[max(0, t - window + 1): t + 1]
        pct[t] = (np.sum(past < ci[t]) + 0.5 * (np.sum(past == ci[t]) - 1)) / max(len(past) - 1, 1)
    return np.minimum(np.floor(pct * 2 ** bits), 2 ** bits - 1)


def code_window(ci: np.ndarray, bits: int, half: int = 24) -> np.ndarray:
    """Percentile of each hour within the centred window of 2*half + 1 hours (the slack reach)."""
    from numpy.lib.stride_tricks import sliding_window_view

    ci = np.asarray(ci, dtype=float)
    pad = np.concatenate([np.full(half, np.nan), ci, np.full(half, np.nan)])
    W = sliding_window_view(pad, 2 * half + 1)
    valid = ~np.isnan(W)
    below = np.nansum(W < ci[:, None], axis=1) + 0.5 * (np.sum(W == ci[:, None], axis=1) - 1)
    pct = below / np.maximum(valid.sum(axis=1) - 1, 1)
    return np.minimum(np.floor(pct * 2 ** bits), 2 ** bits - 1)


def code_dayrank_full(ci: np.ndarray, bits: int = 0) -> np.ndarray:
    """The exact within-day rank (24 levels, log2 24 = 4.58 bits); ``bits`` is ignored."""
    ci = np.asarray(ci, dtype=float)
    n = len(ci) // 24 * 24
    days = ci[:n].reshape(-1, 24)
    out = np.argsort(np.argsort(days, axis=1, kind="stable"), axis=1, kind="stable").astype(float).ravel()
    return np.concatenate([out, np.zeros(len(ci) - n)])


def code_trailing_minmax(ci: np.ndarray, bits: int, window: int = 14 * 24) -> np.ndarray:
    """Position of each hour between the min and max of the previous ``window`` hours, in
    2^b equal-width levels (a relative 0-100 index over a trailing two weeks)."""
    from numpy.lib.stride_tricks import sliding_window_view

    ci = np.asarray(ci, dtype=float)
    pad = np.concatenate([np.full(window - 1, np.nan), ci])
    W = sliding_window_view(pad, window)
    lo, hi = np.nanmin(W, axis=1), np.nanmax(W, axis=1)
    pos = np.where(hi > lo, (ci - lo) / np.where(hi > lo, hi - lo, 1.0), 0.5)
    return np.minimum(np.floor(pos * 2 ** bits), 2 ** bits - 1)


CODES = {"dayrank": code_dayrank, "minmax14": code_trailing_minmax, "trailing": code_trailing, "absolute": code_absolute,
         "window": code_window}


def tiebroken(levels: np.ndarray, tiebreak: str = "random", seed: int = 0) -> np.ndarray:
    """A strict cost that keeps the level order and breaks ties inside a level."""
    levels = np.asarray(levels, dtype=float)
    L = len(levels)
    if tiebreak == "random":
        key = np.random.default_rng(seed).permutation(L) / L
    elif tiebreak == "earliest":
        key = np.arange(L) / L
    else:
        raise ValueError(tiebreak)
    return levels + 0.5 * key  # levels are integers, so 0.5 * key never reorders levels


def saving_of_cost(ci: np.ndarray, cost: np.ndarray, phi: float, cap, slack: int = 24) -> float:
    """Saving (g/kWh of mean load) on the true signal ``ci`` of the schedule optimal for ``cost``."""
    ci = np.asarray(ci, dtype=float)
    served = capped_shift(np.asarray(cost, dtype=float), phi, cap, slack).served
    return float(phi * ci.mean() - (ci * served).mean())


def kept(ci: np.ndarray, cost: np.ndarray, phi: float, cap, slack: int = 24) -> float:
    """Share of the true optimum's saving kept by scheduling on ``cost``."""
    best = saving_of_cost(ci, ci, phi, cap, slack)
    return saving_of_cost(ci, cost, phi, cap, slack) / best


# --------------------------------------------------------------------------- closed form
def expected_loss_dayrank(ci: np.ndarray, phi: float, cap, bits: int) -> tuple[float, float]:
    """Daily-block water-filling with a b-bit day-rank code and random tie-break.

    Returns (expected saving, optimal saving), per hour of mean load, computed
    without an optimiser: whole levels below the k-th rank are filled; the boundary
    level receives the remaining work at the level's mean.
    """
    days = np.sort(_days(ci), axis=1)
    n = days.shape[0]
    total = 24.0 * phi
    rate = total if np.isinf(cap) else phi + (cap - 1.0)
    k = total / rate
    m = 24 // (2 ** bits)
    if 24 % (2 ** bits):
        raise ValueError("bits must divide the day evenly (b <= 3)")
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(days, axis=1)], axis=1)

    def cost_best(hours: float) -> np.ndarray:  # rate * (sum of the `hours` cleanest values)
        f = int(np.floor(hours + 1e-12))
        part = hours - f
        tail = days[:, f] * part if f < 24 else 0.0
        return rate * (cum[:, f] + tail)

    opt = cost_best(k)
    lo = int(np.floor(k / m + 1e-12)) * m  # first hour of the boundary level
    full = rate * cum[:, lo]
    if lo < 24:
        lvl_mean = days[:, lo: lo + m].mean(axis=1)
        coded = full + rate * (k - lo) * lvl_mean
    else:
        coded = full
    base = phi * days.mean(axis=1) * 24
    return float((base - coded).sum() / (24 * n)), float((base - opt).sum() / (24 * n))


def linear_loss_law(slope: float, phi: float, cap, bits: int) -> float:
    """Average daily loss (g per day of mean load) for a locally linear signal: rate * g * m^2 / 12."""
    rate = 24.0 * phi if np.isinf(cap) else phi + (cap - 1.0)
    m = 24 / 2 ** bits
    return rate * slope * m ** 2 / 12.0


def spearman_within_day(a: np.ndarray, b: np.ndarray) -> float:
    """Mean over days of the Spearman correlation of two signals' hourly values."""
    A, B = _days(a), _days(b)
    ra = np.argsort(np.argsort(A, axis=1), axis=1).astype(float)
    rb = np.argsort(np.argsort(B, axis=1), axis=1).astype(float)
    ra -= ra.mean(axis=1, keepdims=True)
    rb -= rb.mean(axis=1, keepdims=True)
    den = np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))
    ok = den > 0
    return float(np.mean((ra * rb).sum(1)[ok] / den[ok]))
