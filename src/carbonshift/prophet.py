"""F55: beyond a day, slack buys a prophet's saving.

Sukprasert et al. (and every carbon-aware deferral study since) measure the value
of slack with hindsight: a job that arrives at hour t with a window of W hours
runs in the cleanest hour of [t, t+W). This module splits that bound into the
part a day-ahead forecast can reach and the part only a prophet can.

Exact block decomposition (1-hour job, window W = 24k hours):
    min c[t : t+24k] = min_{j<k} m[t+24j],   m[u] = min c[u : u+24],
so the saving is   S_k = (mean c - mean m)  +  (mean m - E min_{j<k} m[t+24j]).
The first term is the one-day saving S_1; the second (the *beyond-day* saving)
is the expected minimum of k consecutive daily troughs, an extreme-value
statistic of the trough sequence alone.

Extreme-value law: if troughs are Gaussian with std sigma_m and day-to-day
correlation rho, the beyond-day saving is about sigma_m * e(k_eff), with
e(k) the expected maximum of k standard normals (~sqrt(2 ln k)) and
k_eff = 1 + (k - 1)(1 - rho)/(1 + rho) the effective number of independent days.

Prophet gap: a causal scheduler that knows the next L days exactly (a perfect
forecast) still has to decide, day by day, whether today's trough is the one.
That is an optimal-stopping problem; for an AR(1) trough sequence the optimal
rule is a threshold per remaining day, computed here by backward induction.
Persistence (large rho) is what makes the stopping problem hard.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import integrate, stats

DAY = 24


def daily_troughs(ci: np.ndarray, block: int = DAY) -> np.ndarray:
    """m[u] = min ci[u : u+block] for every start u with a full block."""
    return sliding_window_view(np.asarray(ci, float), block).min(axis=1)


def trough_matrix(m: np.ndarray, k: int, n: int, block: int = DAY) -> np.ndarray:
    """n x k matrix B[t, j] = m[t + block*j]: the k troughs seen by arrival t."""
    idx = np.arange(n)[:, None] + block * np.arange(k)[None, :]
    return m[idx]


def n_arrivals(L: int, k_max: int, block: int = DAY) -> int:
    """Arrivals whose window of k_max blocks fits in the year (common sample)."""
    return L - block * k_max + 1


def hindsight_saving(ci: np.ndarray, k: int, n: int) -> tuple[float, float]:
    """(one-day saving, beyond-day saving) for 1-h jobs, windows of 24k hours,
    arrivals 0..n-1. Their sum is mean(ci - min over the window)."""
    ci = np.asarray(ci, float)
    m = daily_troughs(ci)
    B = trough_matrix(m, k, n)
    day1 = float((ci[:n] - B[:, 0]).mean())
    beyond = float((B[:, 0] - B.min(axis=1)).mean())
    return day1, beyond


def expected_max_normal(k: float) -> float:
    """E[max of k iid N(0,1)] for real k >= 1 (k * phi(x) * Phi(x)^(k-1))."""
    if k <= 1:
        return 0.0
    f = lambda x: x * k * stats.norm.pdf(x) * stats.norm.cdf(x) ** (k - 1)
    return float(integrate.quad(f, -12, 12, limit=200)[0])


def k_effective(k: float, rho: float) -> float:
    """Effective number of independent draws in k AR(1) draws (lag-1 rho)."""
    rho = float(np.clip(rho, -0.999, 0.999))
    return 1.0 + (k - 1) * (1 - rho) / (1 + rho)


def trough_stats(ci: np.ndarray, n: int | None = None) -> tuple[float, float, float]:
    """(mean, std, day-to-day correlation) of the daily-trough series."""
    m = daily_troughs(ci)
    if n is not None:
        m = m[: n + DAY]
    rho = float(np.corrcoef(m[:-DAY], m[DAY:])[0, 1]) if m.std() > 0 else 0.0
    return float(m.mean()), float(m.std()), rho


def evt_beyond_day(sigma: float, rho: float, k: float, iid: bool = False) -> float:
    """Extreme-value law for the beyond-day saving."""
    keff = k if iid else k_effective(k, rho)
    return sigma * expected_max_normal(keff)


# ----------------------------------------------------------------------------
# Optimal stopping on an AR(1) trough sequence
# ----------------------------------------------------------------------------
_GRID = np.linspace(-7, 7, 561)
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(48)
_GH_W = _GH_W / _GH_W.sum()


def ar1_values(rho: float, k: int) -> list[np.ndarray]:
    """V_j(z) on _GRID: expected standardized trough taken with j days left,
    today's standardized trough z known. V_1 = z; V_j = min(z, E[V_{j-1}(z')|z])."""
    s = np.sqrt(max(1 - rho**2, 0.0))
    V = _GRID.copy()
    out = [V]
    for _ in range(2, k + 1):
        zn = rho * _GRID[:, None] + s * _GH_X[None, :]
        cont = (np.interp(zn, _GRID, V) * _GH_W).sum(axis=1)
        V = np.minimum(_GRID, cont)
        out.append(V)
    return out


def ar1_thresholds(rho: float, k: int) -> np.ndarray:
    """thr[j-1]: run today (j days left) iff standardized trough <= thr[j-1]."""
    s = np.sqrt(max(1 - rho**2, 0.0))
    Vs = ar1_values(rho, k)
    thr = [np.inf]
    for j in range(2, k + 1):
        zn = rho * _GRID[:, None] + s * _GH_X[None, :]
        cont = (np.interp(zn, _GRID, Vs[j - 2]) * _GH_W).sum(axis=1)
        ok = _GRID <= cont
        thr.append(float(_GRID[ok].max()) if ok.any() else -np.inf)
    return np.array(thr)


def stop_policy(B: np.ndarray, mu: float, sd: float, rho: float,
                lookahead: int = 1) -> np.ndarray:
    """Trough taken by a causal threshold rule that sees `lookahead` days ahead.

    Day j: the scheduler sees troughs j .. j+L-1. If the window end is visible it
    takes the best visible trough. Otherwise it commits to the best visible trough
    when that trough is below the AR(1) threshold for the days beyond the
    horizon (k - j - L + 1 remaining decisions); with L = 1 this is the exact
    optimal stopping rule for the AR(1) model.
    """
    n, k = B.shape
    L = max(1, int(lookahead))
    thr = ar1_thresholds(rho, k)
    Z = (B - mu) / sd
    taken = np.full(n, np.nan)
    open_ = np.ones(n, bool)
    for j in range(k):
        vis = B[:, j: min(k, j + L)]
        best = vis.min(axis=1)
        if j + L >= k:
            taken[open_] = best[open_]
            break
        rem = k - j - L + 1          # decisions left counting the visible block
        zbest = (best - mu) / sd
        go = open_ & (zbest <= thr[rem - 1])
        taken[go] = best[go]
        open_ &= ~go
    return taken


def ar1_keep_mc(rho: float, k: int, n: int = 20000, seed: int = 0) -> tuple[float, float]:
    """Monte Carlo (prophet, optimal-stopping) beyond-day gains, in trough stds,
    for a stationary Gaussian AR(1) sequence of k troughs."""
    rng = np.random.default_rng(seed)
    Z = np.empty((n, k))
    Z[:, 0] = rng.standard_normal(n)
    s = np.sqrt(1 - rho**2)
    for j in range(1, k):
        Z[:, j] = rho * Z[:, j - 1] + s * rng.standard_normal(n)
    got = stop_policy(Z, 0.0, 1.0, rho, 1)
    return float(-Z.min(axis=1).mean()), float(-got.mean())


_AR1_CACHE: dict = {}


def ar1_expected_max(k: int, rho: float, n: int = 40000, seed: int = 7) -> float:
    """E[max of k consecutive stationary Gaussian AR(1) draws], unit variance
    (Monte Carlo with common random numbers; exact for k = 2: sqrt((1-rho)/pi))."""
    key = (int(k), round(float(rho), 3))
    if key not in _AR1_CACHE:
        rho_ = key[1]
        rng = np.random.default_rng(seed)
        E = rng.standard_normal((n, key[0]))
        Z = np.empty_like(E)
        Z[:, 0] = E[:, 0]
        s = np.sqrt(max(1 - rho_**2, 0.0))
        for j in range(1, key[0]):
            Z[:, j] = rho_ * Z[:, j - 1] + s * E[:, j]
        _AR1_CACHE[key] = float(Z.max(axis=1).mean())
    return _AR1_CACHE[key]


def evt_beyond_day_ar1(sigma: float, rho: float, k: int) -> float:
    """Extreme-value law with the exact AR(1) Gaussian expected maximum."""
    return sigma * ar1_expected_max(k, rho)
