"""Edges and plateaus: the grid-side ramp of carbon-aware load, and what a ramp limit costs (F54).

Every carbon-aware model (Sukprasert et al.; F3-F53 here) is an *energy* model: it
counts kWh per hour and is indifferent to how the draw changes between hours. The
optimum it produces is bang-bang. Under a power cap the flexible work fills each
day's cleanest hours at its full rate r = phi + h and is off otherwise (water-filling,
F21), so a facility that follows an hourly signal moves its whole flexible range
r at the top of an hour, and every facility that follows the same signal moves in
the same minute. The grid sees MW per minute; the carbon is earned in MWh.

Setting. Mean load 1, flexible share phi, cap 1 + h, flexible draw x(t) in [0, r],
each calendar day's flexible energy fixed at 24*phi (24 h slack, day windows as in
waterfill.py). A *ramp limit* rho (in units of the flexible range r per hour, so a
full on/off swing takes tau = 1/rho hours) adds |dx/dt| <= rho * r.

Ramp-cost law (first order, exact for a piecewise-constant hourly signal when the
ramps fit inside their two hours and do not touch the day's marginal hour). Take a
step of size delta at an hour boundary between hours with intensities c_L, c_R and
water levels lam_L, lam_R (the marginal cost of energy on each side: the intensity
of that day's partially filled hour). Replace the step by a linear ramp of duration
tau = delta / (rho r) that starts a fraction a of tau before the boundary. Energy
delta*a**2*tau/2 is lost on the left (re-bought at the water level, cost A per unit,
A = |c_L - lam_L|) and delta*(1-a)**2*tau/2 is added on the right (cost B per unit,
B = |c_R - lam_R|). Minimising a**2 A + (1-a)**2 B gives a = B/(A+B) and

    cost per step = (delta * tau / 2) * A*B/(A+B)  =  delta**2 * H(A, B) / (4 rho r),

H the harmonic mean. So the price of a ramp is *linear* in its duration for an hourly
step signal and vanishes at steps into the marginal hour (A or B = 0). For a smooth
(physically continuous) signal the optimum switch is at a level crossing with slope
c', both sides start at distance 0 from the water level and the cost is second
order, delta * c' * tau**2 / 24 for a centred ramp (the Harberger triangle again,
F29): ramps are nearly free, steps are not needed.

Dithering. If each facility in a fleet that follows one signal shifts its switch
times by an independent uniform offset in [-tau/2, tau/2], the fleet aggregate is
exactly the centred linear ramp of duration tau, and by linearity each facility's
expected extra carbon equals the centred ramp's cost, delta*tau*|c_R - c_L|/8 (equal to
the optimally placed ramp when the water level lies midway, A = B, and larger otherwise). Randomising switch minutes is the
fleet-level implementation of a ramp limit (link to the random tie-break of F41).

Functions:
  waterfill_day_schedule   hourly optimum x (days x 24) and water levels lam (per day)
  ramp_lp                  exact ramp-limited optimum on a fine grid (HiGHS LP)
  ramp_cost_law            the closed-form cost from the hourly optimum's steps
  fleet_steps              aggregate top-of-hour steps of a multi-zone fleet
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


def waterfill_day_schedule(ci: np.ndarray, phi: float, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Hourly carbon-optimal flexible draw per calendar day (24 h slack) under cap 1 + h.

    Returns x (days x 24) with each row summing to 24*phi and entries in [0, phi + h],
    and lam (days,), the intensity of each day's marginal (partially filled, or last
    filled) hour, the day's water level.
    """
    ci = np.asarray(ci, dtype=float)
    days = ci[: len(ci) // 24 * 24].reshape(-1, 24)
    r = phi + h
    k = 24 * phi / r
    kf = int(np.floor(k + 1e-12))
    frac = k - kf
    order = np.argsort(days, axis=1, kind="stable")
    x = np.zeros_like(days)
    rows = np.arange(days.shape[0])[:, None]
    x[rows, order[:, :kf]] = r
    if frac > 1e-12 and kf < 24:
        x[np.arange(days.shape[0]), order[:, kf]] = frac * r
        lam = days[np.arange(days.shape[0]), order[:, kf]]
    else:
        lam = days[np.arange(days.shape[0]), order[:, max(kf - 1, 0)]]
    return x, lam


def baseline_saving(ci: np.ndarray, x: np.ndarray, phi: float) -> float:
    """Saving per hour versus running the flexible work flat at phi (same days)."""
    days = np.asarray(ci, dtype=float)[: x.size].reshape(x.shape)
    return float((phi * days - days * x).sum() / x.size)


def fine_signal(ci_hourly: np.ndarray, n: int, kind: str = "step") -> np.ndarray:
    """Signal on an n-per-hour grid: 'step' (piecewise constant, what schedulers see) or
    'linear' (interpolated between hour midpoints: a smooth physical signal with the same
    hourly means to first order)."""
    ci_hourly = np.asarray(ci_hourly, dtype=float)
    if kind == "step":
        return np.repeat(ci_hourly, n)
    if kind == "linear":
        T = len(ci_hourly)
        tf = (np.arange(T * n) + 0.5) / n
        return np.interp(tf, np.arange(T) + 0.5, ci_hourly)
    raise ValueError(kind)


def ramp_lp(c_fine: np.ndarray, n: int, phi: float, h: float, rho: float) -> np.ndarray:
    """Exact ramp-limited optimum on a grid of n steps per hour.

    min sum c_k x_k  s.t. 0 <= x_k <= r, each day's mean of x = phi,
    |x_{k+1} - x_k| <= rho * r / n (rho = inf drops the ramp rows).
    c_fine must cover whole days. Returns x on the fine grid.
    """
    c = np.asarray(c_fine, dtype=float)
    K = len(c)
    per_day = 24 * n
    D = K // per_day
    assert D * per_day == K, "signal must cover whole days"
    r = phi + h
    # daily energy rows
    rows = np.repeat(np.arange(D), per_day)
    A_eq = sp.csr_matrix((np.ones(K), (rows, np.arange(K))), shape=(D, K))
    b_eq = np.full(D, per_day * phi)
    A_ub = b_ub = None
    if np.isfinite(rho):
        M = K - 1
        i = np.arange(M)
        Dm = sp.csr_matrix((np.r_[-np.ones(M), np.ones(M)], (np.r_[i, i], np.r_[i, i + 1])), shape=(M, K))
        A_ub = sp.vstack([Dm, -Dm]).tocsr()
        b_ub = np.full(2 * M, rho * r / n)
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, r), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return res.x


def lp_saving(c_fine: np.ndarray, x: np.ndarray, phi: float) -> float:
    """Saving per hour versus flat phi, on the fine grid."""
    return float(np.mean(np.asarray(c_fine) * (phi - np.asarray(x))))


def ramp_cost_law(ci: np.ndarray, phi: float, h: float, rho: float, centred: bool = False) -> float:
    """Closed-form extra carbon per hour of a ramp limit rho (per hour, in units of r),
    summed over the hourly optimum's steps (including midnight), piecewise-constant signal.

    Optimally placed ramp: delta**2 H(A,B) / (4 rho r). Centred ramp (the fleet aggregate
    of dithered switch times): energy-neutral within the two hours, so no energy is re-bought
    and the cost is delta * tau/8 * |c_R - c_L| = delta**2 |c_R - c_L| / (8 rho r).
    """
    x, lam = waterfill_day_schedule(ci, phi, h)
    days = np.asarray(ci, dtype=float)[: x.size].reshape(x.shape)
    r = phi + h
    xs = x.ravel()
    cs = days.ravel()
    ls = np.repeat(lam, 24)
    delta = np.abs(np.diff(xs))
    A = np.abs(cs[:-1] - ls[:-1])
    B = np.abs(cs[1:] - ls[1:])
    if centred:
        cost = delta ** 2 * np.abs(np.diff(cs)) / (8 * rho * r)
    else:
        with np.errstate(invalid="ignore", divide="ignore"):
            H = np.where(A + B > 0, 2 * A * B / (A + B), 0.0)
        cost = delta ** 2 * H / (4 * rho * r)
    return float(cost.sum() / xs.size)


def step_stats(x_hourly: np.ndarray, r: float) -> dict:
    """Top-of-hour steps of an hourly schedule, in units of the flexible range r."""
    d = np.abs(np.diff(np.asarray(x_hourly, dtype=float).ravel())) / r
    days = len(d) / 24
    return {"max_step": float(d.max()), "steps_per_day": float((d > 1e-9).sum() / days),
            "full_steps_per_day": float((d > 0.999).sum() / days),
            "swing_per_day": float(d.sum() / days)}


def fleet_steps(X: np.ndarray, weights: np.ndarray, r: float) -> dict:
    """Aggregate step series of a fleet spread over zones (columns of X, hourly x per zone).

    Returns the largest aggregate step, its 99th percentile and the synchronisation
    ratio max|sum_z w_z dx_z| / sum_z w_z r, all per unit of fleet flexible range."""
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    dX = np.diff(X, axis=0)
    agg = dX @ w / r
    return {"max_step": float(np.abs(agg).max()), "p99_step": float(np.quantile(np.abs(agg), 0.99)),
            "p999_step": float(np.quantile(np.abs(agg), 0.999)),
            "mean_abs_step": float(np.abs(agg).mean())}
