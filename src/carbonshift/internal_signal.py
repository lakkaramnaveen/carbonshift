"""The internal carbon signal of a carbon-aware facility (F46).

Setting (as waterfill): mean load 1, flat inflexible base 1 - phi, flexible arrivals phi
per hour that may be served anywhere in the same day, hourly draw capped at 1 + h, so
the flexible rate is at most r = phi + h and each day's 24*phi units fill the
k = 24*phi/r cleanest hours. The day's *water level* lam is the intensity of the
marginal (first not completely filled) hour.

Claim. Once the flexible work has been placed, the grid intensity c_t is no longer the
carbon cost of one more kWh in hour t. Adding eps of inflexible load to a filled hour
displaces eps of flexible work to the marginal hour, so

    m_t = c_t + (lam - c_t)^+ = max(c_t, lam)

(removing load frees capacity that the marginal hour's work moves into: same value).
This is the LP dual of hour t's demand: a carbon 'locational marginal price' in time
inside the facility. Consequences:

* the internal signal is the grid signal with its clean half flattened at lam, so a
  second carbon-aware layer (a tenant, a Kubernetes plugin) on top of a carbon-aware
  provider can save only E[mean(m) - lam] per unit moved, not E[mean(c) - min(c)];
* per-job footprints that charge c_t understate the carbon of work run in clean hours;
* charging every kWh its internal marginal over-collects exactly
  (1 + h) * sum_t (lam - c_t)^+ per day, the capacity rent (strong LP duality), which is
  the cap times the carbon value of a marginal unit of headroom (F7).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _days(ci) -> np.ndarray:
    ci = np.asarray(ci, dtype=float)
    return ci[: len(ci) // 24 * 24].reshape(-1, 24)


def water_level(ci, phi: float, cap: float) -> np.ndarray:
    """Per-day water level lam (right derivative: price of the cheapest hour with spare room).

    Returns -inf for days where the cap never binds (uncapped: every hour keeps spare room,
    so the internal signal equals the grid signal).
    """
    days = _days(ci)
    r = phi + (cap - 1.0)
    if r <= phi + 1e-12:
        raise ValueError("no headroom: flexible work cannot move")
    k = 24.0 * phi / r
    srt = np.sort(days, axis=1)
    if k < 1.0:  # all work fits in the cleanest hour with room to spare
        return np.full(len(days), -np.inf)
    kf = int(np.floor(k + 1e-12))
    if kf >= 24:
        return srt[:, 23]
    return srt[:, kf]


def internal_signal(ci, phi: float, cap: float) -> np.ndarray:
    """Hourly internal marginal carbon m_t = max(c_t, lam_day), flattened to 1-D."""
    days = _days(ci)
    lam = water_level(ci, phi, cap)
    return np.maximum(days, lam[:, None]).ravel()


def placement(ci, phi: float, cap: float) -> np.ndarray:
    """Optimal flexible draw per hour (days x 24), water-filling the cleanest hours."""
    days = _days(ci)
    r = phi + (cap - 1.0)
    out = np.zeros_like(days)
    order = np.argsort(days, axis=1, kind="stable")
    total = 24.0 * phi
    for d in range(len(days)):
        left = total
        for t in order[d]:
            take = min(r, left)
            out[d, t] = take
            left -= take
            if left <= 1e-12:
                break
    return out


def facility_emissions(ci, phi: float, cap: float, extra=None) -> float:
    """Total emissions (g per kWh of mean load x hours) of the optimal schedule, with an
    optional extra inflexible load profile (days x 24) that reduces the room for flexible work."""
    days = _days(ci)
    base = 1.0 - phi
    room = np.full_like(days, phi + (cap - 1.0))
    if extra is not None:
        room = room - extra
    tot = 0.0
    for d in range(len(days)):
        order = np.argsort(days[d], kind="stable")
        left = 24.0 * phi
        for t in order:
            take = min(max(room[d, t], 0.0), left)
            tot += days[d, t] * take
            left -= take
        if left > 1e-9:
            raise ValueError("infeasible: not enough room for the flexible work")
    load = base * days.sum() + (0.0 if extra is None else float((extra * days).sum()))
    return float(tot + load)


@dataclass
class InternalResult:
    flattening: float          # mean within-day std of m / of c
    second_layer_kept: float   # E[mean(m) - min(m)] / E[mean(c) - min(c)]
    second_layer_naive: float  # g/kWh a naive second layer expects (grid signal)
    second_layer_true: float   # g/kWh it actually saves (internal signal)
    understatement: float      # (mean m - mean c) / mean c for flat inflexible load
    clean_owned: float         # share of below-day-mean hours where m > c (owned by flexible work)
    rent_per_day: float        # over-collection of marginal charging per day (g per unit mean load)
    capacity_rent: float       # (1 + h) * sum (lam - c)^+ per day: should equal rent_per_day


def analyse(ci, phi: float, cap: float) -> InternalResult:
    days = _days(ci)
    lam = water_level(ci, phi, cap)
    m = np.maximum(days, lam[:, None])
    naive = float((days.mean(axis=1) - days.min(axis=1)).mean())
    true = float((m.mean(axis=1) - m.min(axis=1)).mean())
    below = days < days.mean(axis=1, keepdims=True)
    owned = float(((m > days + 1e-12) & below).sum() / max(below.sum(), 1))
    # strong duality: charge inflexible base at m, flexible work at lam (its marginal)
    x = placement(ci, phi, cap)
    actual = ((1.0 - phi) * days + x * days).sum(axis=1)
    lam_f = np.where(np.isfinite(lam), lam, days.min(axis=1))
    charged = ((1.0 - phi) * m).sum(axis=1) + lam_f * 24.0 * phi
    rent = float((charged - actual).mean())
    mu = np.clip(lam[:, None] - days, 0.0, None) if np.isfinite(lam).all() else np.zeros_like(days)
    cap_rent = float((cap * mu.sum(axis=1)).mean())
    return InternalResult(
        flattening=float(m.std(axis=1).mean() / max(days.std(axis=1).mean(), 1e-12)),
        second_layer_kept=true / naive if naive > 0 else np.nan,
        second_layer_naive=naive,
        second_layer_true=true,
        understatement=float((m.mean() - days.mean()) / days.mean()),
        clean_owned=owned,
        rent_per_day=rent,
        capacity_rent=cap_rent,
    )


def lp_duals(day: np.ndarray, phi: float, cap: float, base=None) -> np.ndarray:
    """Independent check: hourly marginal carbon from the LP's equality duals (HiGHS).

    min sum_t c_t (b_t + x_t)  s.t.  sum_t x_t = 24 phi,  x_t <= cap - b_t,  x >= 0.
    The marginal of one more unit of inflexible load at t is c_t + mu_t, with mu_t the
    dual of the cap row (a tighter cap at t costs mu_t).
    """
    from scipy.optimize import linprog

    c = np.asarray(day, dtype=float)
    b = np.full(24, 1.0 - phi) if base is None else np.asarray(base, dtype=float)
    res = linprog(c, A_eq=np.ones((1, 24)), b_eq=[24.0 * phi],
                  bounds=[(0.0, cap - bt) for bt in b], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    mu = -np.asarray(res.upper.marginals)  # >= 0: value of relaxing the cap at t
    return c + mu


def nested_saving(ci, phi: float, cap: float, eps: float = 1e-3) -> tuple[float, float]:
    """Finite-difference re-derivation of the second layer: a small tenant job of eps per
    hour, run flat (counterfactual) vs. moved entirely into each day's cleanest grid hour
    (what a grid-signal scheduler would do). Returns (naive per-unit saving from the grid
    signal, true per-unit saving from re-solving the facility)."""
    days = _days(ci)
    flat = np.full_like(days, eps)
    e_flat = facility_emissions(ci, phi, cap, flat)
    moved = np.zeros_like(days)
    moved[np.arange(len(days)), days.argmin(axis=1)] = 24 * eps
    # the cleanest hour is full of flexible work: moving the tenant there must fit under the cap
    e_moved = facility_emissions(ci, phi, cap, moved)
    units = eps * days.size
    naive = float((days.mean(axis=1) - days.min(axis=1)).mean())
    return naive, (e_flat - e_moved) / units


def kept_sine(q):
    """Second-layer share for a sinusoidal day when a fraction q of the day is filled:
    E[(c - lam)^+] / (mean - min) = (1 - q) cos(pi q) + sin(pi q) / pi  (1 at q = 0, 0 at q = 1)."""
    q = np.asarray(q, dtype=float)
    return (1.0 - q) * np.cos(np.pi * q) + np.sin(np.pi * q) / np.pi
