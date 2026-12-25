"""F65: the headroom is the oldest hardware. In a mixed-vintage fleet dispatched
efficiency-first, the virtual battery is lossy and its round-trip efficiency is the vintage gap.

F22 showed that a flexible workload under a power cap is a lossless battery: work removed from
a dirty hour is put back, unit for unit, in a clean hour. That holds when every unit of compute
costs the same energy wherever it runs. Real fleets mix hardware generations (servers stay 5-6
years; GPU generations differ by multiples in energy per token), and an energy-aware operator
fills its most efficient machines first (merit order, exactly as a grid dispatches generators
by heat rate). Then the hourly energy of a load L is convex,

    E(L) = integral_0^L e(x) dx,   e(x) = energy per unit of work of the x-th unit of capacity,

and the spare capacity that carbon-aware shifting fills (the band (1, 1 + h]) is the *least*
efficient hardware, while the work it removes from dirty hours ran on better machines.
Moving one unit of work from a dirty hour d to a clean hour c therefore saves

    c_d e(x_d) - c_c e(x_c),

which is positive only if c_c / c_d < e(x_d) / e(x_c) =: eta, the battery's round-trip
efficiency. In the two-tier fleet (load up to 1 on the new generation, headroom on the old one
with k times the energy per unit of work) eta = 1/k exactly, and the optimal schedule is the
pairing of the dirtiest removable units with the cleanest addable ones while c_d > k c_c.
The vintage-aware optimum is the economic-dispatch condition c_t e(L_t) = lambda for every
hour with an interior load (KKT of a separable convex programme).

Everything here works on calendar-day blocks (24 h slack within the day, the F21 setting):
mean load 1, inflexible floor 1 - phi, cap 1 + h, the day's work fixed.
A fleet is a list of (width, e) segments in merit order (e non-decreasing), total width >= 1 + h.
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- fleets

def fleet_two_tier(h: float, k: float) -> list[tuple[float, float]]:
    """New generation up to load 1 (e = 1), the headroom h on an older one (e = k)."""
    return [(1.0, 1.0), (float(h), float(k))]


def fleet_ladder(h: float, n: int, r: float) -> list[tuple[float, float]]:
    """n equal-capacity vintages over [0, 1 + h], each r times less efficient than the next newer one."""
    w = (1.0 + h) / n
    return [(w, float(r) ** i) for i in range(n)]


def fleet_uniform(h: float) -> list[tuple[float, float]]:
    """Homogeneous fleet (F21/F22): every unit of capacity costs the same energy."""
    return [(1.0 + float(h), 1.0)]


def _breaks(fleet):
    w = np.array([s[0] for s in fleet], dtype=float)
    e = np.array([s[1] for s in fleet], dtype=float)
    if np.any(np.diff(e) < -1e-12):
        raise ValueError("fleet must be in merit order (e non-decreasing)")
    b = np.concatenate([[0.0], np.cumsum(w)])
    return b, e


def energy(L, fleet) -> np.ndarray:
    """Hourly energy of serving load L under merit-order dispatch, E(L) = int_0^L e(x) dx."""
    b, e = _breaks(fleet)
    L = np.asarray(L, dtype=float)
    if np.any(L > b[-1] + 1e-9):
        raise ValueError("load exceeds fleet capacity")
    used = np.clip(L[..., None] - b[:-1], 0.0, b[1:] - b[:-1])
    return (used * e).sum(axis=-1)


def marginal_efficiency(L, fleet) -> np.ndarray:
    """e(x) just below load L (the machine that the last unit of work runs on)."""
    b, e = _breaks(fleet)
    idx = np.clip(np.searchsorted(b, np.asarray(L, dtype=float), side="left") - 1, 0, len(e) - 1)
    return e[idx]


# ---------------------------------------------------------------- schedules (vectorised over days)

def _days(ci) -> np.ndarray:
    ci = np.asarray(ci, dtype=float)
    if ci.ndim == 2:
        return ci
    return ci[: ci.size // 24 * 24].reshape(-1, 24)


def _greedy_fill(C: np.ndarray, phi: float, h: float, fleet) -> np.ndarray:
    """Loads (days x 24) minimising sum_t c_t E(L_t) with sum_t L_t = 24, 1 - phi <= L_t <= 1 + h.

    The cost is separable and convex piecewise linear, so filling pieces (hour t, segment j)
    in increasing order of c_t * e_j is exact.
    """
    lo, cap = 1.0 - phi, 1.0 + h
    b, e = _breaks(fleet)
    if b[-1] < cap - 1e-9:
        raise ValueError("fleet smaller than the cap")
    w = np.clip(np.minimum(b[1:], cap) - np.maximum(b[:-1], lo), 0.0, None)
    keep = w > 1e-15
    w, e = w[keep], e[keep]
    D = C.shape[0]
    m = w.size
    cost = (C[:, :, None] * e[None, None, :]).reshape(D, 24 * m)
    width = np.tile(w, 24)
    # stable tie-break: earlier hour, then cheaper segment (keeps within-hour merit order)
    order = np.argsort(cost, axis=1, kind="stable")
    ws = width[order]
    before = np.cumsum(ws, axis=1) - ws
    A = 24.0 * phi
    fill_sorted = np.clip(A - before, 0.0, ws)
    fill = np.empty_like(fill_sorted)
    np.put_along_axis(fill, order, fill_sorted, axis=1)
    return lo + fill.reshape(D, 24, m).sum(axis=2)


def schedule_flat(ci) -> np.ndarray:
    return np.ones_like(_days(ci))


def schedule_aware(ci, phi: float, h: float, fleet) -> np.ndarray:
    """Vintage-aware optimum (economic dispatch: c_t e(L_t) equalised across interior hours)."""
    return _greedy_fill(_days(ci), phi, h, fleet)


def schedule_naive(ci, phi: float, h: float) -> np.ndarray:
    """The F21 water-filling schedule, which treats every unit of capacity alike."""
    return _greedy_fill(_days(ci), phi, h, fleet_uniform(h))


def emissions(ci, L, fleet) -> float:
    """Mean emissions per hour (g per hour of mean load) of loads L on the fleet."""
    C = _days(ci)
    return float((C * energy(L, fleet)).sum() / C.size)


def energy_use(L, fleet) -> float:
    return float(energy(L, fleet).mean())


# ---------------------------------------------------------------- closed form (second derivation)

def pairing_saving_two_tier(ci, phi: float, h: float, k: float) -> float:
    """Saving of the vintage-aware optimum over the flat schedule, two-tier fleet, by pairing.

    In the flat schedule each hour runs load 1 on the new generation. Each hour offers phi units
    that can be removed (saving c_t each) and h units of old-generation headroom that can be added
    (costing k c_t each). Matching the dirtiest removable units with the cleanest addable ones
    while c_d > k c_c is optimal (a monotone transport between two sorted lists).
    Returns g per hour of mean load (same units as ``emissions``).
    """
    C = _days(ci)
    total = 0.0
    for c in C:
        rem = np.sort(c)[::-1]            # value per removable unit, descending
        add = np.sort(c) * k              # cost per addable unit, ascending
        i = j = 0
        r_left, a_left = phi, h
        while i < 24 and j < 24 and rem[i] > add[j]:
            m = min(r_left, a_left)
            total += m * (rem[i] - add[j])
            r_left -= m
            a_left -= m
            if r_left <= 1e-15:
                i += 1
                r_left = phi
            if a_left <= 1e-15:
                j += 1
                a_left = h
    return total / C.size


def breakeven_k(ci) -> np.ndarray:
    """Per day, the vintage gap at which shifting stops paying at all: max_t c_t / min_t c_t."""
    C = _days(ci)
    return C.max(axis=1) / C.min(axis=1)


# ---------------------------------------------------------------- one zone, one fleet

def evaluate(ci, phi: float, h: float, fleet) -> dict:
    """Relative savings (share of the flat schedule's emissions on the same fleet) and energy."""
    C = _days(ci)
    Lf = schedule_flat(C)
    La = schedule_aware(C, phi, h, fleet)
    Ln = schedule_naive(C, phi, h)
    Eu = fleet_uniform(h)
    base = emissions(C, Lf, fleet)
    base_u = emissions(C, Lf, Eu)
    hom = (base_u - emissions(C, Ln, Eu)) / base_u
    aware = (base - emissions(C, La, fleet)) / base
    naive = (base - emissions(C, Ln, fleet)) / base
    ef = energy_use(Lf, fleet)
    # pro-rata placement: every machine at the same utilisation (energy-proportional), so the
    # fleet acts as a homogeneous one at its capacity-weighted mean energy per unit of work
    b, e = _breaks(fleet)
    w = np.clip(np.minimum(b[1:], 1.0 + h) - b[:-1], 0.0, None)
    e_bar = float((w * e).sum() / w.sum())
    prorata = (base - e_bar * emissions(C, Ln, Eu)) / base
    return dict(
        saving_hom=hom, saving_aware=aware, saving_naive=naive,
        saving_prorata=prorata,
        kept_aware=aware / hom if hom > 0 else np.nan,
        kept_naive=naive / hom if hom > 0 else np.nan,
        energy_naive=energy_use(Ln, fleet) / ef - 1.0,
        energy_aware=energy_use(La, fleet) / ef - 1.0,
        days_naive_raise=float(np.mean(
            (C * energy(Ln, fleet)).sum(axis=1) > (C * energy(Lf, fleet)).sum(axis=1) + 1e-9)),
    )
