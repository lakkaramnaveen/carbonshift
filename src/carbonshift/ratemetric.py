"""F45: a rate is a subsidy. Optimising carbon *per unit of work* adds emissions.

The field's standard software metric is a rate: the Green Software Foundation's
Software Carbon Intensity, SCI = (E * I + M) / R (ISO/IEC 21031:2024), i.e.
grams per request, per job, per token. Carbon-aware scheduling is promoted as a
way to lower it. Environmental economics has known since Helfand (1991) and
Holland, Hughes & Knittel (2009, low-carbon fuel standards) that an intensity
standard is an implicit tax on output dirtier than the standard *and an implicit
subsidy on output cleaner than it*. This module carries that result into
carbon-aware computing and measures it on real grids.

Model (per hour t, power normalised to the mean of the base work = 1):

    capacity K = 1 + h, idle share p0 of full-load power (F33),
    load L_t in [0, K], with L_t >= 1 - phi (inflexible work) and the base
    work of each day (24 units) served within the day (24 h slack, F21),
    extra load above the base work is elastic *filler* (speculative training,
    pre-computation, low-priority batch) that the operator may run or not,
    power P_t = p0 * K + (1 - p0) * L_t,  embodied M = e * K per hour (sunk),
    emissions E = sum_t c_t P_t + M T,  work R = sum_t L_t,  SCI = E / R.

Theorem (marginal equals average, Dinkelbach 1967). Minimising E/R is the root
lambda* of F(lambda) = min_L [E(L) - lambda R(L)], F strictly decreasing. For a
fixed lambda the inner problem is linear with per-unit cost (1 - p0) c_t - lambda,
so the SCI-optimal operator

    runs every hour with (1 - p0) c_t < lambda* at full capacity K,

and lambda* is the SCI it then reports. The rule is the textbook average-cost
minimum (marginal = average): any hour whose marginal intensity is below the
operator's own average is filled, whether or not the work is wanted.
Corollary (the subsidy): the filler's own emissions are (1 - p0) sum c_t (K - L_t)
> 0 in the filled hours, so with induced filler the SCI-optimal schedule *always*
raises absolute emissions; the implicit subsidy is lambda* - (1 - p0) c_t per kWh.
With a sunk embodied term M the threshold rises with M (amortisation rewards
utilisation), so more hours are filled. The total-emission minimiser runs no filler.

Because filler and shifted work compete for the same clean-hour capacity, the
SCI-optimal schedule fills the clean hours whatever the flexible share: shifting
becomes nearly irrelevant to an SCI-driven operator (it only moves labels between
'base' and 'filler' inside full hours).

The scan in ``sci_bruteforce`` (try every threshold on the sorted hours) and the LP
in ``sci_lp`` (Charnes-Cooper transform) are independent re-derivations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOURS_PER_YEAR = 8760


def embodied_g_per_kwh(kg_per_kw: float, life_years: float) -> float:
    """Embodied carbon of capacity spread over its life, g per kW of capacity per hour."""
    return kg_per_kw * 1000.0 / (life_years * HOURS_PER_YEAR)


def _days(ci) -> np.ndarray:
    ci = np.asarray(ci, dtype=float)
    return ci[: len(ci) // 24 * 24].reshape(-1, 24)


def shift_load(days: np.ndarray, phi: float, h: float) -> np.ndarray:
    """Total-emission-optimal daily water-filling of the flexible work (no filler): load per hour."""
    K = 1.0 + h
    base = 1.0 - phi
    L = np.full(days.shape, base)
    order = np.argsort(days, axis=1, kind="stable")
    room = K - base
    flex = 24.0 * phi
    nfull = int(np.floor(flex / room + 1e-12))
    rows = np.arange(days.shape[0])[:, None]
    if nfull >= 24:
        return np.full(days.shape, 1.0)
    L[rows, order[:, :nfull]] = K
    rest = flex - nfull * room
    if rest > 1e-12:
        L[np.arange(days.shape[0]), order[:, nfull]] += rest
    return L


def _load_at(days: np.ndarray, lam: float, phi: float, h: float, p0: float) -> np.ndarray:
    """Inner Dinkelbach solution for fixed lambda: fill cheap hours, then place any unmet base work."""
    K = 1.0 + h
    base = 1.0 - phi
    cost = (1.0 - p0) * days - lam
    L = np.where(cost < 0, K, base)
    short = 24.0 - L.sum(axis=1)  # base work still to place (only on days with few cheap hours)
    need = short > 1e-12
    if need.any():
        # place the remaining flexible work in the cheapest not-yet-full hours (water-filling)
        for i in np.where(need)[0]:
            rem = short[i]
            for j in np.argsort(days[i], kind="stable"):
                if rem <= 1e-12:
                    break
                add = min(K - L[i, j], rem)
                L[i, j] += add
                rem -= add
    return L


@dataclass
class Outcome:
    E: float      # emissions, g per hour of the year (average)
    R: float      # work, units per hour (average)

    @property
    def sci(self) -> float:
        return self.E / self.R


def evaluate(days: np.ndarray, L: np.ndarray, h: float, p0: float, e: float) -> Outcome:
    K = 1.0 + h
    P = p0 * K + (1.0 - p0) * L
    E = float((days * P).sum() + e * K * days.size) / days.size
    return Outcome(E, float(L.sum()) / days.size)


def sci_optimal(ci, phi: float = 0.5, h: float = 0.42, p0: float = 0.0, e: float = 0.0,
                tol: float = 1e-9) -> tuple[float, np.ndarray]:
    """(lambda*, load) of the SCI-minimising schedule, by bisection on Dinkelbach's F(lambda)."""
    days = _days(ci)
    lo, hi = 0.0, float(days.max()) + e * (1.0 + h) / 1e-3 + 1.0

    def F(lam):
        L = _load_at(days, lam, phi, h, p0)
        o = evaluate(days, L, h, p0, e)
        return o.E - lam * o.R

    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    lam = 0.5 * (lo + hi)
    # evaluate the schedule just below the root: hours exactly at the threshold (ties, e.g. a
    # constant signal) are indifferent for the SCI and are left unfilled
    return lam, _load_at(days, lo - 1e-7, phi, h, p0)


def sci_bruteforce(ci, h: float = 0.42, p0: float = 0.0, e: float = 0.0) -> float:
    """Independent check (phi = 1, fully flexible base work is not needed): with every base hour at
    load 1 and filler only, scan all thresholds over the sorted hours and return the minimum SCI."""
    c = np.sort(np.asarray(ci, dtype=float)[: len(ci) // 24 * 24])
    T = c.size
    K = 1.0 + h
    E0 = float(c.sum() * (p0 * K + (1.0 - p0)) + e * K * T)
    cum = np.concatenate([[0.0], np.cumsum(c)])
    k = np.arange(T + 1)
    E = E0 + (1.0 - p0) * h * cum
    R = T + h * k
    return float((E / R).min())


def sci_lp(ci, phi: float, h: float, p0: float = 0.0, e: float = 0.0) -> float:
    """Independent check by LP (Charnes-Cooper): min E y s.t. R y = 1 over scaled loads, per-day windows."""
    from scipy.optimize import linprog
    from scipy.sparse import lil_matrix

    days = _days(ci)
    D, T = days.shape[0], days.size
    K = 1.0 + h
    c = days.ravel()
    # variables: z_t = L_t * y (T of them), y
    n = T + 1
    obj = np.zeros(n)
    obj[:T] = (1.0 - p0) * c
    obj[T] = p0 * K * c.sum() + e * K * T
    A_eq = np.zeros((1, n))
    A_eq[0, :T] = 1.0
    b_eq = [1.0]
    A_ub = lil_matrix((2 * T + D, n))
    b_ub = np.zeros(2 * T + D)
    for t in range(T):
        A_ub[t, t] = 1.0
        A_ub[t, T] = -K           # z_t <= K y
        A_ub[T + t, t] = -1.0
        A_ub[T + t, T] = 1.0 - phi  # z_t >= (1-phi) y
    for d in range(D):
        A_ub[2 * T + d, d * 24:(d + 1) * 24] = -1.0
        A_ub[2 * T + d, T] = 24.0   # sum_day z >= 24 y
    res = linprog(obj, A_ub=A_ub.tocsr(), b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=[(0, None)] * n, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    return float(res.fun)


def threshold_closed_form(ci, h: float, p0: float = 0.0, e: float = 0.0) -> float:
    """lambda* for the flat base load (phi = 0): root of
        T (pbar - lambda) + e K T = h sum_t (lambda - (1-p0) c_t)^+,  pbar = mean c (p0 K + 1 - p0).
    The 'water level' form of the marginal = average rule."""
    c = np.asarray(ci, dtype=float)[: len(ci) // 24 * 24]
    T, K = c.size, 1.0 + h
    const = float(c.sum() * (p0 * K + 1.0 - p0) + e * K * T)
    m = (1.0 - p0) * c

    def G(lam):
        return const - lam * T - h * np.clip(lam - m, 0, None).sum()

    lo, hi = 0.0, const / T + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if G(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def compare(ci, phi: float = 0.5, h: float = 0.42, p0: float = 0.0, e: float = 0.0,
            mci=None) -> dict:
    """Baseline (flat), total-emission-optimal shifting, and SCI-optimal schedules for one zone.

    mci: optional marginal signal on the same hours; the schedules are still chosen on ci,
    and the marginal emissions of each are reported (consequential view).
    """
    days = _days(ci)
    base_L = np.ones_like(days)
    sh_L = shift_load(days, phi, h)
    lam, sci_L = sci_optimal(ci, phi, h, p0, e)
    out = {}
    b = evaluate(days, base_L, h, p0, e)
    for name, L in (("base", base_L), ("shift", sh_L), ("sci", sci_L)):
        o = evaluate(days, L, h, p0, e)
        out[f"{name}_E"] = o.E
        out[f"{name}_R"] = o.R
        out[f"{name}_sci"] = o.sci
        out[f"{name}_dE_pct"] = 100.0 * (o.E / b.E - 1.0)
        out[f"{name}_dsci_pct"] = 100.0 * (o.sci / b.sci - 1.0)
        if mci is not None:
            md = _days(mci)
            out[f"{name}_mE"] = float((md * (p0 * (1 + h) + (1 - p0) * L)).sum()) / md.size
    if mci is not None:
        out["sci_dmE_pct"] = 100.0 * (out["sci_mE"] / out["base_mE"] - 1.0)
        out["shift_dmE_pct"] = 100.0 * (out["shift_mE"] / out["base_mE"] - 1.0)
    out["lambda"] = lam
    out["cbar"] = float(days.mean())
    out["filled_share"] = float(((1.0 - p0) * days < lam).mean())
    out["work_gain_pct"] = 100.0 * (out["sci_R"] - 1.0)
    # filler's own emissions per unit of filler, and the implicit subsidy per filler unit
    out["filler_intensity"] = (out["sci_E"] - out["base_E"]) / max(out["sci_R"] - 1.0, 1e-12)
    return out
