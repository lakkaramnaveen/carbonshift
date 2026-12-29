"""Who waits? Carbon-aware delay is a time-zone tax, and repealing it is cheap (F69).

Every carbon-aware model reports one mean delay (F37: half the slack). But a provider
region serves users in many time zones, and users submit flexible work in *their*
working hours. Under a rolling slack S a job submitted at UTC hour s runs in the
cleanest hour of [s, s + S]; its wait depends only on *when* it was submitted relative
to the region's clean window. On a clock-like grid (trough at region-local hour h*)
work submitted at region-local hour h waits about (h* - h) mod 24, so a user group
whose working day sits just after the trough waits most of the slack, and the group
whose working day ends at the trough waits almost nothing. Delay is allocated by
longitude: an incidence question (who bears the cost) that the mean hides.

Model (uncapped, as F67 measured that at the real movable share power does not bind):
arrivals a^g_s of user group g (office hours 09-17 in the group's local time, a
UTC offset delta_g from the region), rolling slack S, signal c_t (UTC hours).

* Carbon-optimal schedule: each arrival runs at k*(s) = argmin_{0<=k<=S} c_{s+k}
  (earliest on ties). Group g's mean delay D_g and saving per kWh s_g follow.
* Fair schedule: the same LP with one extra constraint per group, D_g <= D_bar (the
  fleet-average delay of the carbon-optimal schedule). The groups decouple, and each
  is an LP with a single coupling constraint, so by Lagrangian duality its optimum is
  k(s; mu) = argmin_k c_{s+k} + mu k, mixed between the two minimisers that bracket
  the breakpoint mu* (``capped_group``). Re-derived by a direct LP (``lp_group``).
* Price of fairness (Bertsimas, Farias & Trichakis 2011): 1 - sum_g S_g^fair /
  sum_g S_g^opt.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import sparse
from scipy.optimize import linprog

T = 24
OFFICE = (9, 17)


def office_arrivals(n_hours: int, user_offset: int, hours: tuple[int, int] = OFFICE) -> np.ndarray:
    """1 in UTC hours that fall in the user group's local office hours, else 0.

    ``user_offset`` converts UTC to the group's local time. The series starts at 00 UTC.
    """
    local = (np.arange(n_hours) + user_offset) % T
    lo, hi = hours
    return ((local >= lo) & (local < hi)).astype(float)


def windows(ci: np.ndarray, slack: int) -> np.ndarray:
    """(n - slack, slack + 1) array: row s holds c_s ... c_{s+slack}."""
    return sliding_window_view(np.asarray(ci, dtype=float), slack + 1)


def choice(win: np.ndarray, mu: float) -> np.ndarray:
    """Wait k*(s) = argmin_k c_{s+k} + mu k, earliest on ties (mu = 0: carbon-optimal)."""
    k = np.arange(win.shape[1])
    return np.argmin(win + mu * k, axis=1)


@dataclass
class GroupResult:
    delay: float       # mean wait, hours (arrival-weighted)
    saving: float      # g CO2 per kWh of the group's flexible work
    base: float        # g CO2 per kWh if run on arrival


def _stats(win: np.ndarray, a: np.ndarray, k: np.ndarray) -> tuple[float, float]:
    w = a / a.sum()
    rows = np.arange(len(k))
    return float(w @ k), float(w @ (win[:, 0] - win[rows, k]))


def group_stats(win: np.ndarray, a: np.ndarray, mu: float = 0.0) -> GroupResult:
    a = np.asarray(a, dtype=float)[: win.shape[0]]
    k = choice(win, mu)
    d, s = _stats(win, a, k)
    return GroupResult(d, s, float((a / a.sum()) @ win[:, 0]))


def capped_group(win: np.ndarray, a: np.ndarray, dmax: float, iters: int = 80) -> GroupResult:
    """Carbon-minimal schedule of one group subject to mean delay <= dmax (exact LP optimum).

    Lagrangian: wait argmin_k c_{s+k} + mu k. D(mu) is a non-increasing step function;
    bisection brackets the breakpoint mu* and the two bracketing minimisers are mixed so
    that the constraint holds with equality (LP with one side constraint).
    """
    a = np.asarray(a, dtype=float)[: win.shape[0]]
    base = float((a / a.sum()) @ win[:, 0])
    d0, s0 = _stats(win, a, choice(win, 0.0))
    if d0 <= dmax + 1e-12:
        return GroupResult(d0, s0, base)
    lo, hi = 0.0, float(np.ptp(win)) + 1.0          # D(hi) = 0 <= dmax
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _stats(win, a, choice(win, mid))[0] > dmax:
            lo = mid
        else:
            hi = mid
    dl, sl = _stats(win, a, choice(win, lo))
    dh, sh = _stats(win, a, choice(win, hi))
    theta = 1.0 if dl == dh else (dmax - dh) / (dl - dh)
    return GroupResult(theta * dl + (1 - theta) * dh, theta * sl + (1 - theta) * sh, base)


def lp_group(win: np.ndarray, a: np.ndarray, dmax: float | None) -> GroupResult:
    """Independent check: the same problem as an explicit transport LP (HiGHS)."""
    a = np.asarray(a, dtype=float)[: win.shape[0]]
    idx = np.flatnonzero(a > 0)
    m, K = len(idx), win.shape[1]
    cost = (win[idx] * a[idx, None]).ravel()
    kk = np.tile(np.arange(K), m)
    rows = np.repeat(np.arange(m), K)
    A_eq = sparse.csr_matrix((np.ones(m * K), (rows, np.arange(m * K))), shape=(m, m * K))
    b_eq = np.ones(m)                                  # x_{s,k}: share of arrival s waiting k
    kw = {}
    if dmax is not None:
        kw = dict(A_ub=sparse.csr_matrix((kk * np.repeat(a[idx], K))[None, :]),
                  b_ub=[dmax * a[idx].sum()])
    res = linprog(cost, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs", **kw)
    x = res.x.reshape(m, K)
    w = a[idx] / a[idx].sum()
    delay = float(w @ (x @ np.arange(K)))
    run = float(w @ (x * win[idx]).sum(axis=1))
    base = float(w @ win[idx, 0])
    return GroupResult(delay, base - run, base)


@dataclass
class ZoneResult:
    deltas: np.ndarray          # user offset minus region offset, hours
    delay_opt: np.ndarray       # per-group mean wait, carbon-optimal
    saving_opt: np.ndarray      # per-group g/kWh, carbon-optimal
    delay_fair: np.ndarray
    saving_fair: np.ndarray
    base: np.ndarray
    dbar: float

    @property
    def price_of_fairness(self) -> float:
        tot = self.saving_opt.sum()
        return float(1 - self.saving_fair.sum() / tot) if tot > 0 else np.nan

    @property
    def delay_ratio(self) -> float:
        """Longest group wait over the fleet-average wait (1 = everyone waits the same)."""
        return float(self.delay_opt.max() / self.dbar) if self.dbar > 0 else np.nan

    @property
    def delay_cut(self) -> float:
        """Share of the fleet's waiting removed by the fairness constraint."""
        return float(1 - self.delay_fair.mean() / self.dbar) if self.dbar > 0 else np.nan


def zone(ci: np.ndarray, region_offset: int, slack: int = 24,
         deltas=tuple(range(-11, 13)), hours=OFFICE) -> ZoneResult:
    """Per-time-zone delay and saving for one region, carbon-optimal vs delay-capped."""
    win = windows(ci, slack)
    n = win.shape[0]
    deltas = np.asarray(deltas)
    arr = [office_arrivals(n, region_offset + int(d), hours) for d in deltas]
    opt = [group_stats(win, a) for a in arr]
    dbar = float(np.mean([g.delay for g in opt]))
    fair = [capped_group(win, a, dbar) for a in arr]
    return ZoneResult(deltas, np.array([g.delay for g in opt]), np.array([g.saving for g in opt]),
                      np.array([g.delay for g in fair]), np.array([g.saving for g in fair]),
                      np.array([g.base for g in opt]), dbar)


def clock_delay(ci: np.ndarray, region_offset: int, deltas=tuple(range(-11, 13)),
                hours=OFFICE) -> np.ndarray:
    """Second derivation: the clock law. With the region's mean-day trough at local hour
    h*, a job submitted at region-local hour h waits (h* - h) mod 24; average over the
    group's office hours. No schedule is solved."""
    ci = np.asarray(ci, dtype=float)
    n = len(ci) // T * T
    prof = ci[:n].reshape(-1, T).mean(axis=0)              # by UTC hour
    h_star = (int(np.argmin(prof)) + region_offset) % T    # region-local trough
    out = []
    for d in deltas:
        lo, hi = hours
        user_local = np.arange(lo, hi)
        region_local = user_local - d
        out.append(float(np.mean((h_star - region_local) % T)))
    return np.array(out)


def clock_saving(ci: np.ndarray, region_offset: int, deltas=tuple(range(-11, 13)),
                 hours=OFFICE) -> np.ndarray:
    """Second derivation of the per-group saving: the mean-day profile alone. A group's
    work is submitted at its office hours and moved to the mean day's cleanest hour, so
    it saves mean(profile over its office hours) - min(profile). No schedule is solved;
    the day-to-day part of the saving is left out, so this is a floor on the dispersion's
    denominator, not a fit."""
    ci = np.asarray(ci, dtype=float)
    n = len(ci) // T * T
    prof = ci[:n].reshape(-1, T).mean(axis=0)               # by UTC hour
    out = []
    for d in deltas:
        lo, hi = hours
        utc = (np.arange(lo, hi) - (region_offset + int(d))) % T
        out.append(float(prof[utc].mean() - prof.min()))
    return np.array(out)


def priced_fleet(ci: np.ndarray, region_offset: int, keep: float, slack: int = 24,
                 deltas=tuple(range(-11, 13)), hours=OFFICE, iters: int = 60) -> tuple[float, np.ndarray, np.ndarray]:
    """One delay price mu for every group (F37's tilted schedule), set so that the fleet
    keeps ``keep`` of its carbon-optimal saving. Returns mu and per-group (delay, saving)."""
    win = windows(ci, slack)
    n = win.shape[0]
    arr = [office_arrivals(n, region_offset + int(d), hours) for d in deltas]

    def at(mu):
        k = choice(win, mu)
        st = np.array([_stats(win, a[:n], k) for a in arr])
        return st[:, 0], st[:, 1]

    d0, s0 = at(0.0)
    target = keep * s0.sum()
    lo, hi = 0.0, float(np.ptp(win)) + 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if at(mid)[1].sum() >= target:
            lo = mid
        else:
            hi = mid
    d, s = at(lo)
    return lo, d, s
