"""The bill sets the cap: demand charges and carbon-aware shifting (F51).

Every carbon-aware shifting study (this repository's F3-F50 included) treats the
facility's electrical rating as the cap and its spare headroom as free. A large
customer's electricity bill says otherwise. Commercial and industrial tariffs
charge D $/kW-month on the highest 15-minute demand of the billing month (the
"maximum demand" or non-coincident demand charge). Water-filling (F21) uses
headroom by raising the facility's draw in the clean hours, so it raises that
monthly maximum one for one, and the operator pays for it whether or not the
rating allows it.

Model (as facility.capped_shift): mean load 1 kW, flexible share phi, slack s,
hourly load shape b_t (mean 1), base (1 - phi) b_t, flexible arrivals phi b_t,
hourly draw x_t = base_t + y_t <= rated. A cost-minimising operator with carbon
price p ($/t) and demand charge D ($/kW-month) solves the LP

    min  p * 1e-6 * sum_t c_t x_t + D * sum_m P_m        s.t.  x_t <= P_m(t) <= rated,

(plus the cumulative-flow constraints of capped_shift). A peak-window demand
charge D_w applies the same max only over a fixed clock window (e.g. 16-21 local).

Headroom law. Paying for one more kW of monthly peak buys that kW in every hour
of the month, so (envelope theorem) the cost-minimising headroom h* solves

    v(h*) = 12 D / (1e-6 p),

v(h) the annual carbon value of a kW of headroom (F7's shadow price, the sum of
the hourly LP duals; F21's water-filling value per calendar day). Two regimes:
the *average* price of the carbon-only schedule's headroom is 12 D h / S(h), and
the first kW, worth v(0+), is worth more than the calendar-day value
8760 * E_day[max - mean] because at small h the virtual battery plans over a
horizon s*phi/h longer than a day (F22), so the day-block value is a lower bound. Under a peak-window charge the
carbon schedule raises the billed window peak only if it draws extra power
inside the window, which in solar grids (clean hours at midday) it does not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from .facility import _cumulative_bounds, capped_shift

HOURS_PER_YEAR = 8760


@dataclass(frozen=True)
class BilledResult:
    baseline_g: float       # g per kWh of mean load, run on arrival
    optimised_g: float      # g per kWh of mean load, chosen schedule
    draw: np.ndarray        # hourly draw (kW, mean load 1)
    demand_bill: float      # $/yr per kW of mean load (all-hours + window charges)
    natural_bill: float     # same tariff on the run-on-arrival draw

    @property
    def saving_g(self) -> float:
        return self.baseline_g - self.optimised_g

    @property
    def extra_bill(self) -> float:
        return self.demand_bill - self.natural_bill

    @property
    def saving_t_per_year(self) -> float:
        """Tonnes CO2 per year per kW of mean load."""
        return self.saving_g * HOURS_PER_YEAR / 1e6


def month_index(index: pd.DatetimeIndex) -> np.ndarray:
    """0-based billing-month label per hour (calendar months of the index)."""
    p = index.to_period("M")
    return np.asarray(pd.factorize(p)[0])


def demand_bill(draw: np.ndarray, months: np.ndarray, D: float, Dw: float = 0.0,
                window: np.ndarray | None = None) -> float:
    """Demand charges ($/yr) for an hourly draw: D on each month's max, Dw on each month's in-window max."""
    s = pd.Series(np.asarray(draw, dtype=float))
    bill = D * s.groupby(months).max().sum()
    if Dw and window is not None:
        w = np.asarray(window, dtype=bool)
        bill += Dw * s[w].groupby(months[w]).max().reindex(np.unique(months), fill_value=0.0).sum()
    return float(bill)


def natural_peak_cap(load: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Hourly cap equal to the natural (run-on-arrival) monthly peak: the bill-neutral cap."""
    s = pd.Series(np.asarray(load, dtype=float))
    return s.groupby(months).transform("max").to_numpy()


def bill_neutral_shift(ci, phi: float, slack: int, months: np.ndarray, load=None, rated: float = np.inf):
    """Carbon-optimal schedule that never raises any month's peak demand above its natural value."""
    L = len(ci)
    shape = np.ones(L) if load is None else np.asarray(load, dtype=float)
    cap = np.minimum(natural_peak_cap(shape, months), rated)
    return capped_shift(ci, phi, cap, slack, load=None if load is None else shape)


def billed_shift(ci, phi: float, slack: int, months: np.ndarray, price: float, D: float,
                 rated: float, load=None, Dw: float = 0.0, window=None,
                 delay_eps: float = 1e-9) -> BilledResult:
    """Cost-minimising schedule under carbon price ``price`` ($/t) and demand charges.

    ``D``: $/kW-month on each month's maximum hourly draw. ``Dw``: $/kW-month on each
    month's maximum draw inside ``window`` (boolean per hour). ``delay_eps`` ($ per
    kWh-hour of backlog) breaks ties toward running early, so a pure bill-minimiser
    (price 0) is a well-defined, lazy-free operator.
    """
    ci = np.asarray(ci, dtype=float)
    L = len(ci)
    shape = np.ones(L) if load is None else np.asarray(load, dtype=float)
    base = (1.0 - phi) * shape
    arrivals = phi * shape
    lo, hi = _cumulative_bounds(arrivals, slack)
    months = np.asarray(months)
    M = int(months.max()) + 1
    w = np.zeros(L, dtype=bool) if window is None else np.asarray(window, dtype=bool)
    use_w = bool(Dw) and w.any()
    nP = M * (2 if use_w else 1)

    # Variables: Y_0..Y_{L-1} (cumulative flexible energy), P_0..P_{M-1} (monthly max), [Pw_0..Pw_{M-1}].
    cy = price * 1e-6 * (ci - np.append(ci[1:], 0.0)) - delay_eps  # sum c_t y_t via summation by parts
    cP = np.full(M, D, dtype=float)
    c = np.concatenate([cy, cP] + ([np.full(M, Dw, dtype=float)] if use_w else []))

    Dm = sparse.diags([np.ones(L), -np.ones(L - 1)], [0, -1], format="csr")  # (Dm Y)_t = y_t
    Mt = sparse.csr_matrix((np.ones(L), (np.arange(L), months)), shape=(L, M))
    blocks = [[Dm, -Mt] + ([sparse.csr_matrix((L, M))] if use_w else [])]   # y_t - P_m <= -base_t
    rhs = [-base]
    if use_w:
        idx = np.flatnonzero(w)
        Mw = sparse.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), months[idx])), shape=(len(idx), M))
        blocks.append([Dm[idx], sparse.csr_matrix((len(idx), M)), -Mw])     # y_t - Pw_m <= -base_t, t in window
        rhs.append(-base[idx])
    zP = sparse.csr_matrix((L, nP))
    blocks.append([-Dm, zP[:, :M]] + ([zP[:, M:]] if use_w else []))         # y_t >= 0
    rhs.append(np.zeros(L))
    A = sparse.vstack([sparse.hstack(b) for b in blocks], format="csr")
    b = np.concatenate(rhs)
    bounds = np.vstack([np.column_stack([lo, hi]),
                        np.column_stack([np.zeros(nP), np.full(nP, rated)])])
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"LP failed: {res.message}")
    # Polish: with the billed peaks fixed at the LP's choice, re-solve for carbon alone (objective
    # in grams). The joint objective mixes $ and g, so solver tolerance can leave grams on the table.
    # Peaks may sit below the load in a month: the virtual battery (F22) carries up to s*phi of
    # backlog across a month boundary, which arbitrages month lengths in the bill.
    if price > 0:
        pk = res.x[L:L + nP]
        fixed = np.vstack([np.column_stack([lo, hi]), np.column_stack([pk, pk + 1e-9])])
        c2 = np.concatenate([(ci - np.append(ci[1:], 0.0)) - delay_eps * 1e-3, np.zeros(nP)])
        res2 = linprog(c2, A_ub=A, b_ub=b, bounds=fixed, method="highs")
        if res2.status == 0:
            res = res2
    y = np.diff(res.x[:L], prepend=0.0)
    draw = base + y
    baseline = float((ci * shape).sum() / L)
    optimised = float((ci * draw).sum() / L)
    return BilledResult(baseline, optimised, draw,
                        demand_bill(draw, months, D, Dw, w), demand_bill(shape, months, D, Dw, w))


def first_kw_value(ci: np.ndarray) -> float:
    """Calendar-day value (g/yr) of the first kW of headroom over a flat load: 8760 * mean daily (max - mean).

    A lower bound on the LP's v(0+), which plans over horizons longer than a day.
    """
    days = np.asarray(ci, dtype=float)[: len(ci) // 24 * 24].reshape(-1, 24)
    return float(HOURS_PER_YEAR * (days.max(axis=1) - days.mean(axis=1)).mean())


def breakeven_price(ci: np.ndarray, D: float) -> float:
    """Day-block break-even carbon price ($/t) for the first kW of headroom (an upper bound on the LP's)."""
    v = first_kw_value(ci)
    return float(np.inf) if v <= 0 else 12.0 * D / (v / 1e6)


def implied_price(saving_g: float, extra_bill: float) -> float:
    """$/t of CO2 implied by paying ``extra_bill`` ($/yr per kW mean) to save ``saving_g`` (g/kWh mean)."""
    t = saving_g * HOURS_PER_YEAR / 1e6
    return float(np.inf) if t <= 0 else extra_bill / t


def optimal_headroom_law(ci: np.ndarray, phi: float, price: float, D: float, rated: float) -> tuple[float, float]:
    """Closed-form route (no LP): headroom h* where the water-filling value equals 12 D / price.

    Returns (h*, saving g/kWh of mean load from calendar-day water-filling at h*).
    """
    from .waterfill import saving_waterfill, value_waterfill

    hmax = rated - 1.0
    if price <= 0:
        return 0.0, 0.0
    target = 12.0 * D * 1e6 / price  # g per kW-year
    if D <= 0 or value_waterfill(ci, phi, rated) >= target:
        return hmax, saving_waterfill(ci, phi, rated)
    lo, hi = 1e-6, hmax
    if value_waterfill(ci, phi, 1.0 + lo) < target:
        return 0.0, 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if value_waterfill(ci, phi, 1.0 + mid) >= target:
            lo = mid
        else:
            hi = mid
    return lo, saving_waterfill(ci, phi, 1.0 + lo)
