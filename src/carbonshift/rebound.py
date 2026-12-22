"""The discount is the emission: flexibility rewards and the rebound effect (F62).

Every carbon-aware model (Sukprasert et al.; F1-F61) holds the amount of work
fixed and asks when to run it. But flexibility is never free to the user: it
is bought, and the price providers actually pay for it is a discount (the
batch APIs: 50% off for a 24 h window, F61). A discount lowers the average
price of compute, and demand for compute is price elastic. Energy economics
calls what follows the rebound effect (Jevons 1865; Khazzoom 1980; Saunders
1992; Gillingham, Rapson & Wagner 2016): the induced work emits, and the
rebound ratio

    R = (E_after - E_claimed) / (E_blind - E_claimed)

is the share of the claimed saving that induced demand takes back (R > 1 is
'backfire': the offer raises emissions).

Setting (as waterfill / internal_signal): mean load 1 before the offer,
flat inflexible base 1 - phi, flexible share phi that may move anywhere within
its day, hourly draw capped at `cap` (None = uncapped). The flexible share is
offered discount d; demand has constant elasticity eta (> 0 means demand rises
as price falls). Two demand models:

* 'proportional': total demand responds to the average price, which falls by
  phi*d, so Q = (1 - phi d)^(-eta) and the induced work has the same mix;
* 'batch': only flexible demand responds, to its own price, which falls by d:
  phi_new = phi (1 - d)^(-eta), the inflexible base is unchanged.

Three capacity modes: 'uncapped'; 'scaled' (capacity grows with demand, cap
per unit of load fixed); 'fixed' (the absolute cap stays, induced work eats the
headroom; infeasible when demand exceeds it).

Closed form ('proportional', uncapped or scaled): the LP is homogeneous in
load (F21), so E_after = Q E_claimed and the offer cuts emissions iff

    eta < eta* = ln(1 / (1 - s)) / ln(1 / (1 - phi d)),

s the relative saving the scheduler claims. The largest carbon-neutral
discount at elasticity eta is d_max = (1 - (1 - s)^(1/eta)) / phi.

Remedy (market design): a revenue-neutral flexibility tariff rebates the
flexible share d and surcharges the inflexible share u = phi d / (1 - phi);
the average price is unchanged, so to first order no work is induced.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from carbonshift.internal_signal import _days, facility_emissions

BATCH_DISCOUNT = 0.5

# Price elasticities of demand for LLM inference, as reported (absolute values).
ELASTICITY_EVIDENCE = {
    "Demirer et al. 2025 (OpenRouter/Azure, short run)": 1.0,
    "OpenRouter quarterly, Q4 2025": 1.2,
    "OpenRouter quarterly, Q1 2025": 5.4,
}


def induced_growth(eta: float, price_drop: float) -> float:
    """Relative demand growth for a price fall `price_drop` at constant elasticity eta."""
    if not 0.0 <= price_drop < 1.0:
        raise ValueError("price_drop must be in [0, 1)")
    return (1.0 - price_drop) ** (-eta) - 1.0


def blind_emissions(ci, Q: float = 1.0) -> float:
    """Run-on-arrival emissions of a flat load Q (days trimmed as in facility_emissions)."""
    return float(Q * _days(ci).sum())


def _uncapped(phi: float) -> float:
    return 1.0 + 24.0 * phi + 1.0  # room >= the whole day's flexible work in one hour


def shifted_emissions(ci, phi: float, Q: float = 1.0, cap: float | None = None,
                      cap_mode: str = "scaled") -> float:
    """Emissions of the carbon-optimal (daily water-filling) schedule for total load Q with
    flexible share phi. `cap` is per unit of the *original* load (1 + h)."""
    if cap is None or cap_mode == "uncapped":
        return Q * facility_emissions(ci, phi, _uncapped(phi))
    if cap_mode == "scaled":
        return Q * facility_emissions(ci, phi, cap)
    if cap_mode == "fixed":
        c = cap / Q
        if c < 1.0 - 1e-12:
            raise ValueError("infeasible: induced demand exceeds the fixed cap")
        if c - 1.0 < 1e-12:  # no headroom left: nothing moves
            return blind_emissions(ci, Q)
        return Q * facility_emissions(ci, phi, c)
    raise ValueError(f"unknown cap_mode {cap_mode!r}")


@dataclass(frozen=True)
class Offer:
    blind: float      # emissions before the offer, run on arrival
    claimed: float    # shifted, demand held fixed (what the field reports)
    after: float      # shifted, demand after the discount
    growth: float     # induced growth of total work

    @property
    def claimed_saving(self) -> float:
        return 1.0 - self.claimed / self.blind

    @property
    def net_change(self) -> float:
        """Relative change in emissions vs before the offer (> 0: the offer raises emissions)."""
        return self.after / self.blind - 1.0

    @property
    def rebound(self) -> float:
        d = self.blind - self.claimed
        return (self.after - self.claimed) / d if d > 0 else np.inf


def offer(ci, phi: float, d: float, eta: float, cap: float | None = None,
          cap_mode: str = "scaled", demand: str = "proportional") -> Offer:
    blind = blind_emissions(ci)
    claimed = shifted_emissions(ci, phi, 1.0, cap, cap_mode)
    if demand == "proportional":
        Q = 1.0 + induced_growth(eta, phi * d)
        after = shifted_emissions(ci, phi, Q, cap, cap_mode)
    elif demand == "batch":
        phi_new = phi * (1.0 + induced_growth(eta, d))
        Q = 1.0 - phi + phi_new
        after = shifted_emissions(ci, phi_new / Q, Q, cap, cap_mode)
    else:
        raise ValueError(f"unknown demand model {demand!r}")
    return Offer(blind=blind, claimed=claimed, after=after, growth=Q - 1.0)


def breakeven_eta_closed(s: float, phi: float, d: float) -> float:
    """eta* for the proportional model with homogeneous capacity (uncapped or scaled)."""
    if s <= 0:
        return 0.0
    return float(np.log(1.0 / (1.0 - s)) / np.log(1.0 / (1.0 - phi * d)))


def breakeven_eta(ci, phi: float, d: float, cap: float | None = None, cap_mode: str = "scaled",
                  demand: str = "proportional", hi: float = 50.0, tol: float = 1e-7) -> float:
    """Numerical eta* (net change = 0) by bisection; inf if the offer never backfires up to `hi`
    or demand becomes infeasible first (fixed cap), 0 if it backfires at any eta > 0."""
    def f(eta: float) -> float:
        try:
            return offer(ci, phi, d, eta, cap, cap_mode, demand).net_change
        except ValueError:
            return np.nan

    if f(0.0) >= 0:
        return 0.0
    lo, h = 0.0, hi
    fh = f(h)
    while np.isnan(fh) and h - lo > tol:  # shrink to the feasible range
        h = (lo + h) / 2.0
        fh = f(h)
    if np.isnan(fh) or fh < 0:
        return np.inf
    while h - lo > tol:
        m = (lo + h) / 2.0
        fm = f(m)
        if np.isnan(fm) or fm >= 0:
            h = m
        else:
            lo = m
    return (lo + h) / 2.0


def carbon_neutral_discount(s: float, phi: float, eta: float) -> float:
    """Largest discount on the flexible share that does not raise emissions (proportional model)."""
    if eta <= 0:
        return 1.0
    return float(min(1.0, (1.0 - (1.0 - s) ** (1.0 / eta)) / phi))


def revenue_neutral_surcharge(phi: float, d: float) -> float:
    """Surcharge on inflexible work that keeps the average price unchanged."""
    return phi * d / (1.0 - phi)


def marginal_intensity_of_flex(ci, phi: float, cap: float | None = None) -> float:
    """Mean carbon of one more unit of flexible work: the daily minimum when uncapped, the
    day's water level under a cap (F46). Grams per kWh."""
    days = _days(ci)
    if cap is None:
        return float(days.min(axis=1).mean())
    from carbonshift.internal_signal import water_level
    lam = water_level(ci, phi, cap)
    lam = np.where(np.isfinite(lam), lam, days.min(axis=1))
    return float(lam.mean())
