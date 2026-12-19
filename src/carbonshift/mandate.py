"""The target eats the saving: under a binding clean-energy target, shifting saves money, not carbon (F59).

F49 (crowd-in) found that where solar is built by *free entry*, a carbon-aware fleet that
absorbs curtailment raises the value of the next panel and its long-run saving is 9-16x the
short-run one. Most clean capacity is not built by free entry. It is built to meet a
*quantity target*: a renewable portfolio standard (a share of annual load), or an
integrated-resource-plan emissions target (the CPUC plans procurement to a 25 MMT 2035
electric-sector cap), or a national share (EU RED III, 42.5% by 2030). Environmental
economics calls this the overlapping-policy (waterbed) problem: under a binding quantity
instrument a voluntary action does not add to the outcome, it lowers the cost of
compliance (Goulder & Stavins 2011; for voluntary green tariffs under an RPS, the CESA and
NC State analyses). F31 showed the waterbed for an emissions-trading cap. This module
shows it for the planning target, where the channel is curtailment, the very channel on
which the case for carbon-aware computing rests (F24).

Model: the F49 CAISO net-load-floor setting (``crowd_in.caiso_arrays`` / ``gas_closed``).
The planner builds solar k x (today's profile) until the target is met. With gas the only
displaceable supply and load unchanged by shifting, an RPS share target (delivered clean
energy >= s x load) and an emissions target (gas <= Gamma) are the same constraint,
gas(k) <= Gamma. Gamma is the flat world's gas at the mandated build k_m. With merchant
entry at threshold u* as well, the build is the larger of the two:

    k_f = max(k_m, kfree_f),       k_s = max(kT_s(Gamma), kfree_s),
    SR  = gas_f(k_f) - gas_s(k_f)  (solar fixed),   LR = gas_f(k_f) - gas_s(k_s).

Theorem (target regime): if the target binds in both worlds (k_f = k_m, k_s = kT_s), then
gas_s(k_s) = Gamma = gas_f(k_f), so LR = 0 exactly, and the fleet crowds *out* solar:

    SR = integral_{kT_s}^{k_m} nu_s(k) SOL dk   =>   dSOL = (k_m - kT_s) SOL = SR / nu_bar,

nu_s(k) the useful (non-curtailed) share of the marginal panel with the shifted fleet,
nu_bar its average over [kT_s, k_m]. Each MWh of gas the scheduler avoids in the short run
cancels 1/nu_bar >= 1 MWh of planned solar output, and the claimed tonne becomes a
procurement saving of LCOE / (nu_bar x m_gas) dollars per tonne paid to ratepayers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from carbonshift import crowd_in as ci


def target_k(S, G, sol, P, phi, cap, gamma, shifted, k_lo=-1.0, k_hi=6.0, tol=1e-7, gas=None):
    """Smallest build k in [k_lo, k_hi] with gas(k) <= gamma (gas is non-increasing in k)."""
    g = gas or (lambda k: ci.gas_closed(S, G, k * sol, P, phi, cap, shifted))
    if g(k_lo) <= gamma:
        return k_lo
    if g(k_hi) > gamma:
        return k_hi
    lo, hi = k_lo, k_hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if g(mid) <= gamma else (mid, hi)
    return hi


def free_entry_k(S, G, sol, P, phi, cap, u_star, shifted, k_lo=-1.0, k_hi=6.0, tol=1e-7):
    """Free-entry build: root of useful(k) = u* on [k_lo, k_hi] (unlike ``crowd_in.k_star_root``, k may be < 0)."""
    f = lambda k: ci.marginal_useful(S, G, sol, P, phi, cap, k, shifted) - u_star  # noqa: E731
    if f(k_lo) <= 0:
        return k_lo
    if f(k_hi) > 0:
        return k_hi
    lo, hi = k_lo, k_hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


@dataclass
class Mandate:
    k_m: float
    u_star: float  # merchant threshold (nan = no merchant entry)
    k_flat: float
    k_shift: float
    regime_flat: str  # 'target' or 'merchant'
    regime_shift: str
    short_run: float  # MWh gas avoided, solar fixed at k_flat
    long_run: float  # MWh gas avoided, solar re-planned
    crowd_out_mwh: float  # planned solar output not built (k_flat - k_shift) x SOL; negative = crowd-in
    nu_bar: float  # SR / crowd_out in the target regime (average useful share of the cancelled solar)

    @property
    def additionality(self) -> float:
        return self.long_run / self.short_run if self.short_run else float("nan")


def mandate_long_run(S, G, sol, P, phi, cap, k_m, u_star=float("nan"), tol=1e-7) -> Mandate:
    """Short- and long-run saving of a carbon-aware fleet when solar is built to a target (and/or by free entry)."""
    SOL = float(np.asarray(sol).sum())
    gf = lambda k: ci.gas_closed(S, G, k * sol, P, phi, cap, False)  # noqa: E731
    gs = lambda k: ci.gas_closed(S, G, k * sol, P, phi, cap, True)  # noqa: E731
    gamma = gf(k_m)
    kfree_f = kfree_s = -np.inf
    if np.isfinite(u_star):
        kfree_f = free_entry_k(S, G, sol, P, phi, cap, u_star, False, tol=tol)
        kfree_s = free_entry_k(S, G, sol, P, phi, cap, u_star, True, tol=tol)
    kt_s = target_k(S, G, sol, P, phi, cap, gamma, True, tol=tol, gas=gs)
    k_f, k_s = max(k_m, kfree_f), max(kt_s, kfree_s)
    reg_f = "target" if k_m >= kfree_f else "merchant"
    reg_s = "target" if kt_s >= kfree_s else "merchant"
    sr = gf(k_f) - gs(k_f)
    lr = gf(k_f) - gs(k_s)
    dsol = (k_f - k_s) * SOL
    nu = sr / dsol if (reg_f == reg_s == "target" and dsol > 0) else float("nan")
    return Mandate(k_m, u_star, k_f, k_s, reg_f, reg_s, sr, lr, dsol, nu)


def crowd_out_integral(S, G, sol, P, phi, cap, k_lo, k_hi, n=41, dk=1e-5):
    """Independent re-derivation of SR in the target regime: integral of nu_s(k) SOL dk over [k_lo, k_hi]."""
    SOL = float(np.asarray(sol).sum())
    kk = np.linspace(k_lo, k_hi, n)
    nu = np.array([ci.marginal_useful(S, G, sol, P, phi, cap, k, True, dk=dk) for k in kk])
    return float(np.trapezoid(nu, kk) * SOL), nu


def dividend_per_tonne(lcoe_usd_mwh, nu_bar, m_gas_g_kwh=490.0):
    """Ratepayer procurement saving per short-run tonne claimed: LCOE / (nu_bar x m_gas) in $/t."""
    return lcoe_usd_mwh / (nu_bar * m_gas_g_kwh / 1000.0)
