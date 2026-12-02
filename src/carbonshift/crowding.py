"""The counterfactual battery: carbon-aware shifting under free entry of grid storage (F40).

F32 asked what a carbon-aware scheduler saves on a grid that *already has* batteries.
This module asks the long-run question of power-systems economics: what does it save
once the grid's storage *investment* responds to it? F22 showed that capped flexible
load is a battery. If grid storage is built by free entry (or by a cost-minimising
planner), storage is added until the last kWh of capacity is worth its annual cost,
i.e. until it displaces N* MWh of gas per MWh of capacity per year (N* = annualised
cost / value of a displaced MWh, in equivalent full cycles). A data-centre fleet that
starts shifting lowers the value of storage, so less storage is built.

Notation (all in MWh of gas, the F24/F32 CAISO model: curtailed renewables are free,
otherwise a constant gas margin): gas_f(K), gas_s(K) are the gas burnt over a year with
K MWh of extra 4 h storage and a flat (f) or shifted (s) fleet. The planner's cost in
gas-equivalent units is W(K) = gas(K) + N* K, minimised at K*_f, K*_s.

    short-run saving  SR = gas_f(K*_f) - gas_s(K*_f)       (storage held fixed: F32)
    long-run saving   LR = gas_f(K*_f) - gas_s(K*_s)       (storage re-optimised)
    crowding out      dK = K*_f - K*_s

Identity (exact, from the definitions plus W_s(K*_s) <= W_s(K*_f)):

    LR = [W_f(K*_f) - W_s(K*_s)] - N* dK  >=  SR - N* dK,

and, by the envelope theorem, W_f(K*_f) - W_s(K*_s) = SR to first order, so the
long-run carbon saving is the short-run saving *minus the carbon the crowded-out
storage would have saved*. If the virtual battery were a perfect substitute for
grid storage (gas_s(K) = gas_f(K + B) for some B), then K*_s = K*_f - B and LR = 0
exactly: all of the shift's value is the storage nobody has to build, none of it is
carbon. The residual LR measures how *imperfect* a substitute flexible compute is
(it is lossless, which a real battery is not, and it is limited by the facility cap).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from carbonshift import storage_competition as sc

H = 24


def _gas_point(args):
    S, G, P, phi, cap, eb, eta, duration, shifted, method = args
    if method == "lp":
        return sc.fleet_year(S, G, P, phi, cap, eb / duration, eb, eta, shifted=shifted)
    return greedy_gas(S, G, P, phi, cap, eb / duration, eb, eta, shifted=shifted)


def gas_curve(S, G, P, phi, cap, eta, ebs, duration=4.0, shifted=True, method="lp", workers=1):
    """Gas burnt (MWh / year, relative to no new load) for each extra-storage size in ``ebs`` (MWh)."""
    jobs = [(S, G, P, phi, cap, float(e), eta, duration, shifted, method) for e in ebs]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            return np.array(list(ex.map(_gas_point, jobs)))
    return np.array([_gas_point(j) for j in jobs])


def greedy_gas(S, G, P, phi, cap, Pb, Eb, eta, shifted=True):
    """Independent no-LP estimate of the gas change (MWh) of adding the fleet plus storage.

    Gas change = fleet energy - surplus absorbed by the fleet - eta x surplus the extra
    battery absorbs (the battery's discharge always finds gas to displace: the
    approximation of ``storage_competition.greedy_saving``). Days start with an empty
    battery. Surplus left by the fleet is charged up to Pb per hour and Eb per day.
    """
    base = (1.0 - phi) * P
    top = cap * P if np.isfinite(cap) else np.inf
    W = H * phi * P
    tot = 0.0
    for s, g in zip(S, G):
        if shifted:
            a_base = np.minimum(s, base)
            room = np.minimum(np.maximum(s - base, 0.0), top - base)
            take = np.zeros(H)
            left = W
            for t in np.argsort(-room):
                if left <= 0 or room[t] <= 0:
                    break
                take[t] = min(room[t], left)
                left -= take[t]
            absorbed = a_base.sum() + take.sum()
            rest = s - a_base - take
        else:
            absorbed = np.minimum(s, P).sum()
            rest = np.maximum(s - P, 0.0)
        battery = eta * min(np.minimum(rest, Pb).sum(), Eb)
        battery = min(battery, g.sum() + H * P - absorbed)  # cannot displace more than is burnt
        tot += H * P - absorbed - battery
    return tot


def free_entry(ebs, gas, n_star):
    """Storage built by free entry: argmin over the grid of W(K) = gas(K) + n_star * K."""
    ebs = np.asarray(ebs, float)
    w = np.asarray(gas, float) + n_star * ebs
    i = int(np.argmin(w))
    return i, float(ebs[i]), float(w[i])


@dataclass
class LongRun:
    n_star: float
    k_flat: float
    k_shift: float
    short_run: float  # MWh gas avoided per year, storage fixed at K*_f
    long_run: float  # MWh gas avoided per year, storage re-optimised
    crowded_out: float  # MWh of storage capacity not built
    capex_gas_equiv: float  # N* x crowded_out: the storage cost saved, in MWh-of-gas units
    identity_gap: float  # LR - (SR - N* dK) >= 0 (envelope residual)

    @property
    def additionality(self) -> float:
        return self.long_run / self.short_run if self.short_run else float("nan")


def long_run(ebs, gas_f, gas_s, n_star) -> LongRun:
    i_f, k_f, w_f = free_entry(ebs, gas_f, n_star)
    i_s, k_s, w_s = free_entry(ebs, gas_s, n_star)
    sr = float(gas_f[i_f] - gas_s[i_f])
    lr = float(gas_f[i_f] - gas_s[i_s])
    dk = k_f - k_s
    return LongRun(n_star, k_f, k_s, sr, lr, dk, n_star * dk, lr - (sr - n_star * dk))


def perfect_substitute_gas(ebs, gas_f, b):
    """gas_s(K) = gas_f(K + b): a virtual battery that is exactly b MWh of the same grid storage."""
    return np.interp(np.asarray(ebs, float) + b, ebs, gas_f)
