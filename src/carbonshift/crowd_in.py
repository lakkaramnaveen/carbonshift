"""Crowd-in: carbon-aware shifting changes what gets *built*, and solar is the bigger term (F49).

F40 found that when grid storage is built by free entry, a carbon-aware fleet crowds
batteries *out*, and its long-run carbon saving is about half the short-run one. That
holds the rest of the generation fleet fixed. But the same shift that lowers the
value of a battery (it absorbs the midday surplus the battery would have charged
from) *raises* the value of the next solar panel: a panel built where curtailment is
already common is worth little, and the fleet removes some of that curtailment.
Power-systems economics knows this as solar value deflation ("cannibalisation",
Hirth 2013; Mills & Wiser 2013) and its reversal by demand flexibility; Knittel,
Senga & Wang (NBER w34065, 2025) see it in a capacity-expansion model with
flexible data centres. Here it is an exact identity on observed CAISO data, and it
turns F40's verdict around.

Model (CAISO, a net-load-floor extension of the F24/F32/F40 setting): each hour has
a clean surplus S_t (observed curtailment) and displaceable fossil supply G_t
(thermal + imports above the system's demonstrated floor; see ``caiso_arrays``);
gas is the margin. A data-centre fleet of mean load P (flexible share phi, cap,
24 h slack) is flat or carbon-aware. Extra solar k x (today's solar output profile)
is added. Without new storage the daily problem has a closed form: the change in
gas output in hour t is max(L_t - F_t, -G_t), L_t the new load, F_t = S_t + k sol_t
the free supply, so with base load b = (1 - phi) P and free room
a_t = max(F_t - G_t - b, 0)

    gas = sum_t max(b - F_t, -G_t) + (unserved flexible energy outside free room),
    flat:    sum_t (phi P - a_t)^+,
    shifted: (24 phi P - sum_t min(a_t, ycap))^+     (water-fill the free room).

Free entry builds solar until the last unit of output displaces u* units of gas
(u* = annualised solar cost / value of displaced gas, i.e. the marginal curtailment
rate 1 - u* at which solar stops being worth building). The planner minimises
W(k) = gas(k) + u* k SOL, SOL = annual solar output. With k*_f, k*_s the flat and
shifted optima:

    SR = gas_f(k*_f) - gas_s(k*_f)        (solar held fixed)
    LR = gas_f(k*_f) - gas_s(k*_s)        (solar re-optimised)
    LR = [W_f(k*_f) - W_s(k*_s)] + u* SOL (k*_s - k*_f)  >=  SR + u* SOL dk,

the mirror image of F40's LR >= SR - N* dK: crowding *in* adds the carbon the extra
solar displaces, crowding *out* subtracts what the missing batteries would have.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from carbonshift import storage_competition as sc

H = 24


def caiso_arrays(df, floor_q=0.01):
    """(S, G, SOL) per-day arrays in MWh from the hourly CAISO frame (complete days only).

    The F24 model sets G_t = 0 in every hour with *any* curtailment, but 95-98% of CAISO
    solar output falls in such hours (median curtailment ~0.1-0.2 GW against ~6-12 GW of
    thermal + imports): curtailment is mostly local. That is harmless for a load that
    absorbs curtailment (F24, F32, F40) but makes every *new* solar MWh worthless. Here
    the region's fossil supply D_t = thermal_t + imports_t (net exports negative: they
    displace neighbours' generation) can be pushed down to a floor M, the system's
    demonstrated minimum (the ``floor_q`` quantile of D over the year: thermal minimum
    generation plus the largest routine export). New free supply displaces
    G_t = max(D_t - M, 0) and is curtailed beyond it; observed curtailment S_t stays a
    free surplus the fleet can absorb.
    """
    d = df[df.groupby("date").hour.transform("count") >= H]
    d = d[d.hour <= H]
    S = d.curtail.clip(lower=0).to_numpy().reshape(-1, H)
    D = (d.thermal + d.imports).to_numpy()
    M = float(np.quantile(D, floor_q))
    G = np.maximum(D - M, 0.0).reshape(-1, H)
    sol = d.solar.clip(lower=0).to_numpy().reshape(-1, H)
    return S, G, sol


def gas_closed(S, G, R, P, phi, cap, shifted=True):
    """Change in gas output (MWh, whole period) from the fleet plus extra free supply R (no storage)."""
    S, G, R = (np.asarray(x, float) for x in (S, G, R))
    base = (1.0 - phi) * P
    F = S + R
    floor = np.maximum(base - F, -G).sum()
    a = np.maximum(F - G - base, 0.0)
    if shifted:
        ycap = (cap - (1.0 - phi)) * P if np.isfinite(cap) else H * phi * P
        W = H * phi * P
        extra = np.maximum(W - np.minimum(a, ycap).sum(axis=1), 0.0).sum()
    else:
        extra = np.maximum(phi * P - a, 0.0).sum()
    return float(floor + extra)


def gas_curve(S, G, sol, P, phi, cap, ks, shifted=True):
    return np.array([gas_closed(S, G, k * sol, P, phi, cap, shifted) for k in ks])


def gas_lp(S, G, R, P, phi, cap, Pb=0.0, Eb=0.0, eta=0.85, shifted=True):
    """Same quantity from the F32 daily LP (independent check; also allows extra storage)."""
    return sc.fleet_year(np.asarray(S) + np.asarray(R), G, P, phi, cap, Pb, Eb, eta, shifted=shifted)


def free_entry(ks, gas, cost_per_k):
    w = np.asarray(gas, float) + cost_per_k * np.asarray(ks, float)
    i = int(np.argmin(w))
    return i, float(ks[i]), float(w[i])


@dataclass
class CrowdIn:
    u_star: float
    k_flat: float
    k_shift: float
    short_run: float  # MWh gas avoided / period, solar fixed at k*_f
    long_run: float  # solar re-optimised
    crowded_in_mwh: float  # extra annual solar output built (MWh)
    crowd_in_term: float  # u* x crowded_in: gas the extra solar displaces at the margin
    identity_gap: float  # LR - (SR + u* SOL dk) >= 0

    @property
    def additionality(self) -> float:
        return self.long_run / self.short_run if self.short_run else float("nan")


def long_run(ks, gas_f, gas_s, sol_total, u_star) -> CrowdIn:
    c = u_star * sol_total
    i_f, k_f, _ = free_entry(ks, gas_f, c)
    i_s, k_s, _ = free_entry(ks, gas_s, c)
    sr = float(gas_f[i_f] - gas_s[i_f])
    lr = float(gas_f[i_f] - gas_s[i_s])
    din = (k_s - k_f) * sol_total
    return CrowdIn(u_star, k_f, k_s, sr, lr, din, u_star * din, lr - (sr + u_star * din))


def marginal_useful(S, G, sol, P, phi, cap, k, shifted, dk=1e-3):
    """Share of the next unit of solar output that displaces gas (1 - marginal curtailment rate)."""
    g0 = gas_closed(S, G, k * sol, P, phi, cap, shifted)
    g1 = gas_closed(S, G, (k + dk) * sol, P, phi, cap, shifted)
    return (g0 - g1) / (dk * sol.sum())


def k_star_root(S, G, sol, P, phi, cap, u_star, shifted, k_hi=6.0, tol=1e-4):
    """Free-entry solar by bisection on the marginal condition useful(k) = u* (independent of the grid argmin)."""
    f = lambda k: marginal_useful(S, G, sol, P, phi, cap, k, shifted) - u_star  # noqa: E731
    if f(0.0) <= 0:
        return 0.0
    lo, hi = 0.0, k_hi
    if f(hi) > 0:
        return hi
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


# --- joint free entry of solar and storage (LP) -------------------------------------------


def _joint_point(args):
    S, G, sol, P, phi, cap, k, eb, eta, shifted = args
    return gas_lp(S, G, k * sol, P, phi, cap, eb / 4.0, eb, eta, shifted)


def joint_surface(S, G, sol, P, phi, cap, ks, ebs, eta=0.85, shifted=True, workers=1):
    jobs = [(S, G, sol, P, phi, cap, float(k), float(e), eta, shifted) for k in ks for e in ebs]
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            vals = list(ex.map(_joint_point, jobs, chunksize=1))
    else:
        vals = [_joint_point(j) for j in jobs]
    return np.array(vals).reshape(len(ks), len(ebs))


@dataclass
class Joint:
    k_flat: float
    k_shift: float
    e_flat: float
    e_shift: float
    short_run: float
    long_run: float
    solar_term: float  # u* SOL dk (crowd-in, adds)
    storage_term: float  # N* dE (crowd-out, subtracts)
    identity_gap: float  # LR - (SR + solar_term - storage_term) >= 0


def joint_long_run(ks, ebs, gf, gs, sol_total, u_star, n_star) -> Joint:
    ks, ebs = np.asarray(ks, float), np.asarray(ebs, float)
    cost = u_star * sol_total * ks[:, None] + n_star * ebs[None, :]
    i_f = np.unravel_index(np.argmin(gf + cost), gf.shape)
    i_s = np.unravel_index(np.argmin(gs + cost), gs.shape)
    sr = float(gf[i_f] - gs[i_f])
    lr = float(gf[i_f] - gs[i_s])
    st = u_star * sol_total * (ks[i_s[0]] - ks[i_f[0]])
    bt = n_star * (ebs[i_f[1]] - ebs[i_s[1]])
    return Joint(ks[i_f[0]], ks[i_s[0]], ebs[i_f[1]], ebs[i_s[1]], sr, lr, st, bt, lr - (sr + st - bt))
