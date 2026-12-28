"""F68: under a clean-energy target, the carbon signal is the fossil margin.

Every carbon-aware scheduler (and every finding before F59) scores a shift with a signal
that counts *how much* fossil fuel an hour burns: the average intensity, or the short-run
marginal factor m_t = sum_f F_f beta_f (F_f the emission factor of fuel f, beta_f its share
of the hour's margin; Siler-Evans). F59 showed that under a binding clean-energy target
(an RPS / clean-energy standard sized by a planner) the clean part of a shift is undone:
the planner builds exactly enough clean energy to meet the target, so a load that absorbs
otherwise-curtailed clean energy lets the planner build less of it.

Target lemma. Hold total load fixed (a pure shift dL, sum_t dL_t = 0) and let a planner
keep delivered clean energy Q fixed by scaling a clean resource with hourly profile s_t.
Write phi_t = sum_{fossil f} beta_f (the fossil share of the margin) and
mu_t = sum_{fossil} F_f beta_f / phi_t (the intensity of the marginal fossil MWh). The shift
changes fossil output by phi_t dL_t in each hour and delivered clean energy by
sum_t (1 - phi_t) dL_t = -sum_t phi_t dL_t; the planner restores Q by delivering that much
clean energy back through its marginal resource, which displaces fossil at

    e_bar = sum_t w_t mu_t / sum_t w_t,   w_t = delivered output of the marginal clean resource.

So, to first order,

    dE = sum_t phi_t dL_t (mu_t - e_bar) = sum_t dL_t m^T_t,
    m^T_t = sum_{fossil f} (F_f - e_bar) beta_f.

Total fossil energy is pinned by the target; only *which* fossil fuel burns, and when,
can change. m^T_t is negative in hours whose marginal fossil MWh is cleaner than the
fossil the clean build displaces (gas on the margin, coal displaced), and positive where
coal is on the margin. The 'how much' term, which is all a one-fuel grid has and most of
an average signal's daily swing (F66: 97% of log variance), drops out: F59's theorem is
the one-fuel special case (mu_t = e_bar, so m^T = 0).

`structural_check` verifies the lemma on an explicit merit-order grid where the target is
re-solved after the shift (finite differences, no linearisation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import horizon as hz

FOSSIL = ["coal", "gas", "oil"]


def fossil_margin(betas: pd.DataFrame, f: dict[str, float]) -> pd.DataFrame:
    """Per (season, hour) bin: fossil share of the margin phi and marginal fossil intensity mu (NaN where phi <= 0.05)."""
    B = betas[FOSSIL].to_numpy(float)
    F = np.array([f[k] for k in FOSSIL])
    phi = B.sum(axis=1)
    num = B @ F
    mu = np.where(phi > 0.05, num / np.where(phi > 0.05, phi, 1.0), np.nan)
    return pd.DataFrame({"phi": phi, "fossil_mef": num, "mu": mu}, index=betas.index)


def _lut(gen: pd.DataFrame, s: pd.Series) -> np.ndarray:
    key = pd.MultiIndex.from_arrays([gen.index.month.map(hz.SEASON), gen.index.hour])
    return s.reindex(key).to_numpy()


def displaced_intensity(gen: pd.DataFrame, betas: pd.DataFrame, f: dict[str, float], weight: str = "vre") -> float:
    """e_bar: intensity of the fossil displaced by the planner's compensating clean MWh.

    weight = 'vre' (wind + solar output, the resource a target builds), 'solar', 'wind',
    or 'fossil_avg' (the BA's annual average fossil intensity, a weight-free alternative).
    """
    if weight == "fossil_avg":
        fos = gen[FOSSIL].to_numpy(float)
        return float((fos @ np.array([f[k] for k in FOSSIL])).sum() / fos.sum())
    fm = fossil_margin(betas, f)
    mu = _lut(gen, fm.mu)
    w = {"vre": gen.solar + gen.wind, "solar": gen.solar, "wind": gen.wind}[weight].to_numpy(float)
    ok = np.isfinite(mu) & (w > 0)
    if w[ok].sum() <= 0:
        return float(np.nanmean(mu))
    return float((w[ok] * mu[ok]).sum() / w[ok].sum())


def target_signal(gen: pd.DataFrame, betas: pd.DataFrame, f: dict[str, float], e_bar: float) -> np.ndarray:
    """Hourly target-adjusted marginal signal m^T_t = sum_fossil (F_f - e_bar) beta_f(bin)."""
    B = betas[FOSSIL].to_numpy(float)
    F = np.array([f[k] for k in FOSSIL])
    mT = pd.Series(B @ (F - e_bar), index=betas.index)
    return _lut(gen, mT)


def target_signal_direct(gen: pd.DataFrame, f: dict[str, float], e_bar: float) -> np.ndarray:
    """Independent check: regress d(fossil emissions - e_bar * fossil MWh) on d(total) per bin directly."""
    fos = gen[FOSSIL].to_numpy(float)
    y = fos @ (np.array([f[k] for k in FOSSIL]) - e_bar)
    tot = gen[hz.FUELS].sum(axis=1)
    d = pd.DataFrame({"y": y, "t": tot.to_numpy()}, index=gen.index)
    dd = d.diff()
    ok = (pd.Series(gen.index, index=gen.index).diff() == pd.Timedelta(hours=1)) & dd.t.abs().gt(1e-6)
    dd = dd[ok]
    key = pd.DataFrame({"s": dd.index.month.map(hz.SEASON), "h": dd.index.hour}, index=dd.index)
    num = (dd.t * dd.y).groupby([key.s, key.h]).sum()
    den = (dd.t ** 2).groupby([key.s, key.h]).sum()
    return _lut(gen, num / den)


# ---------------------------------------------------------------- structural check

def _dispatch(load, clean, coal_cap, f_coal, f_gas):
    resid = np.maximum(load - clean, 0.0)
    coal = np.minimum(resid, coal_cap)
    gas = resid - coal
    delivered = np.minimum(load, clean)
    return float((coal * f_coal + gas * f_gas).sum()), float(delivered.sum())


def solve_k(load, prof, alpha, coal_cap, f_coal, f_gas, lo=0.0, hi=50.0, tol=1e-13):
    """Clean capacity k such that delivered clean energy = alpha * total load (bisection)."""
    Q = alpha * load.sum()
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        _, d = _dispatch(load, mid * prof, coal_cap, f_coal, f_gas)
        lo, hi = (mid, hi) if d < Q else (lo, mid)
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def structural_check(load, prof, alpha, coal_cap, dL, f_coal=1000.0, f_gas=400.0, eps=1e-4) -> dict[str, float]:
    """Exact (re-solved target) emission change of a shift eps*dL vs the lemma's prediction.

    Merit order: clean (profile k*prof, curtailed above load), then coal up to coal_cap, then gas.
    """
    load, prof, dL = (np.asarray(x, dtype=float) for x in (load, prof, dL))
    k0 = solve_k(load, prof, alpha, coal_cap, f_coal, f_gas)
    E0, _ = _dispatch(load, k0 * prof, coal_cap, f_coal, f_gas)
    L1 = load + eps * dL
    k1 = solve_k(L1, prof, alpha, coal_cap, f_coal, f_gas)
    E1, _ = _dispatch(L1, k1 * prof, coal_cap, f_coal, f_gas)
    # lemma: phi_t = 1 if residual > 0 else 0; mu_t = coal if residual < coal_cap else gas
    resid = load - k0 * prof
    phi = (resid > 0).astype(float)
    mu = np.where(resid < coal_cap, f_coal, f_gas)
    w = k0 * prof * (resid > 0)  # delivered (uncurtailed) clean output at the margin
    e_bar = float((w * mu).sum() / w.sum())
    pred = float((phi * dL * (mu - e_bar)).sum())
    # what a fixed-plan (short-run) marginal signal would claim
    short = float((phi * dL * mu).sum())
    return {"exact": (E1 - E0) / eps, "lemma": pred, "short_run": short, "e_bar": e_bar, "k": k0}
