"""F66: the carbon signal has a time horizon. Which hour is 'clean' depends on the
warming horizon (GWP20 vs GWP100) and on the methane leakage rate of the gas supply,
and it depends on them only through one number: the coal-to-gas exchange ratio r.

Every carbon signal used by carbon-aware computing (Electricity Maps' IPCC 2014 lifecycle
factors, WattTime's CO2 MOER, EIA-based factors) prices a kWh with a 100-year (or
combustion-only) metric and an inventory-level methane leakage rate. Both are choices:
methane warms about 2.8x more per tonne over 20 years than over 100 (AR6: 82.5 vs 29.8),
and measured US leakage (Sherwin et al., Nature 2024: 2.95% of production in six basins)
is about three times the inventory value.

Model. For each fuel f the emission factor (g CO2e per kWh net generation) is

    f_gas(H, L)  = combustion + upstream CO2 + m_g * L / (1 - L) * GWP_H
    f_coal(H)    = combustion + upstream CO2 + m_c * GWP_H              (coal-mine methane)

with m_g the methane burned per kWh (heat rate x CH4 per MMBtu) and m_c the coal-mine
methane per kWh. Zero-carbon sources keep their small lifecycle factors.

Exchange-ratio lemma. Hourly intensity is c_t = sum_f f_f s_ft (s = generation shares).
If the zero-carbon factors are negligible, c_t = f_gas * (s_gas,t + r s_coal,t + ...), so the
carbon-optimal schedule (any LP whose objective is linear in c) depends on (H, L) only
through r = f_coal / f_gas (and the oil ratio, which is tiny in US data). This is exact when
the zero-carbon lifecycle factors are set to zero and approximate with them (they are 11-45 g).
On a grid with
no coal r is irrelevant: the horizon rescales savings and never moves a job (the affine
lemma of F15). On coal-and-gas grids the schedule is horizon-dependent.

The same holds for the marginal signal: an OLS marginal factor (Siler-Evans) is linear in
the emissions series, so MEF(H, L) = sum_f f_f(H, L) beta_f, with beta_f the regression
slope of fuel f's generation change on the total change (the fuel's share of the margin).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "eia930"
SEASON = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}

GWP = {100: 29.8, 20: 82.5}           # IPCC AR6 fossil methane
FUELS = ["coal", "gas", "oil", "other", "nuclear", "hydro", "solar", "wind"]
LIFECYCLE = {"other": 230.0, "nuclear": 12.0, "hydro": 24.0, "solar": 45.0, "wind": 11.0}  # as eia930.py

# Physical parameters (US 2022 fleet averages; see docs/RESEARCH_LOG.md F66)
GAS_HEAT_RATE = 7.6        # MMBtu per MWh (EIA Electric Power Annual, gas fleet)
GAS_CO2 = 53.06            # kg CO2 per MMBtu (EPA)
GAS_CH4_PER_MMBTU = 18.0   # kg CH4 delivered per MMBtu (pipeline gas, ~93% methane)
GAS_UPSTREAM_CO2 = 35.0    # g/kWh, processing and compression CO2
COAL_HEAT_RATE = 10.4      # MMBtu per MWh
COAL_CO2 = 95.0            # kg CO2 per MMBtu (bituminous/sub-bituminous mix)
COAL_UPSTREAM_CO2 = 20.0   # g/kWh, mining and rail
COAL_CMM = 1.3             # kg CH4 per MWh (EPA GHGI coal mining / US production, ~2.6 kg/t)
OIL = 830.0                # g/kWh, held fixed

REFERENCE = (100, 0.010)   # what today's signals assume: GWP100, inventory-level leakage
MEASURED20 = (20, 0.0295)  # 20-year horizon at measured leakage (Sherwin et al. 2024)


def factors(horizon: int = 100, leak: float = 0.01, cmm: float = COAL_CMM) -> dict[str, float]:
    """Emission factors (g CO2e/kWh) per fuel for a GWP horizon, leakage rate (share of production) and coal-mine methane."""
    gwp = GWP[horizon] if horizon in GWP else float(horizon)
    m_gas = GAS_HEAT_RATE * GAS_CH4_PER_MMBTU  # kg CH4 burned per MWh = g per kWh
    f = dict(LIFECYCLE)
    f["gas"] = GAS_HEAT_RATE * GAS_CO2 + GAS_UPSTREAM_CO2 + m_gas * leak / (1.0 - leak) * gwp
    f["coal"] = COAL_HEAT_RATE * COAL_CO2 + COAL_UPSTREAM_CO2 + cmm * gwp
    f["oil"] = OIL
    return f


def exchange_ratio(horizon: int = 100, leak: float = 0.01, cmm: float = COAL_CMM) -> float:
    f = factors(horizon, leak, cmm)
    return f["coal"] / f["gas"]


def parity_leak(horizon: int = 20, cmm: float = COAL_CMM) -> float:
    """Leakage rate at which gas and coal emit the same per kWh (r = 1), closed form."""
    f0 = factors(horizon, 0.0, cmm)
    x = (f0["coal"] - f0["gas"]) / (GAS_HEAT_RATE * GAS_CH4_PER_MMBTU * (GWP[horizon] if horizon in GWP else horizon))
    return float(x / (1.0 + x))  # x = L/(1-L)


# ---------------------------------------------------------------- data

def build_fuelmix(parquet: str | Path, year: int, out: Path | None = None) -> Path:
    """Aggregate PUDL's EIA-930 hourly net generation by energy source into a small per-BA hourly fuel table.

    Source: Catalyst Cooperative PUDL, table core_eia930__hourly_net_generation_by_energy_source
    (adjusted values, UTC), itself built from EIA-930 (public domain).
    """
    import pyarrow.dataset as ds  # optional dependency, only for rebuilding

    t0, t1 = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
    tab = ds.dataset(str(parquet)).to_table(filter=(ds.field("datetime_utc") >= t0) & (ds.field("datetime_utc") < t1),
                                            columns=["datetime_utc", "balancing_authority_code_eia",
                                                     "generation_energy_source", "net_generation_adjusted_mwh"])
    d = tab.to_pandas()
    d["src"] = d.generation_energy_source.astype(str)
    group = {"coal": "coal", "gas": "gas", "oil": "oil", "nuclear": "nuclear", "hydro": "hydro",
             "solar": "solar", "wind": "wind", "other": "other", "geothermal": "other", "unknown": "other"}
    d = d[d.src.isin(group)]
    d["fuel"] = d.src.map(group)
    p = d.pivot_table(index=["balancing_authority_code_eia", "datetime_utc"], columns="fuel",
                      values="net_generation_adjusted_mwh", aggfunc="sum", observed=True)
    p = p.reindex(columns=FUELS).fillna(0.0).clip(lower=0.0).round(0).astype(int)
    p.index.names = ["ba", "utc"]
    out = out or DATA / f"fuelmix_{year}.csv.gz"
    p.reset_index().to_csv(out, index=False, compression="gzip")
    return out


@lru_cache(maxsize=8)
def fuelmix(year: int = 2022) -> pd.DataFrame:
    path = DATA / f"fuelmix_{year}.csv.gz"
    if not path.exists():
        src = os.environ.get("PUDL_EIA930_PARQUET")
        if not src:
            raise FileNotFoundError(f"{path} missing; set PUDL_EIA930_PARQUET to rebuild it")
        build_fuelmix(src, year, path)
    return pd.read_csv(path, parse_dates=["utc"])


def ba_hourly(df: pd.DataFrame, ba: str, year: int, min_cover: float = 0.9) -> pd.DataFrame | None:
    """Complete hourly fuel table for one BA (gaps up to 6 h interpolated), or None if too sparse."""
    d = df[df.ba == ba].drop_duplicates("utc").set_index("utc").sort_index()[FUELS].astype(float)
    tot = d.sum(axis=1)
    d = d[tot > 0].reindex(pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h"))
    if d.notna().all(axis=1).mean() < min_cover:
        return None
    return d.interpolate(limit=6).ffill().bfill()


def intensity(gen: pd.DataFrame, f: dict[str, float]) -> np.ndarray:
    """Hourly average intensity (g/kWh) for a fuel table and factor set."""
    g = gen[FUELS].to_numpy(float)
    w = np.array([f[k] for k in FUELS])
    return (g @ w) / g.sum(axis=1)


def margin_shares(gen: pd.DataFrame) -> pd.DataFrame:
    """beta_f per (season, hour) bin: OLS slope through the origin of d gen_f on d total (shares of the margin)."""
    g = gen[FUELS]
    tot = g.sum(axis=1)
    dg, dt = g.diff(), tot.diff()
    idx = gen.index
    ok = ((pd.Series(idx, index=idx).diff() == pd.Timedelta(hours=1)) & dt.abs().gt(1e-6)).to_numpy()
    ok = ok & np.isfinite(dg.to_numpy(float)).all(axis=1)  # masked (NaN) hours never enter a slope
    s, h = idx.month.map(SEASON).to_numpy()[ok], idx.hour.to_numpy()[ok]
    x = dt.to_numpy()[ok]
    Y = dg.to_numpy()[ok]
    rows = []
    for (si, hi), sel in pd.DataFrame({"s": s, "h": h}).groupby(["s", "h"]).groups.items():
        sel = np.asarray(sel)
        xx = x[sel]
        rows.append([si, hi, *((xx[:, None] * Y[sel]).sum(axis=0) / (xx ** 2).sum())])
    return pd.DataFrame(rows, columns=["s", "h", *FUELS]).set_index(["s", "h"])


def marginal_signal(gen: pd.DataFrame, f: dict[str, float], betas: pd.DataFrame | None = None) -> np.ndarray:
    """Hourly marginal signal: MEF(bin) = sum_f f_f beta_f(bin) (linear in the factors)."""
    b = margin_shares(gen) if betas is None else betas
    mef = b[FUELS].to_numpy(float) @ np.array([f[k] for k in FUELS])
    lut = pd.Series(mef, index=b.index)
    key = pd.MultiIndex.from_arrays([gen.index.month.map(SEASON), gen.index.hour])
    return lut.reindex(key).to_numpy()


def marginal_signal_direct(gen: pd.DataFrame, f: dict[str, float]) -> np.ndarray:
    """Independent check: regress d emissions on d generation per bin directly (as eia930.marginal_factors)."""
    g = gen[FUELS]
    e = g.to_numpy(float) @ np.array([f[k] for k in FUELS])
    d = pd.DataFrame({"utc": gen.index, "gen_mwh": g.sum(axis=1).to_numpy(), "emis_kg": e})
    from .eia930 import marginal_factors

    mef = marginal_factors(d)
    key = list(zip(gen.index.month.map(SEASON), gen.index.hour))
    return np.array([mef.get(k, np.nan) for k in key])


# ---------------------------------------------------------------- schedules

def waterfill_draw(ci: np.ndarray, phi: float = 0.5, cap: float = 1.2) -> np.ndarray:
    """Hourly draw of the daily water-filling schedule (mean load 1, floor 1 - phi, rate phi + h) on signal ci.

    Ties are broken by hour order (stable sort), so the schedule is deterministic.
    """
    ci = np.asarray(ci, dtype=float)
    n = len(ci) // 24 * 24
    days = ci[:n].reshape(-1, 24)
    draw = np.full_like(days, 1.0 - phi)
    order = np.argsort(days, axis=1, kind="stable")
    work = 24 * phi
    r = 24 * phi if not np.isfinite(cap) else phi + (cap - 1.0)
    full, frac = int(np.floor(work / r + 1e-12)), work / r - np.floor(work / r + 1e-12)
    rows = np.arange(days.shape[0])
    for j in range(min(full, 24)):
        draw[rows, order[:, j]] += r
    if frac > 1e-12 and full < 24:
        draw[rows, order[:, full]] += r * frac
    return draw.ravel()


def saving(ci_eval: np.ndarray, draw: np.ndarray) -> float:
    """Saving (g per kWh of mean load) of a schedule vs flat draw 1, scored on ci_eval."""
    c = np.asarray(ci_eval, dtype=float)[: len(draw)]
    return float(np.mean(c * (1.0 - draw)))


def saving_cov(ci_eval: np.ndarray, draw: np.ndarray) -> float:
    """Second derivation (F25 identity): saving = -mean over days of within-day cov(c, draw)."""
    c = np.asarray(ci_eval, dtype=float)[: len(draw)].reshape(-1, 24)
    x = np.asarray(draw).reshape(-1, 24)
    return float(-np.mean(((c - c.mean(1, keepdims=True)) * (x - x.mean(1, keepdims=True))).mean(1)))


def transfer(ci_plan: np.ndarray, ci_eval: np.ndarray, phi: float = 0.5, cap: float = 1.2) -> dict[str, float]:
    """Saving on ci_eval of the schedule planned on ci_plan, vs ci_eval's own optimum."""
    own = saving(ci_eval, waterfill_draw(ci_eval, phi, cap))
    got = saving(ci_eval, waterfill_draw(ci_plan, phi, cap))
    return {"own": own, "got": got, "kept": got / own if abs(own) > 1e-12 else np.nan}


def day_flip_share(ci_a: np.ndarray, ci_b: np.ndarray) -> float:
    """Share of days whose cleanest hour differs between two signals."""
    a = np.asarray(ci_a)[: len(ci_a) // 24 * 24].reshape(-1, 24)
    b = np.asarray(ci_b)[: len(ci_b) // 24 * 24].reshape(-1, 24)
    return float(np.mean(a.argmin(1) != b.argmin(1)))
