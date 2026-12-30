"""F70: the margin has a timescale. Which generator answers a change in demand depends on how
long the change lasts, and in hydro regions the answer flips: the reservoir answers a reshaping
within the day, the neighbours' fossil plants answer a change in the day's energy.

Carbon-aware computing moves load in two ways. *Temporal* shifting is energy-preserving within
its window (the same kWh, other hours of the day); *spatial* migration adds energy to the
destination every day (a constant load arrives and stays). Both are scored with one signal per
zone and hour, which assumes the generator that answers a change is the same whatever the
timescale of the change. An energy-limited reservoir breaks that assumption: it can follow load
up and down within a day, but over days it can only release the water it has, so an extra day of
energy must come from imports (or from exports that no longer leave). This is textbook hydro
scheduling (the 'water value'); the contribution here is to measure it as a function of
timescale in every US balancing authority and to read off what it means for the two kinds of
carbon-aware shifting.

Model (exact accounting). For a balancing authority (BA) with hourly demand D_t and local net
generation G_{f,t} by fuel f, define net imports M_t = D_t - sum_f G_{f,t}. Then D = sum_f G_f + M
holds identically, so for any linear filter F (a timescale band) and the OLS response
beta_s = cov(F s, F D) / var(F D), the shares over s in fuels + {imports} sum to exactly 1.
beta_s is the share of a demand change *at that timescale* met by source s (a Siler-Evans
response, band by band, not hour-bin by hour-bin).

Bands (linear, they add up to the hourly series minus its sample mean):
  intraday  hour minus its UTC day's mean             (periods < 1 day)
  days      daily mean minus its centred 7-day mean     (1 to ~7 days)
  weeks     centred 7-day mean minus centred 28-day mean (~1 to 4 weeks)
  season    centred 28-day mean minus the sample mean    (> ~4 weeks; inflow-confounded)

Margin per band: m_band = sum_f beta_f EF_f + beta_imports m_ext, with EF the lifecycle factors
used throughout this repository (eia930.py) and m_ext the same band's margin of the BA's
interconnection, computed from the interconnection aggregate (whose own residual import share is
given its local margin). This is consequential, not causal: like every regression MEF it
measures co-movement, and weather moves neighbours' demand too.

Second, independent method: first differences (Siler-Evans' original estimator) at two
timescales, hour-to-hour within a day and day-to-day on daily means.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "eia930"
FUELS = ["coal", "gas", "oil", "other", "nuclear", "hydro", "solar", "wind"]
EF = {"coal": 820.0, "gas": 490.0, "oil": 650.0, "other": 230.0, "nuclear": 12.0, "hydro": 24.0,
      "solar": 45.0, "wind": 11.0}
SOURCES = FUELS + ["imports"]
BANDS = ("intraday", "days", "weeks", "season")
YEARS = (2022, 2023, 2024)
WEST = {"AVA", "AZPS", "BANC", "BPAT", "CHPD", "CISO", "DOPD", "EPE", "GCPD", "IID", "IPCO", "LDWP",
        "NEVP", "NWMT", "PACE", "PACW", "PGE", "PNM", "PSCO", "PSEI", "SCL", "SRP", "TEPC", "TIDC",
        "TPWR", "WACM", "WALC", "WAUW", "AVRN", "DEAA", "GRIF", "GWA", "HGMA", "WWA"}
TEXAS = {"ERCO"}


def interconnection(ba: str) -> str:
    return "west" if ba in WEST else ("texas" if ba in TEXAS else "east")


# ---------------------------------------------------------------- data

def build_demand(parquet: str | Path, year: int, out: Path | None = None) -> Path:
    """Hourly adjusted demand (MWh, integer) per BA from PUDL's core_eia930__hourly_operations.

    Source: Catalyst Cooperative PUDL (CC-BY 4.0) processing of EIA-930 (public domain). Interchange
    is not kept: several BAs' reported interchange does not balance (e.g. BPAT), so net imports are
    derived as demand minus local generation instead.
    """
    import pyarrow.dataset as ds

    t0, t1 = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year + 1}-01-01")
    tab = ds.dataset(str(parquet)).to_table(
        filter=(ds.field("datetime_utc") >= t0) & (ds.field("datetime_utc") < t1),
        columns=["balancing_authority_code_eia", "datetime_utc", "demand_adjusted_mwh"])
    d = tab.to_pandas().dropna()
    d.columns = ["ba", "utc", "demand"]
    d["demand"] = d.demand.round(0).astype(int)
    out = out or DATA / f"demand_{year}.csv.gz"
    d.sort_values(["ba", "utc"]).to_csv(out, index=False)
    return out


def load(years=YEARS) -> pd.DataFrame:
    """Hourly per-BA table: demand, local generation by fuel, derived net imports (UTC)."""
    fm = pd.concat([pd.read_csv(DATA / f"fuelmix_{y}.csv.gz", parse_dates=["utc"]) for y in years])
    dm = pd.concat([pd.read_csv(DATA / f"demand_{y}.csv.gz", parse_dates=["utc"]) for y in years])
    return fm.merge(dm, on=["ba", "utc"], how="left")


def clean(x: pd.DataFrame) -> pd.DataFrame:
    """One BA (or aggregate) indexed by UTC hour: keep complete days with plausible demand."""
    x = x.sort_index()
    x = x[~x.index.duplicated()]
    x = x.reindex(pd.date_range(x.index[0].floor("D"), x.index[-1].ceil("D") - pd.Timedelta("1h"), freq="h"))
    d = x["demand"]
    med = d.rolling(24 * 7, center=True, min_periods=24).median()
    bad = (d <= 0) | ((d - med).abs() > 0.5 * med) | x[FUELS].isna().any(axis=1) | d.isna()
    x.loc[bad, :] = np.nan
    ok_day = x["demand"].notna().groupby(x.index.floor("D")).transform("all")
    x.loc[~ok_day.to_numpy(), :] = np.nan
    x["imports"] = x["demand"] - x[FUELS].sum(axis=1, min_count=len(FUELS))
    return x


def bands(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split hourly columns into the four additive timescale bands (see module docstring)."""
    day = x.index.floor("D")
    daily = x.groupby(day).mean()
    daily = daily.reindex(pd.date_range(daily.index[0], daily.index[-1], freq="D"))
    intraday = x - daily.reindex(day).to_numpy()
    r7 = daily.rolling(7, center=True, min_periods=7).mean()
    r28 = daily.rolling(28, center=True, min_periods=28).mean()
    return {"intraday": intraday, "days": daily - r7, "weeks": r7 - r28, "season": r28 - r28.mean()}


def shares(b: pd.DataFrame, cols=SOURCES) -> pd.Series:
    """OLS response share of each source to demand within one band; sums to 1 by construction."""
    b = b[["demand"] + list(cols)].dropna()
    dd = b["demand"] - b["demand"].mean()
    v = float((dd * dd).sum())
    if v <= 0 or len(b) < 10:
        return pd.Series(np.nan, index=list(cols))
    return pd.Series({c: float(((b[c] - b[c].mean()) * dd).sum() / v) for c in cols})


def diff_bands(x: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Second method: hour-to-hour differences within a UTC day, and day-to-day differences."""
    same_day = pd.Series(x.index.floor("D"), index=x.index)
    hd = x.diff()
    hd = hd[same_day.eq(same_day.shift())]
    daily = x.groupby(x.index.floor("D")).mean()
    daily = daily.reindex(pd.date_range(daily.index[0], daily.index[-1], freq="D"))
    return {"intraday": hd, "days": daily.diff()}


def local_margin(s: pd.Series) -> float:
    """Fuel part of the margin (g/kWh of demand change), excluding the import share."""
    return float(sum(s[f] * EF[f] for f in FUELS))


def average_intensity(x: pd.DataFrame) -> float:
    g = x[FUELS].sum()
    return float(sum(g[f] * EF[f] for f in FUELS) / g.sum())


# ---------------------------------------------------------------- experiment

def per_ba(df: pd.DataFrame, min_demand: float = 50.0, method: str = "bands") -> pd.DataFrame:
    """Response shares and margins per BA and band, with interconnection-level import margins."""
    split = bands if method == "bands" else diff_bands
    keys = BANDS if method == "bands" else ("intraday", "days")
    rows, agg = [], {}
    for ic in ("west", "east", "texas"):
        sub = df[df.ba.map(interconnection) == ic]
        # aggregate: demand of BAs that report it, generation of all BAs (incl. generation-only)
        a = sub.groupby("utc")[FUELS + ["demand"]].sum(min_count=1)
        a = clean(a)
        bb = split(a)
        agg[ic] = {}
        for k in keys:
            s = shares(bb[k])
            lm = local_margin(s)
            agg[ic][k] = lm / (1.0 - s["imports"]) if 1.0 - s["imports"] > 0.2 else np.nan
    for ba, g in df.groupby("ba"):
        g = g.set_index("utc")
        if g["demand"].isna().mean() > 0.5 or g["demand"].mean() < min_demand:
            continue
        x = clean(g[FUELS + ["demand"]].astype(float))
        if x["demand"].notna().sum() < 24 * 200:
            continue
        gen = x[FUELS].sum()
        hydro_frac = float(gen["hydro"] / gen.sum()) if gen.sum() > 0 else np.nan
        avg = average_intensity(x.dropna())
        bb = split(x)
        ic = interconnection(ba)
        for k in keys:
            s = shares(bb[k])
            m = local_margin(s) + s["imports"] * agg[ic][k]
            rows.append({"ba": ba, "interconnection": ic, "band": k, "hydro_frac": hydro_frac,
                         "import_frac": float(x["imports"].mean() / x["demand"].mean()),
                         "demand_mw": float(x["demand"].mean()), "average": avg,
                         **{f"share_{c}": s[c] for c in SOURCES}, "m_ext": agg[ic][k], "margin": m})
    return pd.DataFrame(rows)


def summarise(r: pd.DataFrame, hydro_cut: float = 0.5) -> pd.DataFrame:
    """Medians by group (hydro-dominated vs the rest) and band."""
    r = r.assign(group=np.where(r.hydro_frac >= hydro_cut, "hydro", "other"))
    out = r.groupby(["group", "band"]).agg(n=("ba", "nunique"), hydro_share=("share_hydro", "median"),
                                           import_share=("share_imports", "median"),
                                           fossil_share=("share_gas", "median"),
                                           margin=("margin", "median"), average=("average", "median"))
    return out.reset_index()


def migration_table(r: pd.DataFrame, hydro_cut: float = 0.5) -> pd.DataFrame:
    """Per hydro BA: the signal spatial migration is scored on (average) vs the margin of an added
    day of energy (days band) and of a reshaping within the day (intraday band)."""
    h = r[r.hydro_frac >= hydro_cut].pivot_table(index="ba", columns="band",
                                                    values=["margin", "share_hydro", "share_imports"])
    h.columns = [f"{a}_{b}" for a, b in h.columns]
    avg = r.groupby("ba")[["average", "hydro_frac", "demand_mw"]].first()
    t = avg.join(h, how="inner")
    t["ratio_days"] = t["margin_days"] / t["average"]
    return t.reset_index()


NORTHWEST = ["BPAT", "CHPD", "DOPD", "GCPD", "SCL", "TPWR", "PSEI", "PGE", "PACW", "AVA"]


def region(df: pd.DataFrame, members, method: str = "bands", m_ext: dict | None = None) -> pd.DataFrame:
    """Response shares and margins of an aggregate of BAs, band by band.

    m_ext (band -> g/kWh) prices the aggregate's net imports; if None they get the aggregate's own
    local margin (appropriate for a whole interconnection, whose imports are small)."""
    a = df[df.ba.isin(list(members))].groupby("utc")[FUELS + ["demand"]].sum(min_count=1)
    x = clean(a)
    split = bands if method == "bands" else diff_bands
    gen = x[FUELS].sum()
    rows = []
    for k, b in split(x).items():
        s = shares(b)
        lm = local_margin(s)
        own = lm / (1.0 - s["imports"]) if 1.0 - s["imports"] > 0.2 else np.nan
        ext = (m_ext or {}).get(k, own)
        rows.append({"band": k, "method": method, **{f"share_{c}": s[c] for c in SOURCES},
                     "local_margin": lm, "m_ext": ext, "margin": lm + s["imports"] * ext,
                     "average": average_intensity(x.dropna()), "hydro_frac": float(gen["hydro"] / gen.sum()),
                     "import_frac": float(x["imports"].mean() / x["demand"].mean())})
    return pd.DataFrame(rows)


def dispersion(r: pd.DataFrame, ic: str = "west", band: str = "weeks") -> dict:
    """Demand-weighted spread across one interconnection's BAs of the average signal and of a band's
    margin. Spatial migration inside an interconnection is worth the spread of the signal it moves along."""
    q = r[(r.interconnection == ic) & (r.band == band)]
    w = q["demand_mw"] / q["demand_mw"].sum()

    def wstd(v):
        mu = float((w * v).sum())
        return float(np.sqrt((w * (v - mu) ** 2).sum()))
    return {"ic": ic, "band": band, "n": len(q), "std_average": wstd(q["average"]), "std_margin": wstd(q["margin"]),
            "mean_average": float((w * q["average"]).sum()), "mean_margin": float((w * q["margin"]).sum())}


def emissions_regression(df: pd.DataFrame, members, ic_members=None) -> pd.DataFrame:
    """Second, independent derivation of a region's consequential margin: regress the whole
    interconnection's emissions on the region's demand and the rest of the interconnection's
    demand, band by band (no import pricing, no share decomposition). Unidentified where the two
    demands move together (reported as corr)."""
    ic_members = set(ic_members or WEST)
    members = set(members)
    w = df[df.ba.isin(ic_members)].copy()
    w["E"] = sum(w[f] * EF[f] for f in FUELS)
    w["inside"] = np.where(w.ba.isin(members), w["demand"], 0.0)
    w["outside"] = np.where(~w.ba.isin(members), w["demand"], 0.0)
    a = w.groupby("utc")[FUELS + ["demand", "E", "inside", "outside"]].sum(min_count=1)
    rows = []
    for k, b in bands(clean(a)).items():
        b = b[["E", "inside", "outside"]].dropna()
        X = np.c_[b.inside - b.inside.mean(), b.outside - b.outside.mean()]
        c = np.linalg.lstsq(X, b.E - b.E.mean(), rcond=None)[0]
        rows.append({"band": k, "dE_d_inside": float(c[0]), "dE_d_outside": float(c[1]),
                     "corr": float(np.corrcoef(b.inside, b.outside)[0, 1])})
    return pd.DataFrame(rows)
