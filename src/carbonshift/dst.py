"""F71: daylight saving time is the grid's own carbon-aware shifting experiment.

Every carbon-aware result (F1-F70 here, and the field) scores a load shift with a modelled
signal: the hour's average intensity, or a regression marginal factor estimated from how
generation *co-moves* with demand (F17, F68, F70). Neither is a causal measurement of what
happens when load is re-timed, and F50 showed that a data-centre fleet's own shift is far too
small to measure. Twice a year, though, society re-times every clock-bound load by one hour
relative to the sun and to UTC, overnight, by law: the daylight-saving-time (DST) switch.
It is energy-neutral to first order, announced years ahead, and orthogonal to weather; and
Arizona (AZPS, SRP, TEPC), which keeps standard time, is a built-in placebo.

Design (per BA and transition; all hours UTC):
  * profiles P(h) = mean over the 7 days before / after the transition (transition day and
    the day after it excluded);
  * drift removal: the same after-minus-before difference at placebo Sundays 2, 3 and 4 weeks
    on both sides, averaged (symmetric, so a linear seasonal drift cancels);
  * clock template T(h) = P_before(h + 1) - P_before(h) in spring (activity one hour earlier
    in UTC) and P_before(h - 1) - P_before(h) in autumn; the clock-bound share is
    kappa = <dD, T> / <T, T>;
  * source responses (fuels and derived net imports, which sum to demand): OLS
    beta_s = <dG_s, dD> / <dD, dD> and, as the independent second estimate, the template
    (instrumental-variable) ratio beta_s^IV = <dG_s, T> / <dD, T>. Both sum to one over
    sources by the balance identity.
  * the carbon value of the re-timing: the gain / loss split of the response,
    v = sum_s F_s (beta_s^+ - beta_s^-), estimated with a constant (level nuisance) on the
    hours the clock fills (T > 0) and empties (T < 0), against the average signal's claim
    v_avg = <a, T+>/<1, T+> - <a, T->/<1, T->.

Placebo inference: every statistic is recomputed with a placebo Sunday in place of the true
transition (and the remaining placebos as drift control), giving its null distribution.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import timescale as ts

FUELS = ts.FUELS
SOURCES = ts.SOURCES
EF = dict(ts.EF)
# US DST transitions (2nd Sunday of March, 1st Sunday of November) in the committed years.
TRANSITIONS = {
    2022: ("2022-03-13", "2022-11-06"),
    2023: ("2023-03-12", "2023-11-05"),
    2024: ("2024-03-10", "2024-11-03"),
}
NO_DST = {"AZPS", "SRP", "TEPC"}      # Arizona keeps Mountain Standard Time all year
PLACEBO_WEEKS = (2, 3, 4)
WINDOW = 7


def events() -> list[tuple[pd.Timestamp, str]]:
    out = []
    for y in sorted(TRANSITIONS):
        sp, fa = TRANSITIONS[y]
        out += [(pd.Timestamp(sp), "spring"), (pd.Timestamp(fa), "fall")]
    return out


def profile(x: pd.DataFrame, t0: pd.Timestamp, side: str, cols, window: int = WINDOW) -> pd.DataFrame | None:
    """Mean UTC-hour profile (24 x cols) over `window` complete days before or after day t0.

    The day of the transition and the day after it are skipped, so no window touches the
    23/25-hour civil day. Returns None if any day in the window is incomplete.
    """
    if side == "before":
        days = [t0 - pd.Timedelta(days=k) for k in range(1, window + 1)]
    else:
        days = [t0 + pd.Timedelta(days=k) for k in range(2, window + 2)]
    blocks = []
    for d in days:
        b = x.loc[d: d + pd.Timedelta(hours=23), cols]
        if len(b) != 24 or b.isna().any().any():
            return None
        blocks.append(b.to_numpy(float))
    return pd.DataFrame(np.mean(blocks, axis=0), columns=list(cols))


def diff(x: pd.DataFrame, t0: pd.Timestamp, cols, window: int = WINDOW) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    b, a = profile(x, t0, "before", cols, window), profile(x, t0, "after", cols, window)
    if a is None or b is None:
        return None
    return a - b, b


def template(before_demand: np.ndarray, season: str) -> np.ndarray:
    """One-hour clock shift of the pre-transition demand profile, in UTC (zero-sum)."""
    p = np.asarray(before_demand, float)
    return (np.roll(p, -1) - p) if season == "spring" else (np.roll(p, 1) - p)


def event_effect(x: pd.DataFrame, t0: pd.Timestamp, season: str, cols=None,
                 placebo_weeks=PLACEBO_WEEKS, window: int = WINDOW) -> dict | None:
    """Drift-corrected after-minus-before change at t0, plus the template and placebo changes.

    Returns dict(d=DataFrame 24 x cols, T=template, placebos=list of drift-corrected placebo
    changes, each with its own template), or None when data are missing.
    """
    cols = list(cols or (["demand"] + SOURCES))
    true = diff(x, t0, cols, window)
    if true is None:
        return None
    pl = {}
    for k in placebo_weeks:
        for sgn in (-1, 1):
            r = diff(x, t0 + pd.Timedelta(weeks=sgn * k), cols, window)
            if r is None:
                return None
            pl[sgn * k] = r
    drift = sum(r[0] for r in pl.values()) / len(pl)
    d = true[0] - drift
    T = template(true[1]["demand"].to_numpy(), season)
    placebos = []
    keys = list(pl)
    for k in keys:
        others = [pl[j][0] for j in keys if j != k]
        dk = pl[k][0] - sum(others) / len(others)
        placebos.append({"d": dk, "T": template(pl[k][1]["demand"].to_numpy(), season)})
    return {"d": d, "T": T, "before": true[1], "placebos": placebos}


def kappa(d: pd.DataFrame, T: np.ndarray) -> float:
    """Clock-bound share of the demand profile: projection of dD on the one-hour template."""
    return float(np.dot(d["demand"].to_numpy(), T) / np.dot(T, T))


def shares(ds: list[pd.DataFrame], Ts: list[np.ndarray], sources=SOURCES) -> pd.DataFrame:
    """Pooled OLS and template-IV response shares of each source to the DST demand change."""
    num_ols = {s: 0.0 for s in sources}
    num_iv = {s: 0.0 for s in sources}
    den_ols = den_iv = 0.0
    for d, T in zip(ds, Ts):
        D = d["demand"].to_numpy()
        den_ols += float(D @ D)
        den_iv += float(D @ T)
        for s in sources:
            g = d[s].to_numpy()
            num_ols[s] += float(g @ D)
            num_iv[s] += float(g @ T)
    return pd.DataFrame({"ols": {s: num_ols[s] / den_ols for s in sources},
                         "iv": {s: num_iv[s] / den_iv for s in sources}})


def split_response(ds: list[pd.DataFrame], Ts: list[np.ndarray], sources=SOURCES) -> pd.DataFrame:
    """Response shares in the hours the clock fills (T > 0) and empties (T < 0).

    Pooled regression of each source change on [event constant, dD * 1(T>0), dD * 1(T<0)];
    the event constants absorb any level change (lighting, heating) so only the re-timing
    identifies beta+ and beta-.
    """
    rows_X, rows_y = [], {s: [] for s in sources}
    n = len(ds)
    for i, (d, T) in enumerate(zip(ds, Ts)):
        D = d["demand"].to_numpy()
        c = np.zeros((24, n))
        c[:, i] = 1.0
        X = np.column_stack([c, D * (T > 0), D * (T < 0)])
        rows_X.append(X)
        for s in sources:
            rows_y[s].append(d[s].to_numpy())
    X = np.vstack(rows_X)
    out = {}
    for s in sources:
        y = np.concatenate(rows_y[s])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        out[s] = {"plus": coef[-2], "minus": coef[-1]}
    return pd.DataFrame(out).T


def avg_intensity(before: pd.DataFrame, ef=EF, imports_ef: float | None = None) -> np.ndarray:
    """Hourly average intensity of local generation (g/kWh) in the pre-transition profile."""
    g = before[FUELS].clip(lower=0)
    tot = g.sum(axis=1).to_numpy()
    e = sum(g[f].to_numpy() * ef[f] for f in FUELS)
    return e / tot


def retiming_value(split: pd.DataFrame, ef=EF, imports_ef: float = 0.0) -> float:
    """Causal carbon value of one MWh moved from emptied to filled hours (g/kWh; > 0 costs carbon)."""
    f = dict(ef)
    f["imports"] = imports_ef
    return float(sum(f[s] * (split.loc[s, "plus"] - split.loc[s, "minus"]) for s in split.index))


def claimed_value(a: np.ndarray, T: np.ndarray) -> float:
    """What the average signal says the same move is worth (g/kWh; > 0 costs carbon)."""
    tp, tm = np.clip(T, 0, None), np.clip(-T, 0, None)
    return float(a @ tp / tp.sum() - a @ tm / tm.sum())


def moved_energy(d: pd.DataFrame) -> float:
    """Energy re-timed per day (MWh): half the absolute hourly change of demand."""
    return float(0.5 * np.abs(d["demand"].to_numpy()).sum())


# ---------------------------------------------------------------- synthetic check

def synthetic(kappa_true: float = 0.4, beta: dict | None = None, noise: float = 0.0, seed: int = 0,
              days: int = 120, start: str = "2022-01-20", transition: str = "2022-03-13",
              season: str = "spring") -> pd.DataFrame:
    """A BA whose clock-bound load share kappa moves one hour in UTC at `transition`.

    Supply: solar/wind/nuclear fixed shapes; the demand change is met by sources in shares
    `beta` (default gas 0.7, coal 0.2, imports 0.1). Used to check that the estimators recover
    kappa and beta exactly at zero noise.
    """
    rng = np.random.default_rng(seed)
    beta = beta or {"gas": 0.7, "coal": 0.2, "imports": 0.1}
    idx = pd.date_range(start, periods=24 * days, freq="h")
    h = idx.hour.to_numpy()
    dayn = (idx.normalize() - idx[0].normalize()).days.to_numpy()
    shift = (idx.normalize() >= pd.Timestamp(transition)).astype(float)
    s = 1.0 if season == "spring" else -1.0
    clock = lambda hh: 1000 + 300 * np.sin(2 * np.pi * (hh - 14) / 24) + 150 * np.sin(4 * np.pi * (hh - 8) / 24)
    base = 5000 + 2.0 * dayn                                   # linear seasonal drift
    D = base + (1 - kappa_true) * clock(h) + kappa_true * ((1 - shift) * clock(h) + shift * clock(h + s))
    D = D + noise * rng.standard_normal(len(D))
    solar = 800 * np.clip(np.sin(np.pi * (h - 12) / 12), 0, None)
    x = pd.DataFrame(index=idx)
    x["demand"] = D
    resid = D - solar - 1500 - 300
    for f in FUELS:
        x[f] = 0.0
    x["solar"], x["nuclear"], x["wind"] = solar, 1500.0, 300.0
    for src, b in beta.items():
        if src != "imports":
            x[src] = b * resid
    x["imports"] = beta.get("imports", 0.0) * resid
    return x


# ---------------------------------------------------------------- second kappa estimator

def clock_lag(before: np.ndarray, after: np.ndarray, grid: int = 241) -> float:
    """Second, independent estimate of the clock shift: the sub-hour lag (hours, > 0 = earlier
    in UTC) that best aligns the after-profile with the before-profile.

    The before-profile is treated as a periodic signal and shifted by fractional lags with
    trigonometric (Fourier) interpolation; each profile is demeaned and the lag minimising
    the squared misfit (with a free amplitude) is returned. A load that is fully clock-bound
    gives 1 h (spring) or -1 h (fall); a sun- or weather-bound load gives 0.
    """
    b = np.asarray(before, float) - np.mean(before)
    a = np.asarray(after, float) - np.mean(after)
    B = np.fft.rfft(b)
    k = np.arange(len(B))
    best, arg = np.inf, 0.0
    for lag in np.linspace(-2, 2, grid):
        s = np.fft.irfft(B * np.exp(2j * np.pi * k * lag / 24), n=24)
        amp = float(a @ s / (s @ s))
        err = float(((a - amp * s) ** 2).sum())
        if err < best:
            best, arg = err, lag
    return arg


# ---------------------------------------------------------------- per-BA pipeline

def ba_events(x: pd.DataFrame, min_demand: float = 1000.0, placebo_weeks=PLACEBO_WEEKS,
              window: int = WINDOW) -> dict[str, list[dict]]:
    """Run event_effect for every BA (timescale.load() table) and every transition."""
    out = {}
    for ba, g in x.groupby("ba"):
        c = ts.clean(g.set_index("utc").drop(columns="ba"))
        if not np.isfinite(c.demand.mean()) or c.demand.mean() < min_demand:
            continue
        E = []
        for t0, season in events():
            e = event_effect(c, t0, season, placebo_weeks=placebo_weeks, window=window)
            if e is not None:
                e.update(t0=t0, season=season)
                E.append(e)
        if E:
            out[ba] = E
    return out


def pooled(E_by_ba: dict[str, list[dict]], bas, sources=SOURCES) -> pd.DataFrame:
    ds = [e["d"] for b in bas for e in E_by_ba[b]]
    Ts = [e["T"] for b in bas for e in E_by_ba[b]]
    return shares(ds, Ts, sources)


def bootstrap_pooled(E_by_ba, bas, n: int = 2000, seed: int = 0, sources=SOURCES) -> pd.DataFrame:
    """Cluster bootstrap over BAs (then events within the BA) of the pooled IV shares."""
    rng = np.random.default_rng(seed)
    bas = list(bas)
    rows = []
    for _ in range(n):
        pick = rng.choice(bas, size=len(bas), replace=True)
        ds, Ts = [], []
        for b in pick:
            E = E_by_ba[b]
            for j in rng.integers(0, len(E), size=len(E)):
                ds.append(E[j]["d"])
                Ts.append(E[j]["T"])
        rows.append(shares(ds, Ts, sources)["iv"])
    return pd.DataFrame(rows)
