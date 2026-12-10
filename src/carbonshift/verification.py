"""Can anyone measure a carbon-aware saving? Switchback trials and the verification gap (F50).

Every carbon-aware saving in the literature is a model output: the schedule's draw
multiplied by a signal. The grid effect itself, the change in what power plants emit,
has never been observed, and F44 shows the observational route (re-estimating a
marginal emission factor from data the fleet produced) is biased by the fleet itself.

Causal inference has a standard answer for a single unit whose treatment can be
switched on and off over time: the *switchback* experiment (Bojinov, Simchi-Levi and
Zhao, Management Science 2023), randomising whole periods between treatment and
control. Here a period is one day, the fleet places each day's flexible work within that
day (day windows, so no carryover across midnight), and the outcome is the grid's daily
emissions. Randomisation makes the difference in means unbiased whatever the fleet's
schedule correlates with (this is what defeats Goodhart, F44); its precision is set by
the grid's own day-to-day emission noise that controls cannot explain.

Exact facts used:

* Bernoulli(p) assignment, N days, residual sd sigma (after controls): the OLS treatment
  coefficient has standard error sigma / sqrt(N p (1 - p)), so the minimum detectable
  effect at two-sided level alpha and power 1 - beta is
  MDE = (z_{1-alpha/2} + z_{1-beta}) sigma / sqrt(N p (1 - p))   (2.80 sigma/sqrt(N p(1-p))).
* The effect is energy neutral within each day (the fleet moves, it does not add, work),
  so daily load is a valid control: the treatment does not change it.
* Days to detect a fleet of mean load P with true daily effect tau(P):
  N*(P) = 7.84 sigma^2 / (p (1 - p) tau(P)^2). tau is linear in P for a linear margin but
  saturates once curtailment is exhausted (F24), so N* need not fall below a year at any P.

Structural truth (CAISO, as in F24/F28/F44): an extra MWh in hour t first absorbs curtailed
renewable output C_t (free), the rest is met at the clean net-load marginal emission
factor of its season x hour bin (F44), or at a flat 490 g/kWh gas margin (sensitivity).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from carbonshift.performative import caiso_grid, mef_bins

Z_80 = float(stats.norm.ppf(0.975) + stats.norm.ppf(0.80))  # 2.8016


def mde(sigma: float, n: int, p: float = 0.5, z: float = Z_80) -> float:
    """Minimum detectable effect of a Bernoulli(p) switchback with N periods and residual sd sigma."""
    return z * sigma / np.sqrt(n * p * (1.0 - p))


def days_needed(sigma: float, tau: float, p: float = 0.5, z: float = Z_80) -> float:
    """Periods needed to detect a true effect tau at the given power (inverse of `mde`)."""
    tau = abs(tau)
    return np.inf if tau == 0 else (z * sigma / tau) ** 2 / (p * (1.0 - p))


def waterfill_days(signal: np.ndarray, phi: float, cap: float) -> np.ndarray:
    """Per-unit draw of a fleet that places each day's flexible work 24*phi in that day's lowest-signal hours.

    Always-on base 1 - phi; each hour can take at most cap - (1 - phi) of flexible work. This is
    the exact LP optimum for a linear objective with day windows (greedy = water-filling, F21).
    Ties are broken by hour order (stable sort).
    """
    s = np.asarray(signal, dtype=float)
    days = s.reshape(-1, 24)
    room = cap - (1.0 - phi)
    if room * 24 < 24 * phi - 1e-12:
        raise ValueError("cap too small to serve the day's work")
    order = np.argsort(days, axis=1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(24)[None, :].repeat(len(days), 0), axis=1)
    work = 24 * phi
    full = int(np.floor(work / room + 1e-12))
    rest = work - full * room
    flex = np.where(rank < full, room, np.where(rank == full, rest, 0.0))
    return ((1.0 - phi) + flex).ravel()


def grid_panel(years=(2021, 2022, 2023, 2024)) -> pd.DataFrame:
    """Hourly CAISO grid for whole days of the given years, with the clean net-load MEF per bin (per year)."""
    out = []
    for y in years:
        d = caiso_grid(y)
        net = (d.load - d.solar - d.wind).to_numpy()
        m = mef_bins(net, d.emis_kg.to_numpy(), d.bin.to_numpy())
        d["net"] = net
        d["mef"] = np.clip(m[d.bin.to_numpy()], 0.0, None)  # g/kWh = kg/MWh
        d["year"] = y
        out.append(d)
    return pd.concat(out, ignore_index=True)


def fleet_effect(g: pd.DataFrame, size_mw: float, schedule: str = "average", truth: str = "mef",
                 phi: float = 0.5, cap: float = 1.42) -> np.ndarray:
    """True daily change in grid emissions (kg; negative = saving) of a carbon-aware fleet vs running flat.

    ``schedule``: 'average' (the fleet follows the real-time average intensity, as every tool does)
    or 'oracle' (it follows the true zero-size marginal: 0 in curtailed hours, else the margin).
    ``truth``: 'mef' (clean net-load MEF bins) or 'gas' (flat 490 g/kWh); curtailment is free in both.
    """
    margin = g.mef.to_numpy() if truth == "mef" else np.full(len(g), 490.0)
    C = g.curtail.to_numpy()
    sig = g.average.to_numpy() if schedule == "average" else np.where(C > 0, 0.0, margin)
    draw = size_mw * waterfill_days(sig, phi, cap)
    flat = np.full(len(g), float(size_mw))
    e1 = margin * np.maximum(0.0, draw - C)
    e0 = margin * np.maximum(0.0, flat - C)
    return (e1 - e0).reshape(-1, 24).sum(axis=1)


def daily_outcomes(g: pd.DataFrame) -> pd.DataFrame:
    """Daily grid emissions (kg) and exogenous controls (MWh) for the switchback regression."""
    d = g.assign(day=np.repeat(np.arange(len(g) // 24), 24))
    # positional hours (caiso_grid keeps whole 24-row blocks), so DST days cannot leave gaps
    hours = pd.DataFrame(d.net.to_numpy().reshape(-1, 24), columns=[f"net_h{h}" for h in range(1, 25)])
    agg = d.groupby("day").agg(emis=("emis_kg", "sum"), load=("load", "sum"), solar=("solar", "sum"),
                               wind=("wind", "sum"), year=("year", "first"), date=("date", "first"))
    agg["month"] = pd.to_datetime(agg.date).dt.month
    agg["dow"] = pd.to_datetime(agg.date).dt.dayofweek
    return agg.join(hours)


CONTROLS = {
    "none": [],
    "calendar": ["C(year)", "C(month)", "C(dow)"],
    "weather": ["C(year)", "C(month)", "C(dow)", "load", "solar", "wind"],
    "hourly_net": ["C(year)", "C(month)", "C(dow)", "load", "solar", "wind"] + [f"net_h{h}" for h in range(1, 25)],
}


def design_matrix(df: pd.DataFrame, tier: str) -> np.ndarray:
    """Controls as a dense matrix with an intercept (dummies for C(...) terms, drop-first)."""
    cols = [np.ones(len(df))]
    for c in CONTROLS[tier]:
        if c.startswith("C("):
            v = df[c[2:-1]].to_numpy()
            for lev in np.unique(v)[1:]:
                cols.append((v == lev).astype(float))
        else:
            x = df[c].to_numpy(dtype=float)
            cols.append((x - x.mean()) / (x.std() or 1.0))
    return np.column_stack(cols)


def residual_sd(df: pd.DataFrame, tier: str, by_year: bool = False) -> float:
    """Residual sd of daily emissions after the control tier (dof-corrected).

    ``by_year`` refits the controls within each calendar year and pools the residual
    variance: the noise a one-year trial, which estimates its own controls, faces.
    """
    if by_year:
        v = [(_sd_fit(sub, tier), len(sub))
             for _, sub in df.groupby("year")]
        return float(np.sqrt(sum(s * s * n for s, n in v) / sum(n for _, n in v)))
    return _sd_fit(df, tier)


def _sd_fit(df: pd.DataFrame, tier: str) -> float:
    X = design_matrix(df, tier)
    X = X[:, (X.std(axis=0) > 0) | (np.arange(X.shape[1]) == 0)]
    y = df.emis.to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(np.sqrt((r @ r) / (len(y) - np.linalg.matrix_rank(X))))


def residuals(df: pd.DataFrame, tier: str) -> np.ndarray:
    """Daily emission residuals after the control tier."""
    X = design_matrix(df, tier)
    X = X[:, (X.std(axis=0) > 0) | (np.arange(X.shape[1]) == 0)]
    y = df.emis.to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return y - X @ beta


def paired_sd(df: pd.DataFrame, tier: str, by_year: bool = False) -> float:
    """Effective residual sd of a paired switchback (one random day of each consecutive pair treated).

    The paired estimator is the mean over N/2 pairs of +-(r_a - r_b), so its variance is
    2 Var(r_a - r_b) / N; written as 4 sigma_eff^2 / N (the Bernoulli form, p = 1/2),
    sigma_eff^2 = Var(r_a - r_b) / 2 = sigma^2 (1 - rho_1) for a stationary residual.
    """
    if by_year:
        v = [(paired_sd(sub, tier), len(sub)) for _, sub in df.groupby("year")]
        return float(np.sqrt(sum(s * s * n for s, n in v) / sum(n for _, n in v)))
    r = residuals(df, tier)
    n = len(r) // 2 * 2
    d = r[0:n:2] - r[1:n:2]
    return float(np.sqrt(np.mean(d ** 2) / 2.0))


def switchback_estimate(y0: np.ndarray, tau: np.ndarray, z: np.ndarray, X: np.ndarray,
                        groups: np.ndarray | None = None) -> tuple[float, float]:
    """OLS treatment coefficient and classical SE for outcomes y0 + z*tau on [X, z].

    With ``groups`` (pair labels) the regression is run within groups (pair fixed effects).
    """
    y = y0 + z * tau
    A = np.column_stack([X, z])
    lost = 0
    if groups is not None:
        _, inv = np.unique(groups, return_inverse=True)
        cnt = np.bincount(inv)

        def within(v):
            v = np.atleast_2d(v.T).T
            means = np.stack([np.bincount(inv, v[:, j]) / cnt for j in range(v.shape[1])], axis=1)
            return v - means[inv]

        y = within(y)[:, 0]
        A = within(A)
        A = A[:, np.abs(A).sum(axis=0) > 1e-9]
        lost = len(cnt)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ beta
    dof = len(y) - np.linalg.matrix_rank(A) - lost
    s2 = (r @ r) / dof
    cov = s2 * np.linalg.pinv(A.T @ A)
    return float(beta[-1]), float(np.sqrt(cov[-1, -1]))


def monte_carlo(df: pd.DataFrame, tau: np.ndarray, tier: str, n_days: int, reps: int = 1000,
                design: str = "bernoulli", seed: int = 0) -> dict:
    """Empirical bias, sd, mean SE and power of a switchback over random windows of n_days real days.

    ``design``: 'bernoulli' (each day treated with probability 1/2) or 'paired' (one random day
    of each consecutive pair treated, analysed with pair fixed effects).
    """
    rng = np.random.default_rng(seed)
    X_all = design_matrix(df, tier)
    y0_all = df.emis.to_numpy(dtype=float)
    N = len(df)
    n_days = min(n_days, N) // 2 * 2
    est, se, truth = np.empty(reps), np.empty(reps), np.empty(reps)
    for k in range(reps):
        s = rng.integers(0, N - n_days + 1)
        idx = np.arange(s, s + n_days)
        groups = None
        if design == "bernoulli":
            z = (rng.random(n_days) < 0.5).astype(float)
        else:
            first = rng.random(n_days // 2) < 0.5
            z = np.column_stack([first, ~first]).ravel().astype(float)
            groups = np.repeat(np.arange(n_days // 2), 2)
        X = X_all[idx]
        keep = X.std(axis=0) > 0
        keep[0] = groups is None
        est[k], se[k] = switchback_estimate(y0_all[idx], tau[idx], z, X[:, keep], groups)
        truth[k] = tau[idx].mean()
    crit = stats.norm.ppf(0.975)
    return {"true_mean_kg": float(truth.mean()), "mean_est_kg": float(est.mean()),
            "bias_kg": float((est - truth).mean()), "sd_est_kg": float((est - truth).std(ddof=1)),
            "mean_se_kg": float(se.mean()), "power": float(np.mean(np.abs(est / se) > crit)),
            "wrong_sign_sig": float(np.mean((np.sign(est) != np.sign(truth.mean())) & (np.abs(est / se) > crit)))}


def before_after(df: pd.DataFrame, tier: str = "weather") -> pd.DataFrame:
    """Observational alternative: year-to-year change in mean daily emissions after controls (no year FE).

    A fleet switched on at a year boundary is confounded with this drift; its size is the
    bias floor of any before/after claim.
    """
    t = [c for c in CONTROLS[tier] if c != "C(year)"]
    sub = df
    cols = [np.ones(len(sub))]
    for c in t:
        if c.startswith("C("):
            v = sub[c[2:-1]].to_numpy()
            for lev in np.unique(v)[1:]:
                cols.append((v == lev).astype(float))
        else:
            x = sub[c].to_numpy(dtype=float)
            cols.append((x - x.mean()) / x.std())
    X = np.column_stack(cols)
    y = sub.emis.to_numpy(dtype=float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = pd.Series(y - X @ beta, index=sub.index)
    m = r.groupby(sub.year).mean()
    return pd.DataFrame({"year": m.index[1:], "drift_kg_per_day": np.diff(m.to_numpy())})


def claimed_effect(g: pd.DataFrame, size_mw: float, schedule: str = "average", truth: str = "mef",
                   phi: float = 0.5, cap: float = 1.42) -> np.ndarray:
    """Daily saving (kg, negative = saving) the operator books on the real-time average signal."""
    margin = g.mef.to_numpy() if truth == "mef" else np.full(len(g), 490.0)
    C = g.curtail.to_numpy()
    sig = g.average.to_numpy() if schedule == "average" else np.where(C > 0, 0.0, margin)
    shift = size_mw * (waterfill_days(sig, phi, cap) - 1.0)
    return (g.average.to_numpy() * shift).reshape(-1, 24).sum(axis=1)
