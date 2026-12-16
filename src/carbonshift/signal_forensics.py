"""Signal forensics: does a zone's hourly carbon signal carry grid information? (F56)

Carbon-aware temporal shifting exploits the *within-day shape* of the signal. Where
Electricity Maps has no measured hourly generation it fills the hours with model
output (its methodology states this for zones with only monthly or yearly data). A
model leaves fingerprints that a measured trace almost never has:

* **flat**: the value never changes (no hourly information at all);
* **clipped**: long runs of an exactly repeated value at the top of the range, i.e.
  an estimator that saturates (e.g. a fossil share clipped at its bound), so the
  dirtiest hours of the day are one constant.

Two independent detectors are used:

1. *run statistics*: the share of hours inside runs of >= ``min_run`` identical
   consecutive values (to ``tol`` g/kWh). Measured mixes change every hour, so in a
   measured trace this share is ~0;
2. *ceiling mass*: the share of hours within ``tol`` of the month's maximum. A
   continuous measured signal has a single maximum per month (mass ~ 1/720).

What the fingerprints do to a shifting study. Write a zone's signal as c = g + e
where g is the grid and e the estimator. The saving of temporal shifting is a
within-day order statistic of c (F21, F38), so it measures g only where e is
small. In a clipped zone the hours the scheduler avoids are, by construction,
hours at the estimator's ceiling, so the share of the reported saving that comes
from escaping a ceiling hour is a direct measure of how much of that zone's saving
is the estimator's, not the grid's. ``ceiling_attribution`` computes it exactly
for the paper's 1-hour job with 24-hour slack.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .temporal import shift_one_zone


def run_lengths(ci: np.ndarray, tol: float = 0.05) -> np.ndarray:
    """Length of the run of identical consecutive values (|diff| <= tol) each hour belongs to."""
    ci = np.asarray(ci, dtype=float)
    same = np.abs(np.diff(ci)) <= tol
    starts = np.flatnonzero(np.concatenate(([True], ~same)))
    lens = np.diff(np.concatenate((starts, [len(ci)])))
    return np.repeat(lens, lens)


def plateau_share(ci: np.ndarray, min_run: int = 3, tol: float = 0.05) -> float:
    """Share of hours inside runs of at least ``min_run`` identical values."""
    return float((run_lengths(ci, tol) >= min_run).mean())


def ceiling_mask(ci: np.ndarray, index: pd.DatetimeIndex, tol: float = 0.05) -> np.ndarray:
    """Hours whose value is within ``tol`` of the maximum of their calendar month."""
    s = pd.Series(np.asarray(ci, dtype=float), index=index)
    mx = s.groupby(index.to_period("M")).transform("max")
    return (mx - s).to_numpy() <= tol


def classify(ci: np.ndarray, index: pd.DatetimeIndex, tol: float = 0.05) -> str:
    """'flat', 'clipped' or 'measured' from the two detectors."""
    ci = np.asarray(ci, dtype=float)
    if np.nanstd(ci) < 1e-9 or plateau_share(ci, 3, tol) > 0.95:
        return "flat"
    if plateau_share(ci, 3, tol) > 0.10 and ceiling_mask(ci, index, tol).mean() > 0.10:
        return "clipped"
    return "measured"


def ceiling_attribution(ci: np.ndarray, index: pd.DatetimeIndex, slack: int = 24, tol: float = 0.05) -> dict:
    """Split the 1-h-job deferral saving by whether the arrival hour sits at the ceiling.

    Returns the mean saving per arrival (g/kWh), the share of arrivals at the ceiling
    and the share of the total saving produced by arrivals at the ceiling.
    """
    ci = np.asarray(ci, dtype=float)
    r = shift_one_zone(ci, 1, slack)
    gain = r.baseline - r.defer
    at = ceiling_mask(ci, index, tol)[: len(gain)]
    tot = gain.sum()
    return {
        "saving": float(gain.mean()),
        "arrivals_at_ceiling": float(at.mean()),
        "saving_from_ceiling": float(gain[at].sum() / tot) if tot > 1e-9 else float("nan"),
    }


def forensics_table(df: pd.DataFrame, tol: float = 0.05) -> pd.DataFrame:
    """One row per zone of a (hours x zones) frame: detectors, class and saving split."""
    rows = []
    for z in df.columns:
        ci = df[z].to_numpy(dtype=float)
        rl = run_lengths(ci, tol)
        rows.append({
            "zone": z,
            "plateau_share": plateau_share(ci, 3, tol),
            "max_run_h": int(rl.max()),
            "ceiling_share": float(ceiling_mask(ci, df.index, tol).mean()),
            "class": classify(ci, df.index, tol),
            **ceiling_attribution(ci, df.index, 24, tol),
        })
    return pd.DataFrame(rows).set_index("zone")


def clock_share(ci: np.ndarray, index: pd.DatetimeIndex) -> float:
    """Share of the daily-trough saving kept by a schedule that reads only the clock.

    For each day, a 1-hour unit of work runs either at the day's true cleanest hour
    (oracle) or at the hour whose month x hour-of-day mean is lowest (clock: no daily
    information). Returns sum(mean - c[clock hour]) / sum(mean - min). A signal that
    is a fixed template plus a level gives 1; weather-driven grids give less.
    """
    s = pd.Series(np.asarray(ci, dtype=float), index=index)
    n = len(s) // 24 * 24
    s = s.iloc[:n]
    days = s.to_numpy().reshape(-1, 24)
    month = index[:n].month.to_numpy().reshape(-1, 24)[:, 0]
    templ = s.groupby([index[:n].month, index[:n].hour]).mean().unstack()
    pick = templ.loc[month].to_numpy().argmin(axis=1)
    mean = days.mean(axis=1)
    oracle = (mean - days.min(axis=1)).sum()
    clock = (mean - days[np.arange(len(days)), pick]).sum()
    return float(clock / oracle) if oracle > 0 else float("nan")
