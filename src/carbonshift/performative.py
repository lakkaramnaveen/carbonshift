"""Goodhart's law for marginal emission factors: the fleet that follows a signal corrupts its estimate (F44).

Regression marginal emission factors (MEFs; Siler-Evans et al. 2012, Holland and
Mansur 2008) are identified only if the load changes they regress on are
exogenous to everything else that moves emissions. Carbon-aware load is, by
design, not exogenous: it rises when renewables rise. Once a fleet follows a
*state-dependent* signal (e.g. the real-time average intensity), the provider who
re-estimates the MEF from the new data attributes part of the renewable-driven
drop in fossil output to the fleet's extra load.

Exact identity (OLS through the origin, per season x hour bin b, first
differences). With clean data (dL, dE), clean slope m_b = sum dL dE / sum dL^2,
clean residual r = dE - m_b dL, fleet shift dF and the fleet's true emission
increment dg,

    m'_b - m_b = [ sum dF r  +  sum (dL + dF)(dg - m_b dF) ] / sum (dL + dF)^2 .
                   ^ endogeneity     ^ the margin really moved

The first term is the omitted-variable (Goodhart) bias: zero if the fleet's moves
are uncorrelated with the residual (any pure clock schedule that repeats every
day within a bin is nearly so); negative when the fleet loads into hours where
renewables push fossil output down. In the experiments the fleet's true response
is set to the clean MEF, so any change in the re-estimated MEF is pure
estimation artefact, not a change in the grid.

Data: CAISO hourly (data/caiso), emissions = 490 g/kWh x thermal + 428 g/kWh x
imports (gas lifecycle median as in eia930.py; CARB unspecified-import factor).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from carbonshift.curtailment import caiso_hourly
from carbonshift.facility import capped_shift

GAS_G_KWH = 490.0
IMPORT_G_KWH = 428.0
SEASON = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}


def caiso_grid(year: int) -> pd.DataFrame:
    """Whole days of CAISO load (MWh), emissions (kg) and season x hour bin labels."""
    d = caiso_hourly(year).copy()
    n = (len(d) // 24) * 24
    d = d.iloc[:n].reset_index(drop=True)
    d["emis_kg"] = GAS_G_KWH * d.thermal + IMPORT_G_KWH * d.imports  # MWh x g/kWh = kg
    d["average"] = d.emis_kg / d.load  # g/kWh
    d["bin"] = d.date.dt.month.map(SEASON) * 24 + (d.hour - 1)
    return d


def _demean(x: np.ndarray, b: np.ndarray, nbins: int) -> np.ndarray:
    return x - (np.bincount(b, x, minlength=nbins) / np.maximum(np.bincount(b, minlength=nbins), 1))[b]


def mef_bins(x: np.ndarray, emis: np.ndarray, bins: np.ndarray, nbins: int = 96, intercept: bool = True) -> np.ndarray:
    """Siler-Evans MEF per bin: OLS of dE on dx (bin of the later hour), with a bin intercept by default."""
    dx, de, b = np.diff(x), np.diff(emis), np.asarray(bins)[1:]
    if intercept:
        dx, de = _demean(dx, b, nbins), _demean(de, b, nbins)
    num = np.bincount(b, dx * de, minlength=nbins)
    den = np.bincount(b, dx * dx, minlength=nbins)
    return num / np.where(den > 0, den, np.nan)


def bias_decomposition(x, emis, fleet, fleet_emis, bins, nbins: int = 96, intercept: bool = True) -> pd.DataFrame:
    """Exact split of the re-estimated MEF change into endogeneity and true-margin terms, per bin.

    ``x`` is the provider's regressor (demand or net load), ``fleet`` the fleet's change in
    draw relative to the data, ``fleet_emis`` the true emission change it causes.
    """
    b = np.asarray(bins)[1:]
    dl, de, df, dg = (np.diff(np.asarray(v, dtype=float)) for v in (x, emis, fleet, fleet_emis))
    if intercept:
        dl, de, df, dg = (_demean(v, b, nbins) for v in (dl, de, df, dg))
    m = mef_bins(x, emis, bins, nbins, intercept)
    r = de - m[b] * dl
    den = np.bincount(b, (dl + df) ** 2, minlength=nbins)
    endo = np.bincount(b, df * r, minlength=nbins) / den
    moved = np.bincount(b, (dl + df) * (dg - m[b] * df), minlength=nbins) / den
    return pd.DataFrame({"bin": np.arange(nbins), "m_clean": m, "endogeneity": endo, "moved": moved,
                         "m_reest": m + endo + moved})


def fleet_draw(signal: np.ndarray, size_mw: float, phi: float = 0.5, cap: float = 1.2, slack: int = 24) -> np.ndarray:
    """Hourly draw (MW) of a fleet of mean load ``size_mw`` scheduling on ``signal``."""
    r = capped_shift(np.asarray(signal, dtype=float), phi, cap, slack)
    return size_mw * ((1.0 - phi) + r.served)


def clock_of(x: np.ndarray, bins: np.ndarray, nbins: int = 96) -> np.ndarray:
    """The season x hour mean of a series: its pure-clock version."""
    s = np.bincount(bins, x, minlength=nbins) / np.maximum(np.bincount(bins, minlength=nbins), 1)
    return s[bins]


SIGNALS = ("average", "net_load", "average_clock", "mef_clock")
ESTIMATORS = ("demand", "net_load")


def experiment(year: int, size_mw: float, signal: str, estimator: str = "net_load",
               phi: float = 0.5, cap: float = 1.2, slack: int = 24) -> dict:
    """Re-estimate the MEF after a fleet of ``size_mw`` follows ``signal``.

    Structural truth: fossil + import emissions respond to *net load* (demand - solar - wind)
    with the clean net-load MEF of each bin (with intercept), so the fleet's true emission
    change is m_net[b] x shift. The provider regresses on ``estimator`` ('demand', the
    textbook Siler-Evans choice, or 'net_load', best practice) before and after the fleet.
    Signals: 'average' (real-time average intensity), 'net_load' (real-time net load, a
    'run when renewables are high' rule), and their clock versions 'average_clock' and
    'mef_clock' (the clean net-load MEF of the bin).
    """
    d = caiso_grid(year)
    bins = d.bin.to_numpy()
    load, emis = d.load.to_numpy(), d.emis_kg.to_numpy()
    net = load - d.solar.to_numpy() - d.wind.to_numpy()
    m_true = mef_bins(net, emis, bins)
    sig = {"average": d.average.to_numpy(), "net_load": net,
           "average_clock": clock_of(d.average.to_numpy(), bins), "mef_clock": m_true[bins]}[signal]
    shift = fleet_draw(sig, size_mw, phi, cap, slack) - size_mw  # MW vs running flat, zero mean per day
    true_g = m_true[bins] * shift  # kg
    x = {"demand": load, "net_load": net}[estimator]
    dec = bias_decomposition(x, emis, shift, true_g, bins)
    m_pre, m_post = dec.m_clean.to_numpy(), dec.m_reest.to_numpy()
    base = float((m_true[bins] * size_mw).sum())
    true_saving = -float(true_g.sum())
    pre, post = -float((m_pre[bins] * shift).sum()), -float((m_post[bins] * shift).sum())
    w = np.bincount(bins, np.abs(shift), minlength=96)
    w = w / w.sum()
    return {"year": year, "size_mw": size_mw, "signal": signal, "estimator": estimator,
            "share_of_load": size_mw / load.mean(),
            "true_saving_pct": 100 * true_saving / base, "claimed_pre_pct": 100 * pre / base,
            "claimed_post_pct": 100 * post / base,
            "endogeneity_g": float((w * dec.endogeneity).sum()), "moved_g": float((w * dec.moved).sum()),
            "mean_abs_mef_change_g": float((w * np.abs(m_post - m_pre)).sum())}
