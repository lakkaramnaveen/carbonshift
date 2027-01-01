"""The wires are a carbon signal (F72).

Every carbon signal used for carbon-aware computing prices a kWh *at the generator*
(average or marginal g per kWh generated) and every scheduler treats a kWh drawn at
the meter as a kWh generated. Between them sit the wires, and resistive (I^2 R)
losses are quadratic in flow. With variable losses l_t = a D_t^2 in a network serving
demand D_t, one more kWh drawn at hour t costs 1 + mu_t kWh of generation, with

    mu_t = dl_t / dD_t = 2 a D_t = 2 lam_v D_t E[D] / E[D^2],

where lam_v = sum l / sum D is the variable-loss share of energy (calibration). The
*marginal* loss rate is therefore about twice the *average* one and it tracks load,
the textbook result of the energy-efficiency literature (Lazar & Baldwin, RAP 2011)
that carbon-aware scheduling has not used.

Decomposition lemma (exact, first order in the fleet). For a schedule x (mean 1 per
day) and a flat baseline, the consequential emission saving per kWh of mean load is

    S = mean_t m_t (1 + mu_t)(1 - x_t) = S_signal + S_wires,
    S_wires = mean_t m_t mu_t (1 - x_t),

The wires term splits into a *scale* part mu_bar * S_signal (average losses: every kWh,
shifted or not, costs 1 + mu_bar, so the schedule is unchanged and only the reported
size moves) and a *timing* part mean_t m_t (mu_t - mu_bar)(1 - x_t), the only part that
is a signal. The generation (energy) saved is E_wires = mean_t mu_t (1 - x_t)
= -2a * mean over days of within-day cov(D, x) (because each day's (1 - x) sums to 0).
E_wires is a cut, not a move: it is energy that is never generated, so under a binding
clean-energy target set on *sales* (every US RPS) it survives whole, while the
re-timing term S_signal collapses to the fossil-margin term of F68.

Finite fleet. With fleet size F (MW of mean load) the exact loss change is
a sum_t [2 F D_t (x_t - 1) + F^2 (x_t^2 - 1)]; the second term is the fleet's own
I^2 R and it is always >= 0 (Jensen), so the wires' dividend changes sign at

    F* = 2 sum_t D_t (1 - x_t) / sum_t (x_t^2 - 1).
"""

from __future__ import annotations

import numpy as np

# Calibrations (shares of delivered energy that are variable, I^2 R, losses).
#  - 'transmission': a data centre connects at high voltage; only bulk-system losses apply
#    (US transmission losses are roughly 2% of energy; treated as all variable).
#  - 'td': the full T&D system (EIA: ~5% of electricity is lost in T&D) with ~70% of it
#    variable (the rest is transformer no-load loss, which no schedule changes).
CALIBRATIONS = {"transmission": 0.02, "td": 0.05 * 0.7}


def loss_coeff(D: np.ndarray, lam_v: float) -> float:
    """a in l = a D^2 so that variable losses are lam_v of delivered energy."""
    D = np.asarray(D, dtype=float)
    return float(lam_v * D.sum() / (D ** 2).sum())


def marginal_loss_factor(D: np.ndarray, lam_v: float) -> np.ndarray:
    """mu_t = 2 a D_t (kWh of extra generation per extra kWh drawn at hour t)."""
    D = np.asarray(D, dtype=float)
    return 2.0 * loss_coeff(D, lam_v) * D


def decompose(m: np.ndarray, draw: np.ndarray, mu: np.ndarray) -> dict[str, float]:
    """Saving of a schedule vs flat draw, split into the signal term and the wires term."""
    n = len(draw)
    m = np.asarray(m, float)[:n]
    mu = np.asarray(mu, float)[:n]
    y = 1.0 - np.asarray(draw, float)
    sig = float(np.mean(m * y))
    wires = float(np.mean(m * mu * y))
    mubar = float(mu.mean())
    timing = float(np.mean(m * (mu - mubar) * y))
    return {"signal": sig, "wires": wires, "total": sig + wires, "scale": mubar * sig,
            "timing": timing, "energy": float(np.mean(mu * y))}


def self_loss(D: np.ndarray, draw: np.ndarray, lam_v: float, F: float) -> float:
    """The fleet's own I^2 R (MWh per MWh of fleet energy): a F mean(x^2 - 1) >= 0 (Jensen)."""
    n = len(draw)
    a = loss_coeff(D, lam_v)
    x = np.asarray(draw, float)
    return float(a * F * np.mean(x ** 2 - 1.0))


def wires_energy_cov(D: np.ndarray, draw: np.ndarray, lam_v: float) -> float:
    """Second derivation of E_wires: -2a * mean over days of within-day cov(D, x)."""
    n = len(draw)
    a = loss_coeff(D, lam_v)
    d = np.asarray(D, float)[:n].reshape(-1, 24)
    x = np.asarray(draw, float).reshape(-1, 24)
    cov = ((d - d.mean(1, keepdims=True)) * (x - x.mean(1, keepdims=True))).mean(1)
    return float(-2.0 * a * cov.mean())


def exact_loss_change(D: np.ndarray, draw: np.ndarray, lam_v: float, F: float) -> float:
    """Exact change in total variable losses (MWh per MWh of fleet energy) for a fleet of F MW.

    Negative = the schedule saves losses. As F -> 0 this tends to -E_wires.
    """
    n = len(draw)
    a = loss_coeff(D, lam_v)
    d = np.asarray(D, float)[:n]
    x = np.asarray(draw, float)
    dl = a * ((d + F * x) ** 2 - (d + F) ** 2)
    return float(dl.sum() / (F * n))


def breakeven_fleet(D: np.ndarray, draw: np.ndarray) -> float:
    """F* (MW) above which the fleet's own I^2 R outweighs the valley dividend (inf if x is flat)."""
    n = len(draw)
    d = np.asarray(D, float)[:n]
    x = np.asarray(draw, float)
    num = 2.0 * float((d * (1.0 - x)).sum())
    den = float((x ** 2 - 1.0).sum())
    return num / den if den > 1e-12 else float("inf")
