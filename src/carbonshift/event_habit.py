"""F48: event or habit? The time support of the two products a flexible kW can sell.

Large-load flexibility is now sold to grids as *events*: curtail for a few hours on a
few days a year (flexible interconnection, emergency demand response; Norris et al.,
Duke 'Rethinking Load Growth' 2025: 0.25-1% of hours). Carbon-aware shifting sells the
same flexibility as a *habit*: move work every day. This module measures how the value
of each product is spread over the days of a year and whether one kW can sell both.

Daily-block water-filling (F21): with mean load 1, flexible share phi and cap 1 + h, each
day's 24*phi units fill that day's cleanest hours at rate r = phi + h. The day's saving

    S_d = phi * mean_d(c) - (r/24) * sum of the k = 24 phi / r lowest hours of day d

is a lower partial moment of that day's intensity, so its spread across days is set by
the spread of the daily swing (F15), not by the level. ``concentration`` summarises it
(top-share curve, Gini, share of days needed for half the annual saving).

The event product sheds the flexible share phi in a window of ``window`` hours around
each event day's net-load peak (event days = the n days with the highest daily peak net
load) and recovers the energy the same day in the cleanest other hours (best case for
carbon). ``stacked`` runs the daily carbon schedule every day and, on event days, forbids
flexible draw in the window: the carbon kept is the stacking cost.
"""

from __future__ import annotations

import numpy as np


def _days(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return x[: len(x) // 24 * 24].reshape(-1, 24)


def _fill(c: np.ndarray, work: float, rate: float, allowed: np.ndarray | None = None) -> np.ndarray:
    """Place ``work`` units into the cleanest allowed hours of one day at up to ``rate`` per hour."""
    x = np.zeros(len(c))
    if work <= 0:
        return x
    idx = np.argsort(c, kind="stable")
    if allowed is not None:
        idx = idx[allowed[idx]]
    if not np.isfinite(rate):
        x[idx[0]] = work
        return x
    left = work
    for i in idx:
        x[i] = min(rate, left)
        left -= x[i]
        if left <= 1e-12:
            break
    if left > 1e-9:
        raise ValueError("not enough allowed capacity to place the work")
    return x


def carbon_draw(ci: np.ndarray, phi: float, cap: float, forbid: np.ndarray | None = None) -> np.ndarray:
    """Hourly facility draw (mean 1) of the daily water-filling schedule.

    ``forbid`` (bool, same length) marks hours where flexible draw is not allowed.
    """
    d = _days(ci)
    fb = None if forbid is None else _days(forbid).astype(bool)
    r = phi + (cap - 1.0)
    out = np.empty_like(d)
    for j, c in enumerate(d):
        allowed = None if fb is None else ~fb[j]
        out[j] = (1 - phi) + _fill(c, 24 * phi, r, allowed)
    return out.ravel()


def daily_savings(ci: np.ndarray, phi: float, cap: float) -> np.ndarray:
    """Per-day carbon saving (g per kWh of mean load, averaged over the day's hours) vs flat draw."""
    d = _days(ci)
    srt = np.sort(d, axis=1)
    if not np.isfinite(cap):
        return phi * (d.mean(axis=1) - srt[:, 0])
    r = phi + (cap - 1.0)
    k = 24 * phi / r
    kf = int(np.floor(k))
    filled = srt[:, :kf].sum(axis=1) + (k - kf) * (srt[:, kf] if kf < 24 else 0.0)
    return (phi * d.sum(axis=1) - r * filled) / 24


def top_share(s: np.ndarray, frac) -> np.ndarray:
    """Share of the annual total carried by the top ``frac`` of days (frac may be an array)."""
    s = np.sort(np.asarray(s, dtype=float))[::-1]
    c = np.concatenate([[0.0], np.cumsum(s)]) / s.sum()
    n = len(s)
    k = np.asarray(frac, dtype=float) * n
    kf = np.floor(k).astype(int)
    kf = np.minimum(kf, n - 1)
    return c[kf] + (k - kf) * s[kf] / s.sum()


def gini(s: np.ndarray) -> float:
    x = np.sort(np.asarray(s, dtype=float))
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def concentration(s: np.ndarray) -> dict:
    s = np.asarray(s, dtype=float)
    ss = np.sort(s)[::-1]
    c = np.cumsum(ss) / ss.sum()
    return {
        "top1pct": float(top_share(s, 0.01)),
        "top5pct": float(top_share(s, 0.05)),
        "top15days": float(c[min(14, len(c) - 1)]),
        "top20pct": float(top_share(s, 0.20)),
        "days_for_half": float((np.argmax(c >= 0.5) + 1) / len(s)),
        "gini": gini(s),
    }


def event_mask(netload: np.ndarray, n_days: int, window: int = 4) -> np.ndarray:
    """Hours of a DR-event programme: ``window`` hours centred on the daily net-load peak of the n top days."""
    d = _days(netload)
    mask = np.zeros_like(d, dtype=bool)
    if n_days <= 0:
        return mask.ravel()
    top = np.argsort(d.max(axis=1))[::-1][:n_days]
    for j in top:
        p = int(np.argmax(d[j]))
        lo = min(max(0, p - window // 2), 24 - window)
        mask[j, lo : lo + window] = True
    return mask.ravel()


def event_draw(ci: np.ndarray, mask: np.ndarray, phi: float, cap: float) -> np.ndarray:
    """Flat draw except on event hours (flexible share shed), energy recovered the same day in clean hours."""
    d = _days(ci)
    m = _days(mask).astype(bool)
    h = cap - 1.0
    out = np.ones_like(d)
    for j in np.where(m.any(axis=1))[0]:
        out[j, m[j]] -= phi
        out[j] += _fill(d[j], phi * m[j].sum(), h, ~m[j])
    return out.ravel()


def saving(ci: np.ndarray, draw: np.ndarray) -> float:
    """Mean hourly saving (g per kWh of mean load) of a draw profile against flat draw 1."""
    n = len(draw)
    return float(np.dot(np.asarray(ci, float)[:n], 1.0 - draw) / n)


def peak_relief(draw: np.ndarray, netload: np.ndarray, top_hours: int) -> float:
    """1 - mean draw over the ``top_hours`` highest net-load hours (capacity contribution, per unit mean load)."""
    n = len(draw)
    idx = np.argsort(np.asarray(netload, float)[:n])[::-1][:top_hours]
    return float(1.0 - draw[idx].mean())


def threshold_kept(s: np.ndarray, kappa: float) -> tuple[float, float]:
    """Participate only on days with saving above kappa: (share of days, share of saving kept)."""
    s = np.asarray(s, dtype=float)
    on = s > kappa
    return float(on.mean()), float(s[on].sum() / s.sum())
