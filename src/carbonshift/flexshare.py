"""Flexible work is not flexible power (F67): the movable share measured in Google's power traces.

Every carbon-aware model (Sukprasert et al.; F3-F66 here) fixes a flexible share phi of
the facility's load, usually 0.5, and treats it as the power that a scheduler can move.
What moves when work is deferred is only its *attributed* power: the servers stay on
and keep their idle draw (F33), the cooling of the inflexible work stays. Google's
PowerData2019 traces report, per power domain, total power and the power attributed to
production (latency-critical) work, "estimated with interpolation of cpu utilization
and idle / busy machine power" (trace documentation, 2024). The difference is the
power of non-production (batch, best-effort) work: the measured movable share.

With phi measured and the headroom h measured from the same trace, the capped-shifting
LP's homogeneity (F21: S(phi, h) = phi * S(1, h / phi)) says which input binds:

* the saving kept vs the phi = 0.5 assumption;
* the carbon value of one more kW of headroom, dS/dh (the shadow price of F7/F8) and of
  one more kW of flexible work, dS/dphi;
* Euler's split (F35): S = phi dS/dphi + h dS/dh, the share of the saving produced by
  capacity.

Flag convention: as in ``google_power``, rows flagged True are dropped
(``strict=True`` also drops rows with ``bad_production_power_data`` True; the
documentation states the flags the other way round, so ``strict=False`` keeps them
as a robustness check).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from .google_power import DIR, START
from .waterfill import HOURS_PER_YEAR, saving_waterfill, value_waterfill


@lru_cache(maxsize=2)
def hourly(strict: bool = True) -> pd.DataFrame:
    """Hourly total, production and batch power utilisation per domain (long format)."""
    d = pd.concat([pd.read_csv(f) for f in sorted(DIR.glob("*.csv.gz"))], ignore_index=True)
    d = d[~d.bad_measurement_data.astype(bool)]
    if strict:
        d = d[~d.bad_production_power_data.astype(bool)]
    d["ts"] = START + pd.to_timedelta(d.time / 1e6 - 600, unit="s")
    d["domain"] = d.cell + "_" + d.pdu
    h = (d.set_index("ts").groupby("domain")[["measured_power_util", "production_power_util"]]
         .resample("1h").mean().dropna().reset_index())
    h = h.rename(columns={"measured_power_util": "total", "production_power_util": "prod"})
    h["batch"] = h.total - h["prod"]
    return h


def domain_table(strict: bool = True, min_hours: int = 168) -> pd.DataFrame:
    """Per domain: mean utilisation, measured movable share phi, headroom h = 1/mean - 1, batch clock."""
    rows = []
    for dom, g in hourly(strict).groupby("domain"):
        if len(g) < min_hours:
            continue
        hod = g.groupby(g.ts.dt.hour)[["prod", "batch", "total"]].mean()
        rows.append({
            "domain": dom, "hours": len(g), "mean_util": g.total.mean(),
            "phi": g.batch.mean() / g.total.mean(),
            "h": 1.0 / g.total.mean() - 1.0,
            "batch_cv": g.batch.std() / g.batch.mean(),
            "prod_cv": g["prod"].std() / g["prod"].mean(),
            "clock_corr": float(np.corrcoef(hod["prod"], hod["batch"])[0, 1]),
            "batch_amp": float((hod.batch.max() - hod.batch.min()) / hod.batch.mean()),
        })
    return pd.DataFrame(rows).set_index("domain")


def phi_from_totals(total: np.ndarray, prod: np.ndarray) -> float:
    """Movable share as energy ratio (second derivation: sum of batch over sum of total)."""
    total, prod = np.asarray(total, float), np.asarray(prod, float)
    return float((total - prod).sum() / total.sum())


def marginal_values(ci: np.ndarray, phi: float, h: float, eps: float = 1e-3) -> dict[str, float]:
    """Saving and its two marginal products, per kW of mean load per year (g).

    dS/dh from the water-level identity (``value_waterfill``); dS/dphi by central
    difference at fixed h. Euler: S = phi dS/dphi + h dS/dh (homogeneity, F21).
    """
    cap = 1.0 + h
    S = saving_waterfill(ci, phi, cap) * HOURS_PER_YEAR
    dSdh = value_waterfill(ci, phi, cap)
    dSdphi = (saving_waterfill(ci, phi + eps, cap) - saving_waterfill(ci, phi - eps, 1.0 + h)) / (2 * eps) * HOURS_PER_YEAR
    return {"S": S, "dSdh": dSdh, "dSdphi": dSdphi,
            "cap_share": h * dSdh / S if S > 0 else np.nan,
            "euler_gap": (phi * dSdphi + h * dSdh - S) / S if S > 0 else np.nan}


def sinc_kept(phi: float, h: float) -> float:
    """Sinusoidal-day share of the uncapped saving kept at (phi, h): sinc(pi q), q = phi/(phi+h) (F21)."""
    q = phi / (phi + h)
    x = np.pi * q
    return float(np.sin(x) / x)
