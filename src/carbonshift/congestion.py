"""Curtailment is a place, not a time (F60).

Every curtailment-absorption result for carbon-aware computing (F24, F32, F40, F49,
F59 here; the 'free energy in clean hours' story in general) treats curtailed
renewable energy as a *system* resource: any flexible load on the grid can take it
by drawing power in the right hour. CAISO's own data label every curtailed interval
with a reason: **System** (the whole balancing area is oversupplied) or **Local**
(a transmission constraint traps the energy inside a pocket of the network). A load
outside the pocket cannot reach local curtailment at any hour: the binding line sits
between them, so its marginal supply in a local-only hour is the system margin (gas
or imports), exactly as in an hour with no curtailment at all.

Reachability lemma (DC power flow, one binding constraint). Let the pocket export
over a line at its limit F. One more MWh of load outside the pocket cannot raise
the flow (it is at F), so it is met by the marginal unit of the unconstrained
remainder; the curtailed MWh inside the pocket stays curtailed. One more MWh of load
inside the pocket is met by the curtailed unit at zero cost and zero emissions.
Hence, for a load at location k, the free energy in hour t is
C_t^sys + 1[k in pocket] * C_t^loc, never C_t^sys + C_t^loc for every k.

This module re-scores the F24 fleet model with the reachable curtailment only, and
compares *time* (a flexible fleet outside any pocket) with *place* (an inflexible
fleet inside one).

Data: CAISO Production and Curtailments workbooks (5-minute MW; the 'Reason' column
exists from 2022). Raw files in data/caiso/raw (git-ignored); the hourly split is
committed as data/caiso/caiso_curtail_reason_{year}.csv.gz.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift.curtailment import RAW, caiso_hourly, coordinated_profile, fleet_emissions, herd_profile

DERIVED = Path(__file__).resolve().parents[2] / "data" / "caiso" / "caiso_curtail_reason_{year}.csv.gz"
REASON_YEARS = (2022, 2023, 2024)  # 2022: April-December only (Q1 has no reason labels)


@lru_cache(maxsize=4)
def curtailment_by_reason(year: int = 2024) -> pd.DataFrame:
    """Hourly CAISO curtailment (MWh) split into ``local`` and ``system``, aligned to ``caiso_hourly(year)``."""
    out = Path(str(DERIVED).format(year=year))
    if out.exists():
        d = pd.read_csv(out, parse_dates=["date"])
    else:
        cur = pd.read_excel(RAW / f"ProductionAndCurtailmentsData_{year}.xlsx", sheet_name="Curtailments")
        if "Reason" not in cur.columns:
            raise ValueError(f"{year}: CAISO curtailment table has no Reason column (it starts in 2022)")
        cur["date"] = pd.to_datetime(cur["Date"]).dt.normalize()
        cur["mwh"] = cur[["Wind Curtailment", "Solar Curtailment"]].fillna(0).sum(axis=1) / 12.0
        # 2022 Q1 rows carry no reason: kept apart as 'unlabelled', never guessed.
        cur["reason"] = cur["Reason"].fillna("unlabelled").astype(str).str.strip().str.lower()
        d = cur.pivot_table(index=["date", "Hour"], columns="reason", values="mwh", aggfunc="sum", fill_value=0.0)
        d = d.reindex(columns=["local", "system", "unlabelled"], fill_value=0.0).reset_index().rename(columns={"Hour": "hour"})
        out.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(out, index=False, compression="gzip")
    h = caiso_hourly(year)[["date", "hour", "curtail"]]
    m = h.merge(d, on=["date", "hour"], how="left").fillna({"local": 0.0, "system": 0.0, "unlabelled": 0.0})
    return m


def split_summary(df: pd.DataFrame) -> dict:
    """Annual totals (GWh), local share, hour counts and how often a 'curtailment flag' hour is reachable."""
    df = df[df.groupby(df.date.dt.to_period("M")).unlabelled.transform("sum") == 0]  # fully labelled months only
    loc, sys_ = df.local.to_numpy(), df.system.to_numpy()
    tot = loc + sys_
    flag = tot > 0
    return {"months": int(df.date.dt.to_period("M").nunique()), "local_gwh": loc.sum() / 1e3, "system_gwh": sys_.sum() / 1e3, "total_gwh": tot.sum() / 1e3,
            "local_share": loc.sum() / tot.sum(),
            "hours_any": int(flag.sum()), "hours_system": int((sys_ > 0).sum()), "hours_local_only": int(((loc > 0) & (sys_ == 0)).sum()),
            "flag_precision": float((sys_ > 0).sum() / max(flag.sum(), 1)),
            "check_vs_hourly_total": float(tot.sum() / df.curtail.sum())}


def place_vs_time(C_sys: np.ndarray, C_loc: np.ndarray, P_mw: float, phi: float, cap: float, slack: int = 24,
                  pocket_share: float = 1.0, m: float = 490.0) -> dict:
    """Carbon saved (vs drawing everything from the gas margin) per MWh of fleet load.

    time   : flexible fleet outside every pocket, coordinated LP on the reachable C_sys
    naive  : the same fleet's *claimed* saving when it counts all curtailment as reachable
    herd   : facilities following a 'free when any curtailment' flag, scored on C_sys
    place  : an inflexible (flat) fleet inside a pocket that holds ``pocket_share`` of C_loc
    place_flex : a flexible fleet inside the pocket (place and time together)
    """
    C_sys = np.asarray(C_sys, dtype=float)
    C_loc = np.asarray(C_loc, dtype=float)
    L = len(C_sys)
    mm = np.full(L, m)
    E = P_mw * L  # MWh of fleet load
    gas = m * E / 1000.0

    def saved(prof, C):
        return (gas - fleet_emissions(P_mw * prof, C, mm)) / E * 1000.0  # kg/MWh = g/kWh

    C_all = C_sys + C_loc
    C_in = C_sys + pocket_share * C_loc
    t_prof = coordinated_profile(C_sys / P_mw, mm, phi, cap, slack)
    n_prof = coordinated_profile(C_all / P_mw, mm, phi, cap, slack)
    flag = np.where(C_all > 0, 0.0, m) + 1e-3 * np.tile(np.arange(24), L // 24 + 1)[:L]
    h_prof = herd_profile(flag, phi, cap, slack)
    pf_prof = coordinated_profile(C_in / P_mw, mm, phi, cap, slack)
    flat = np.ones(L)
    return {"flat_outside": saved(flat, C_sys),
            "time": saved(t_prof, C_sys),
            "time_shift_gain": saved(t_prof, C_sys) - saved(flat, C_sys),
            "naive_claim": saved(n_prof, C_all),
            "naive_claim_shift_gain": saved(n_prof, C_all) - saved(flat, C_all),
            "naive_realised": saved(n_prof, C_sys),
            "herd_flag_claim": saved(h_prof, C_all),
            "herd_flag_realised": saved(h_prof, C_sys),
            "place": saved(flat, C_in),
            "place_flex": saved(pf_prof, C_in)}
