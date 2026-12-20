"""Curtailment is a place, not a time (F60): re-score the curtailment story with CAISO's Local/System labels.

For 2022 (April-December, the labelled months), 2023 and 2024:
  1. the split of CAISO curtailment into Local (congestion) and System (oversupply), and how often an hour
     flagged 'curtailment' has any curtailment a load outside the pocket can reach;
  2. a new fleet (mean load P = 100 MW .. 2 GW, phi = 0.5, cap 1/0.70, 24 h slack, gas margin 490 g/kWh,
     the F24 model) scored on reachable curtailment only, against the claim that counts all of it;
  3. place vs time: an inflexible fleet inside a pocket holding a share s of local curtailment
     (s = 1, 0.25, 0.1) against the flexible fleet outside every pocket.
Second, independent derivation: the closed-form daily absorption bound (curtailment.absorbable_daily)
on reachable vs total curtailment, against the LP.

Outputs: results/congestion_split.csv, results/congestion_fleet.csv, results/congestion_summary.csv,
         paper/sigmetrics/fig_congestion.pdf, figures/congestion.png
Run: python scripts/congestion_experiments.py   (~1 min)
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift.congestion import REASON_YEARS, curtailment_by_reason, place_vs_time, split_summary
from carbonshift.curtailment import absorbable_daily

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI, CAP, M = 0.5, 1 / 0.70, 490.0
FLEETS = [100, 250, 500, 1000, 2000]
SHARES = [1.0, 0.25, 0.1]


def _labelled(year):
    d = curtailment_by_reason(year)
    d = d[d.groupby(d.date.dt.to_period("M")).unlabelled.transform("sum") == 0]
    d = d[d.groupby("date").hour.transform("count") == 24]  # whole days, hour <= 24
    return d[d.hour <= 24]


def _run(args):
    year, P, s = args
    d = _labelled(year)
    r = place_vs_time(d.system.to_numpy(), d.local.to_numpy(), P, PHI, CAP, 24, s, M)
    C_sys, C_all = d.system.to_numpy() / P, (d.system + d.local).to_numpy() / P
    r.update({"year": year, "fleet_mw": P, "pocket_share": s,
              "bound_time": M * absorbable_daily(C_sys, PHI, CAP), "bound_naive": M * absorbable_daily(C_all, PHI, CAP)})
    return r


def main():
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(OUT / "congestion_split.csv"), pd.read_csv(OUT / "congestion_fleet.csv"))
        return
    split = pd.DataFrame([{"year": y, **split_summary(curtailment_by_reason(y))} for y in REASON_YEARS])
    split.to_csv(OUT / "congestion_split.csv", index=False)
    print(split.round(3).to_string())
    jobs = [(y, P, s) for y in REASON_YEARS for P in FLEETS for s in SHARES]
    with ProcessPoolExecutor() as ex:
        fl = pd.DataFrame(list(ex.map(_run, jobs)))
    fl.to_csv(OUT / "congestion_fleet.csv", index=False)
    print(fl.round(1).to_string())
    s = {}
    a = split.set_index("year")
    s["system_gwh_change_2023_2024"] = a.system_gwh[2024] / a.system_gwh[2023] - 1
    s["total_gwh_change_2023_2024"] = a.total_gwh[2024] / a.total_gwh[2023] - 1
    s["local_gwh_change_2023_2024"] = a.local_gwh[2024] / a.local_gwh[2023] - 1
    one = fl[fl.pocket_share == 1.0]
    for y in REASON_YEARS:
        for P in FLEETS:
            r = one[(one.year == y) & (one.fleet_mw == P)].iloc[0]
            k = f"{y}_P{P}"
            s[f"realised_over_claim_{k}"] = r.time / r.naive_claim
            s[f"shift_gain_realised_over_claim_{k}"] = r.time_shift_gain / r.naive_claim_shift_gain
            s[f"herd_realised_over_claim_{k}"] = r.herd_flag_realised / r.herd_flag_claim
            s[f"place_over_time_shift_gain_{k}"] = (r.place - r.flat_outside) / max(r.time_shift_gain, 1e-9)
            s[f"bound_over_lp_time_{k}"] = r.bound_time / r.time
            s[f"bound_over_lp_naive_{k}"] = r.bound_naive / r.naive_claim
    for sh in SHARES:
        e = fl[fl.pocket_share == sh]
        s[f"place_flat_beats_time_cases_share{sh}"] = int((e.place > e.time).sum())
        s[f"cases_share{sh}"] = len(e)
    pd.Series(s).to_csv(OUT / "congestion_summary.csv", header=["value"])
    for k, v in s.items():
        print(f"{k:50s} {v:.4g}")
    plot(split, fl)


def plot(split, fl):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from carbonshift import plotting as Pl
    Pl.setup()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    x = np.arange(len(split))
    ax[0].bar(x, split.system_gwh, color=Pl.BLUE, label="System (reachable anywhere)")
    ax[0].bar(x, split.local_gwh, bottom=split.system_gwh, color=Pl.ORANGE, label="Local (trapped behind a line)")
    ax[0].set_xticks(x, [f"{y}{'*' if m < 12 else ''}" for y, m in zip(split.year, split.months)])
    ax[0].set_ylabel("CAISO curtailment (GWh)")
    ax[0].set_title("(a) what is curtailed, and where", fontsize=8)
    ax[0].legend(fontsize=6)
    e = fl[(fl.year == 2024)]
    one = e[e.pocket_share == 1.0]
    ax[1].plot(one.fleet_mw, one.naive_claim, color=Pl.INK_2, ls="--", marker=".", label="claimed (all curtailment reachable)")
    ax[1].plot(one.fleet_mw, one.time, color=Pl.BLUE, marker="o", ms=3, label="time: flexible, outside pockets")
    for sh, col in zip((1.0, 0.25, 0.1), (Pl.ORANGE, Pl.YELLOW, Pl.MAGENTA)):
        q = e[e.pocket_share == sh]
        ax[1].plot(q.fleet_mw, q.place, color=col, marker="s", ms=3, label=f"place: inflexible, in a pocket (s={sh:g})")
    ax[1].set_xscale("log")
    ax[1].set_ylim(0, 340)
    ax[1].set_xlabel("fleet mean load (MW)")
    ax[1].set_ylabel("g CO$_2$ saved per kWh of load")
    ax[1].set_title("(b) 2024: place beats time", fontsize=8)
    ax[1].legend(fontsize=5.5)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    out = ROOT / "paper" / "sigmetrics" / "fig_congestion.pdf"
    fig.savefig(out)
    fig.savefig(ROOT / "figures" / "congestion.png", dpi=150)
    print("wrote", out)


if __name__ == "__main__":
    main()
