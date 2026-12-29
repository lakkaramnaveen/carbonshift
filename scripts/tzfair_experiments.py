"""F69: patience has a longitude. Who waits, and for how much carbon, by user time zone.

For every zone with a hub (local solar time) and every year 2020-22: 24 user groups
(office hours 09-17 in their own time zone, offsets -11..+12 h from the region),
rolling 24 h slack, uncapped (F67). Carbon-optimal schedule: per-group wait and
saving. Then (i) the delay-capped schedule (no group waits more than the fleet mean,
exact LP via Lagrangian mixing), (ii) one delay price for all groups that keeps 90% of
the fleet saving (F37 tilt), (iii) the clock-law re-derivation of per-group savings,
(iv) an explicit HiGHS LP check on a 28-day window of three zones.

Outputs: results/tzfair_zones.csv, results/tzfair_groups.csv, results/tzfair_lpcheck.csv,
figures/tzfair.png, paper/sigmetrics/fig_tzfair.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from carbonshift import tzfair as tz
from carbonshift.cooling import HUBS
from carbonshift.data import load_carbon
from carbonshift.phase import utc_offset

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2020, 2021, 2022)
DELTAS = tuple(range(-11, 13))


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    zrows, grows = [], []
    for year in YEARS:
        df = load_carbon(year)
        for zname in df.columns:
            if zname not in HUBS or df[zname].std() < 1e-6:
                continue
            c = df[zname].to_numpy(float)
            o = utc_offset(zname)
            r = tz.zone(c, o, deltas=DELTAS)
            if r.saving_opt.min() <= 0 or r.saving_opt.sum() <= 0:
                continue
            mu, dp, sp = tz.priced_fleet(c, o, 0.9, deltas=DELTAS)
            cs = tz.clock_saving(c, o, deltas=DELTAS)
            yld = r.saving_opt / r.delay_opt
            lo, hi = int(np.argmin(yld)), int(np.argmax(yld))
            zrows.append(dict(
                zone=zname, year=year, offset=o, mean_base=float(r.base.mean()), dbar=r.dbar,
                delay_min=r.delay_opt.min(), delay_max=r.delay_opt.max(),
                saving_min=r.saving_opt.min(), saving_max=r.saving_opt.max(),
                saving_ratio=r.saving_opt.max() / r.saving_opt.min(),
                delay_ratio_mm=r.delay_opt.max() / r.delay_opt.min(),
                yield_ratio=yld.max() / yld.min(),
                worst_delta=DELTAS[lo], best_delta=DELTAS[hi],
                worst_delay=r.delay_opt[lo], worst_saving=r.saving_opt[lo],
                pof_cap_mean=r.price_of_fairness, cap_delay_cut=r.delay_cut,
                mu90=mu, priced_delay_cut=1 - dp.mean() / r.delay_opt.mean(),
                priced_cut_worst=1 - dp[lo] / r.delay_opt[lo],
                priced_cut_best=1 - dp[hi] / r.delay_opt[hi],
                clock_rho=spearmanr(cs, r.saving_opt)[0],
            ))
            for i, d in enumerate(DELTAS):
                grows.append(dict(zone=zname, year=year, delta=d, delay=r.delay_opt[i],
                                  saving=r.saving_opt[i], delay_fair=r.delay_fair[i],
                                  saving_fair=r.saving_fair[i], delay_priced=dp[i],
                                  saving_priced=sp[i], clock_saving=cs[i]))
    Z = pd.DataFrame(zrows)
    G = pd.DataFrame(grows)
    Z.to_csv(RESULTS / "tzfair_zones.csv", index=False)
    G.to_csv(RESULTS / "tzfair_groups.csv", index=False)

    # explicit LP check (independent of the Lagrangian code path)
    chk = []
    df = load_carbon(2022)
    for zname in ("US-CAL-CISO", "DE", "GB"):
        c = df[zname].to_numpy(float)[: 24 * 29]
        o = utc_offset(zname)
        win = tz.windows(c, 24)[: 24 * 28]
        for d in (-6, 0, 8):
            a = tz.office_arrivals(win.shape[0], o + d)
            g0 = tz.group_stats(win, a)
            for dmax in (g0.delay, 0.5 * g0.delay, 2.0):
                lag = tz.capped_group(win, a, dmax)
                lp = tz.lp_group(win, a, dmax)
                chk.append(dict(zone=zname, delta=d, dmax=dmax, saving_lagrange=lag.saving,
                                saving_lp=lp.saving, delay_lagrange=lag.delay, delay_lp=lp.delay))
    C = pd.DataFrame(chk)
    C.to_csv(RESULTS / "tzfair_lpcheck.csv", index=False)
    print("LP check max |dS| =", float((C.saving_lagrange - C.saving_lp).abs().max()))

    summarise(Z)
    plot(G, Z)


def summarise(Z: pd.DataFrame) -> None:
    q = lambda s: f"{s.median():.2f} (IQR {s.quantile(.25):.2f}-{s.quantile(.75):.2f})"
    for year, g in Z.groupby("year"):
        print(f"--- {year}: {len(g)} zones")
        for col in ("dbar", "delay_ratio_mm", "saving_ratio", "yield_ratio", "worst_delay",
                    "pof_cap_mean", "cap_delay_cut", "priced_delay_cut", "priced_cut_worst",
                    "priced_cut_best", "clock_rho"):
            print(f"  {col:18s} {q(g[col])}")
        print("  saving_ratio >= 3 in", int((g.saving_ratio >= 3).sum()), "zones; >= 5 in",
              int((g.saving_ratio >= 5).sum()))
    sel = Z[(Z.year == 2022) & Z.zone.isin(["US-CAL-CISO", "DE", "GB", "FR", "ES", "AU-NSW", "JP-TK", "IN-WE"])]
    print(sel[["zone", "dbar", "saving_min", "saving_max", "saving_ratio", "worst_delta", "worst_delay",
               "best_delta", "priced_delay_cut", "priced_cut_worst", "pof_cap_mean"]].round(2).to_string(index=False))


def plot(G: pd.DataFrame, Z: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for zname, col in (("US-CAL-CISO", "#b5452b"), ("DE", "#1f6f8b"), ("GB", "#6b8e23")):
        g = G[(G.zone == zname) & (G.year == 2022)]
        ax[0].plot(g.delta, g.delay, color=col, lw=1.2, label=f"{zname} wait (h)")
        ax[0].plot(g.delta, g.saving / 10, color=col, lw=1.2, ls="--", label=f"{zname} saving (10 g/kWh)")
        ax[0].plot(g.delta, g.delay_priced, color=col, lw=0.8, ls=":")
    ax[0].set_xlabel("user time zone minus region time zone (h)")
    ax[0].set_ylabel("hours  /  10 g per kWh")
    ax[0].legend(fontsize=6, frameon=False, ncol=1)
    z = Z[Z.year == 2022]
    ax[1].scatter(z.delay_ratio_mm, z.saving_ratio, s=10, color="#1f6f8b")
    ax[1].plot([1, 10], [1, 10], color="grey", lw=0.8)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("max/min wait across time zones")
    ax[1].set_ylabel("max/min saving across time zones")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "tzfair.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_tzfair.pdf")


if __name__ == "__main__":
    main()
