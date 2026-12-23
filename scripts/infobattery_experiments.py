"""F63: an information battery's round-trip efficiency is its hit rate.

(A) 123 zones x 2020-2022: break-even hit rate p* = E[c_eager] / E[c_need] of speculative
    precomputation (prepare on day d-1, needed on day d), for three eager slots
    (oracle cleanest hour, causal persistence forecast, blind 03:00 local) and two need
    clocks (uniform, human raised cosine peaking 15:00 local). Local time from the
    zone's data-centre hub where known (47 zones), else UTC.
(B) 48 US balancing authorities, 2022: the same on the average and the marginal signal
    (EIA-930; local time approximated as UTC-6).
(C) CAISO 2022 (Apr-Dec): eager work powered by the previous day's curtailed energy (zero carbon)
    up to what is available, system-wide (reachable anywhere) or in a pocket (F60), else the
    persistence slot: the one regime where speculation pays.
(D) Newsvendor: optimal stock (the 1 - r quantile of demand), saving at the optimum vs
    preparing the mean, and the demand CV at which preparing the mean backfires.
(E) Second derivation: Monte Carlo simulation of hit/miss items on every zone's hourly
    series (2022) vs the closed form; Monte Carlo newsvendor argmin vs the critical fractile.

Outputs: results/infobattery_*.csv, figures/infobattery.png, paper/sigmetrics/fig_infobattery.pdf.
Run: python scripts/infobattery_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import infobattery as ib
from carbonshift.cooling import HUBS
from carbonshift.data import as_matrix, load_carbon
from carbonshift.phase import utc_offset

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2020, 2021, 2022)
RULES = ("oracle", "persistence", "blind")
CLOCKS = ("uniform", "human")
LIION_RTE = 0.90          # round-trip efficiency of a 4 h Li-ion battery (as in F23)
HIT_RATES = (0.3, 0.5, 0.7, 0.9)


def part_a() -> pd.DataFrame:
    rows = []
    for y in YEARS:
        m, zones = as_matrix(load_carbon(y))
        for j, z in enumerate(zones):
            ci = m[:, j]
            if np.isnan(ci).any():
                continue
            off = utc_offset(z) if z in HUBS else 0
            for rule in RULES:
                for clock in CLOCKS:
                    b = ib.breakeven(ci, off, clock, rule)
                    row = dict(year=y, zone=z, hub=z in HUBS, offset=off, rule=rule, clock=clock,
                               mean_g=float(np.mean(ci)), c_eager=b.c_eager, c_need=b.c_need, p_star=b.p_star)
                    for p in HIT_RATES:
                        row[f"change_p{p}"] = ib.speculative_change(p, b.ratio)
                    rows.append(row)
    return pd.DataFrame(rows)


def summarise_a(a: pd.DataFrame) -> pd.DataFrame:
    g = a.groupby(["rule", "clock"])
    s = g.p_star.describe(percentiles=[0.1, 0.5, 0.9])[["count", "10%", "50%", "90%"]]
    s["share_above_liion"] = g.p_star.apply(lambda x: float((x > LIION_RTE).mean()))
    s["share_above_1"] = g.p_star.apply(lambda x: float((x > 1.0).mean()))
    for p in HIT_RATES:
        s[f"median_change_p{p}"] = g[f"change_p{p}"].median()
        s[f"share_saving_p{p}"] = g[f"change_p{p}"].apply(lambda x: float((x < 0).mean()))
    return s.reset_index()


def part_b() -> pd.DataFrame:
    sig = pd.read_csv(ROOT / "data/eia930/signals_2022.csv.gz", parse_dates=["utc"])
    rows = []
    for ba, d in sig.groupby("ba"):
        d = d.sort_values("utc")
        if len(d) < 24 * 300 or d[["average", "marginal"]].isna().any().any():
            continue
        for signal in ("average", "marginal"):
            ci = d[signal].to_numpy()
            for rule in ("oracle", "persistence"):
                for clock in CLOCKS:
                    b = ib.breakeven(ci, -6, clock, rule)
                    rows.append(dict(ba=ba, signal=signal, rule=rule, clock=clock, p_star=b.p_star))
    return pd.DataFrame(rows)


FLEETS_MWH = (10.0, 100.0, 1000.0)   # eager (speculative) energy per day


def part_c() -> pd.DataFrame:
    """CAISO 2022 (Apr-Dec, the months with reason labels): speculative work powered by curtailment.

    Each day the eager fleet needs E MWh. It takes curtailed energy of the previous day at zero
    carbon up to the curtailment available (system-wide, reachable from anywhere; or system + local,
    reachable only inside a pocket, F60), and runs the rest in the persistence slot.
    """
    r = pd.read_csv(ROOT / "data/caiso/caiso_curtail_reason_2022.csv.gz")
    daily = r.groupby("date")[["local", "system", "unlabelled"]].sum()
    m, zones = as_matrix(load_carbon(2022))
    z = "US-CAL-CISO"
    off = utc_offset(z) if z in HUBS else -8
    days = ib.local_days(m[:, zones.index(z)], off)
    nd = min(len(days), len(daily))
    daily = daily.iloc[:nd]
    labelled = (daily.unlabelled.to_numpy() == 0)
    ce = ib.eager_intensity(days[:nd], "persistence")            # need days 2..nd-1, eager on day d-1
    prev = slice(1, nd - 1)
    keep = labelled[prev] & labelled[2:nd]
    rows = []
    for clock in CLOCKS:
        cn = ib.need_intensity(days[:nd], ib.need_clock(clock))[2:nd]
        base = float(ce[keep].mean() / cn[keep].mean())
        for reach, avail in (("system (anywhere)", daily.system.to_numpy()),
                             ("system+local (in pocket)", (daily.system + daily.local).to_numpy())):
            for e in FLEETS_MWH:
                free = np.minimum(avail[prev], e) / e
                c_eff = (1 - free) * ce
                rows.append(dict(clock=clock, reach=reach, fleet_mwh_per_day=e, days=int(keep.sum()),
                                 share_days_fully_free=float((free[keep] >= 1).mean()),
                                 free_share=float(free[keep].mean()),
                                 p_star_grid=base, p_star=float(c_eff[keep].mean() / cn[keep].mean())))
    return pd.DataFrame(rows)


def part_d(r_values: dict) -> pd.DataFrame:
    rows = []
    for lab, r in r_values.items():
        for cv in (0.1, 0.25, 0.5, 1.0):
            nv = ib.newsvendor(r, cv)
            rows.append(dict(case=lab, r=r, cv=cv, q_opt_over_mean=nv.q_opt_over_mean, saving_opt=nv.saving_opt,
                             saving_at_mean=nv.saving_at_mean, saving_perfect=nv.saving_perfect,
                             backfire_cv=ib.backfire_cv(r), backfire_cv_normal=ib.backfire_cv_normal(r)))
    return pd.DataFrame(rows)


def part_e() -> pd.DataFrame:
    m, zones = as_matrix(load_carbon(2022))
    rows = []
    w = ib.need_clock("human")
    for j, z in enumerate(zones):
        ci = m[:, j]
        if np.isnan(ci).any():
            continue
        off = utc_offset(z) if z in HUBS else 0
        closed = ib.breakeven(ci, off, w, "persistence").p_star
        sim = ib.simulate_breakeven(ci, off, w, "persistence", n_items=400, seed=j)
        rows.append(dict(zone=z, closed=closed, simulated=sim, abs_diff=abs(sim - closed)))
    out = pd.DataFrame(rows)
    qs = np.linspace(0.01, 2.0, 400)
    for r, cv in ((0.84, 0.5), (0.9, 0.25), (0.5, 1.0)):
        sim = ib.simulate_newsvendor(r, cv, qs)
        rows.append(dict(zone=f"newsvendor r={r} cv={cv}", closed=ib.optimal_stock(r, 1.0, cv),
                         simulated=float(qs[sim.argmin()]),
                         abs_diff=abs(float(qs[sim.argmin()]) - ib.optimal_stock(r, 1.0, cv))))
    return pd.DataFrame(rows)


def figure(a: pd.DataFrame, c: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    from carbonshift import plotting as P
    P.setup()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    g = a[(a.year == 2022) & (a.clock == "human")]
    for rule, col, lab in (("oracle", P.AQUA, "cleanest hour (hindsight)"),
                           ("persistence", P.BLUE, "forecast cleanest hour"),
                           ("blind", P.ORANGE, "overnight 03:00")):
        x = np.sort(g[g.rule == rule].p_star.to_numpy())
        ax[0].plot(x, np.arange(1, len(x) + 1) / len(x), color=col, label=lab)
    ax[0].axvline(LIION_RTE, color=P.INK_2, lw=0.8, ls="--")
    ax[0].text(LIION_RTE - 0.01, 0.97, "Li-ion RTE", rotation=90, ha="right", va="top", fontsize=7, color=P.INK_2)
    ax[0].axvspan(0.3, 0.7, color=P.GRID, alpha=0.6, lw=0)
    ax[0].text(0.5, 0.92, "hit rates\n30-70%", ha="center", va="top", fontsize=7, color=P.INK_2)
    ax[0].set_xlim(0.2, 1.15)
    ax[0].set_xlabel("break-even hit rate p* (123 zones, 2022)")
    ax[0].set_ylabel("share of zones")
    ax[0].set_title("speculation pays only above p*")
    ax[0].legend(fontsize=7, loc="center left")
    qs = np.linspace(0.0, 2.0, 201)
    r = float(g[g.rule == "persistence"].p_star.median())
    for cv, col in ((0.25, P.AQUA), (0.5, P.BLUE), (1.0, P.ORANGE)):
        e = ib.emissions(qs, r, 1.0, cv)
        ax[1].plot(qs, 100 * (e - 1), color=col, label=f"demand CV {cv}")
        q = ib.optimal_stock(r, 1.0, cv)
        ax[1].plot([q], [100 * (ib.emissions(q, r, 1.0, cv) - 1)], "o", color=col, ms=4)
    ax[1].axhline(0, color=P.INK_2, lw=0.8)
    ax[1].axvline(1.0, color=P.INK_2, lw=0.6, ls=":")
    ax[1].set_xlabel("results prepared eagerly / mean demand")
    ax[1].set_ylabel("emissions vs lazy (%)")
    ax[1].set_title(f"newsvendor, median zone (r = {r:.2f})")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    out = ROOT / "paper/sigmetrics/fig_infobattery.pdf"
    if out.parent.exists():
        fig.savefig(out)
    P.save(fig, "infobattery")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    a = part_a()
    a.to_csv(RESULTS / "infobattery_zones.csv", index=False)
    s = summarise_a(a)
    s.to_csv(RESULTS / "infobattery_summary.csv", index=False)
    print(s.to_string())
    b = part_b()
    b.to_csv(RESULTS / "infobattery_bas.csv", index=False)
    print(b.groupby(["signal", "rule", "clock"]).p_star.describe(percentiles=[0.1, 0.5, 0.9]).to_string())
    c = part_c()
    c.to_csv(RESULTS / "infobattery_caiso.csv", index=False)
    print(c.to_string())
    g = a[(a.year == 2022) & (a.clock == "human")]
    r_values = {"median oracle": float(g[g.rule == "oracle"].p_star.median()),
                "median persistence": float(g[g.rule == "persistence"].p_star.median()),
                "10th pct persistence": float(g[g.rule == "persistence"].p_star.quantile(0.1)),
                "CAISO system curtailment, 100 MWh/day": float(c[(c.clock == "human") & (c.fleet_mwh_per_day == 100.0)
                                                             & c.reach.str.startswith("system ")].p_star.iloc[0])}
    d = part_d(r_values)
    d.to_csv(RESULTS / "infobattery_newsvendor.csv", index=False)
    print(d.to_string())
    e = part_e()
    e.to_csv(RESULTS / "infobattery_checks.csv", index=False)
    print("max |sim - closed| zones:", e[~e.zone.str.startswith("news")].abs_diff.max())
    print(e[e.zone.str.startswith("news")].to_string())
    figure(a, c)


if __name__ == "__main__":
    main()
