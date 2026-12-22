"""F62: the discount is the emission (flexibility rewards and the rebound effect).

(A) 123 zones x 2020-2022, phi = 0.5, the 50% batch discount, daily water-filling:
    claimed saving s, break-even elasticity eta* (closed form, checked by bisection),
    net change and rebound ratio at the measured LLM-demand elasticities, for
    uncapped, scaled (+42%) and fixed (+42%) capacity, proportional and batch-only demand.
(B) Largest carbon-neutral discount per zone at eta = 0.5, 1, 2.
(C) US balancing authorities with both signals (48), 2022: the same offer under the *marginal* signal,
    scheduling on the average signal (what deployed tools do) and on the marginal one.
(D) Second derivation: the rolling-window (Sukprasert) deferral bound, job 1 h, slack 24 h,
    as the claimed saving; eta* recomputed from it.

Outputs: results/rebound_*.csv, figures/rebound.png, paper/sigmetrics/fig_rebound.pdf.
Run: python scripts/rebound_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import rebound as rb
from carbonshift.data import load_carbon
from carbonshift.internal_signal import facility_emissions
from carbonshift.temporal import shift_one_zone

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2020, 2021, 2022)
PHI, D, CAP = 0.5, rb.BATCH_DISCOUNT, 1.42
ETAS = (0.25, 0.5, 1.0, 2.0)
SCENARIOS = (("uncapped", None, "uncapped"), ("scaled+42", CAP, "scaled"), ("fixed+42", CAP, "fixed"))


def zone_rows(ci, tag: dict, check_bisection: bool = False) -> list[dict]:
    rows = []
    for name, cap, mode in SCENARIOS:
        for demand in ("proportional", "batch"):
            o0 = rb.offer(ci, PHI, D, 0.0, cap, mode, demand)
            s = o0.claimed_saving
            row = dict(tag, scenario=name, demand=demand, mean_g=float(np.mean(ci)), claimed_saving=s)
            if demand == "proportional" and mode != "fixed":
                row["eta_star"] = rb.breakeven_eta_closed(s, PHI, D)
                if check_bisection:
                    row["eta_star_bisect"] = rb.breakeven_eta(ci, PHI, D, cap, mode, demand)
            else:
                row["eta_star"] = rb.breakeven_eta(ci, PHI, D, cap, mode, demand)
            for eta in ETAS:
                try:
                    o = rb.offer(ci, PHI, D, eta, cap, mode, demand)
                    row[f"net_{eta}"], row[f"rebound_{eta}"], row[f"growth_{eta}"] = o.net_change, o.rebound, o.growth
                except ValueError:
                    row[f"net_{eta}"] = row[f"rebound_{eta}"] = row[f"growth_{eta}"] = np.nan
            if demand == "proportional":
                for eta in (0.5, 1.0, 2.0):
                    row[f"neutral_discount_{eta}"] = rb.carbon_neutral_discount(s, PHI, eta)
            rows.append(row)
    return rows


def part_a() -> pd.DataFrame:
    rows = []
    for y in YEARS:
        df = load_carbon(y)
        for z in df.columns:
            ci = df[z].to_numpy()
            if np.isnan(ci).any() or np.nanstd(ci) == 0:
                continue
            rows += zone_rows(ci, {"year": y, "zone": z}, check_bisection=(y == 2022))
    return pd.DataFrame(rows)


def part_c() -> pd.DataFrame:
    sig = pd.read_csv(ROOT / "data/eia930/signals_2022.csv.gz")
    rows = []
    for ba, d in sig.groupby("ba"):
        a, m = d["average"].to_numpy(), d["marginal"].to_numpy()
        if np.isnan(a).any() or np.isnan(m).any() or np.std(a) == 0:
            continue
        blind_m = rb.blind_emissions(m)
        for sched_name, sched in (("on_average", a), ("on_marginal", m)):
            # schedule chosen on `sched`, evaluated on the marginal signal: reuse placement
            from carbonshift.internal_signal import placement, _days
            x = placement(sched, PHI, 1.0 + 24 * PHI + 1.0)
            md = _days(m)
            e_claim = float(((1 - PHI) * md + x * md).sum())
            s = 1.0 - e_claim / blind_m
            rows.append({"ba": ba, "schedule": sched_name, "marginal_saving": s,
                         "eta_star": rb.breakeven_eta_closed(s, PHI, D) if s > 0 else 0.0,
                         "net_1.0": (1 + rb.induced_growth(1.0, PHI * D)) * (1 - s) - 1})
    return pd.DataFrame(rows)


def part_d() -> pd.DataFrame:
    rows = []
    df = load_carbon(2022)
    for z in df.columns:
        ci = df[z].to_numpy()
        if np.isnan(ci).any() or np.nanstd(ci) == 0:
            continue
        r = shift_one_zone(ci, 1, 24)
        s_roll = PHI * float((r.baseline - r.defer).mean()) / float(r.baseline.mean())
        s_day = 1.0 - facility_emissions(ci, PHI, 1.0 + 24 * PHI + 1.0) / rb.blind_emissions(ci)
        rows.append({"zone": z, "s_rolling": s_roll, "s_dayblock": s_day,
                     "eta_star_rolling": rb.breakeven_eta_closed(s_roll, PHI, D),
                     "eta_star_dayblock": rb.breakeven_eta_closed(s_day, PHI, D)})
    return pd.DataFrame(rows)


def summarise(a: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (sc, dm, y), g in a.groupby(["scenario", "demand", "year"]):
        row = {"scenario": sc, "demand": dm, "year": y, "zones": len(g),
               "claimed_saving_median": g.claimed_saving.median(),
               "eta_star_median": g.eta_star.median(), "eta_star_max": g.eta_star.max(),
               "share_backfire_eta1": float((g.eta_star < 1.0).mean()),
               "share_backfire_eta0.5": float((g.eta_star < 0.5).mean())}
        for eta in ETAS:
            row[f"net_median_{eta}"] = g[f"net_{eta}"].median()
            row[f"rebound_median_{eta}"] = g[f"rebound_{eta}"].median()
        if dm == "proportional":
            for eta in (0.5, 1.0, 2.0):
                row[f"neutral_discount_median_{eta}"] = g[f"neutral_discount_{eta}"].median()
        out.append(row)
    return pd.DataFrame(out)


def figure(a: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    from carbonshift import plotting as P
    P.setup()
    g = a[(a.year == 2022) & (a.demand == "proportional") & (a.scenario == "scaled+42")]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    etas = np.linspace(0, 2.5, 101)
    s_med = g.claimed_saving.median()
    for q, col, lab in ((g.claimed_saving.quantile(0.9), P.AQUA, "90th pct zone"),
                        (s_med, P.BLUE, "median zone"),
                        (g.claimed_saving.quantile(0.1), P.ORANGE, "10th pct zone")):
        net = [(1 + rb.induced_growth(e, PHI * D)) * (1 - q) - 1 for e in etas]
        ax[0].plot(etas, 100 * np.array(net), color=col, label=f"{lab} (s={100*q:.1f}%)")
    ax[0].axhline(0, color=P.INK_2, lw=0.8)
    for lab, e in rb.ELASTICITY_EVIDENCE.items():
        if e <= 2.5:
            ax[0].axvline(e, color=P.INK_2, lw=0.6, ls=":")
    ax[0].set_xlabel("price elasticity of compute demand |ε|")
    ax[0].set_ylabel("emissions vs no offer (%)")
    ax[0].set_title("50% flexibility discount, +42% headroom")
    ax[0].legend(fontsize=7)
    disc = np.linspace(0, 0.6, 61)
    for e, col in ((0.5, P.AQUA), (1.0, P.BLUE), (2.0, P.ORANGE)):
        net = [(1 + rb.induced_growth(e, PHI * dd)) * (1 - s_med) - 1 for dd in disc]
        ax[1].plot(100 * disc, 100 * np.array(net), color=col, label=f"|ε| = {e}")
    ax[1].axhline(0, color=P.INK_2, lw=0.8)
    ax[1].set_xlabel("discount on flexible work (%)")
    ax[1].set_ylabel("emissions vs no offer (%)")
    ax[1].set_title("median zone: carbon-neutral discount")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    P.save(fig, "rebound")
    out = ROOT / "paper/sigmetrics/fig_rebound.pdf"
    if out.parent.exists():
        fig2 = fig
        fig2.savefig(out)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    a = part_a()
    a.to_csv(RESULTS / "rebound_zones.csv", index=False)
    s = summarise(a)
    s.to_csv(RESULTS / "rebound_summary.csv", index=False)
    c = part_c()
    c.to_csv(RESULTS / "rebound_marginal.csv", index=False)
    d = part_d()
    d.to_csv(RESULTS / "rebound_checks.csv", index=False)
    try:
        figure(a)
    except ImportError as e:
        print('figure skipped:', e)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(s.round(3).to_string())
    chk = a.dropna(subset=["eta_star_bisect"]) if "eta_star_bisect" in a else a.iloc[:0]
    if len(chk):
        print("closed vs bisection max |diff|:", float((chk.eta_star - chk.eta_star_bisect).abs().max()))
    print(c.groupby("schedule")[["marginal_saving", "eta_star", "net_1.0"]].median().round(4))
    print("share BAs eta*<1:", c.groupby("schedule").eta_star.apply(lambda x: float((x < 1).mean())).to_dict())
    print(d[["s_rolling", "s_dayblock", "eta_star_rolling", "eta_star_dayblock"]].median().round(4))
    print("spearman eta* rolling vs dayblock:", d.eta_star_rolling.corr(d.eta_star_dayblock, method="spearman"))


if __name__ == "__main__":
    main()
