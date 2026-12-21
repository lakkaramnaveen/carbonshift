"""F61: patience is priced by capacity, not carbon.

(A) Price wedge, 123 zones x 2020-2022: the carbon value of 24 h of slack per
    flexible kWh (uncapped day blocks, the upper bound) at the US EPA social
    cost of carbon, against the 50% batch discount at which providers actually
    sell 24 h of patience; break-even carbon price per zone.
(B) Who spends the slack, 47 hub zones in local time x 2020-2022: a human-clock
    inflexible load (peak 15:00 local, trough/peak 0.5), flexible share phi,
    24 h (local-day) slack, cap = the blind peak (no new capacity). Carbon of
    capacity-optimal valley filling vs carbon-optimal filling vs run-on-arrival.
    Second derivation: valley filling keeps ~rho(I, c) of the carbon optimum.
(C) Sensitivity of (B) to the clock's peak hour, amplitude and phi.

Outputs: results/patience_price_*.csv, figures/patience_price.png,
paper/sigmetrics/fig_patience_price.pdf. Run: python scripts/patience_price_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import patience_price as pp
from carbonshift import plotting as P
from carbonshift.cooling import HUBS
from carbonshift.data import load_carbon
from carbonshift.phase import utc_offset

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2020, 2021, 2022)


def part_a() -> pd.DataFrame:
    rows = []
    for y in YEARS:
        df = load_carbon(y)
        for z in df.columns:
            ci = df[z].to_numpy()
            if np.nanstd(ci) == 0 or np.isnan(ci).any():
                continue
            s = pp.slack_value_g_per_kwh(ci)
            row = {"year": y, "zone": z, "mean_g": float(ci.mean()), "slack24_g_per_kwh": s}
            for k, gh in pp.GPU_HOUR_USD.items():
                w = pp.price_wedge(s, pp.compute_price_per_kwh(gh))
                row[f"wedge_{k}"] = w.wedge
                row[f"breakeven_usd_t_{k}"] = w.breakeven_usd_per_t
                row[f"carbon_funded_discount_{k}"] = w.carbon_funded_discount
            row["carbon_value_usd_kwh"] = pp.price_wedge(s, 1.0).carbon_value_usd_per_kwh
            row["energy_share_of_value"] = row["carbon_value_usd_kwh"] / pp.ELECTRICITY_USD_PER_KWH
            rows.append(row)
    return pd.DataFrame(rows)


def run_b(peak=15.0, ratio=0.5, phi=0.5, years=YEARS) -> pd.DataFrame:
    rows = []
    for y in years:
        df = load_carbon(y)
        hours = df.index.hour.to_numpy()
        assert hours[0] == 0
        for z in [c for c in df.columns if c in HUBS]:
            ci = df[z].to_numpy()
            if np.nanstd(ci) == 0:
                continue
            off = utc_offset(z)
            clock = pp.human_clock(hours, off, peak_local=peak, trough_over_peak=ratio)
            r = pp.spend(ci, clock, phi, offset=off)
            rows.append({"year": y, "zone": z, "offset": off, "peak": peak, "ratio": ratio, "phi": phi,
                         "blind_g": r.blind_g, "capacity_g": r.capacity_g, "carbon_g": r.carbon_g,
                         "capacity_saving": r.capacity_saving, "carbon_saving": r.carbon_saving,
                         "capacity_saving_pct": 100 * r.capacity_saving / r.blind_g,
                         "carbon_saving_pct": 100 * r.carbon_saving / r.blind_g,
                         "kept": r.kept, "rho": r.rho,
                         "blind_peak": r.blind_peak, "valley_peak": r.valley_peak})
    return pd.DataFrame(rows)


def summarise_b(b: pd.DataFrame) -> dict:
    zy = b
    pooled_kept = zy.capacity_saving.sum() / zy.carbon_saving.sum()
    return {"n": len(zy), "share_raises": float((zy.capacity_saving < 0).mean()),
            "median_capacity_pct": float(zy.capacity_saving_pct.median()),
            "median_carbon_pct": float(zy.carbon_saving_pct.median()),
            "pooled_kept": float(pooled_kept), "median_kept": float(zy.kept.median()),
            "median_rho": float(zy.rho.median()),
            "spearman_kept_rho": float(zy[["kept", "rho"]].corr("spearman").iloc[0, 1]),
            "pearson_kept_rho": float(zy[["kept", "rho"]].dropna().corr().iloc[0, 1]),
            "mae_kept_minus_rho": float((zy.kept - zy.rho).abs().median())}


def plot(a: pd.DataFrame, b: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt
    P.setup()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    a22 = a[a.year == 2022].sort_values("breakeven_usd_t_central")
    x = np.arange(len(a22)) / (len(a22) - 1) * 100
    for k, col, lab in [("low", P.BLUE_RAMP[2], "$1.5/GPU-h"), ("central", P.BLUE, "$3/GPU-h"), ("high", P.BLUE_RAMP[8], "$6/GPU-h")]:
        ax1.plot(x, np.sort(a22[f"breakeven_usd_t_{k}"].to_numpy()), color=col, label=lab)
    ax1.axhline(pp.SCC_USD_PER_T, color=P.ORANGE, lw=1.2, ls="--")
    ax1.text(2, pp.SCC_USD_PER_T * 1.3, "EPA social cost of carbon, $190/t", color=P.ORANGE, fontsize=7)
    ax1.set_yscale("log")
    ax1.set_xlabel("zones, sorted (%)")
    ax1.set_ylabel("carbon price at which 24 h slack\nis worth a 50% discount ($/t)")
    ax1.legend(fontsize=7, loc="upper left")
    ax1.set_title("(a) carbon cannot buy patience", fontsize=9)
    b22 = b[b.year == 2022]
    ax2.axhline(0, color=P.INK_2, lw=0.6)
    ax2.axvline(0, color=P.INK_2, lw=0.6)
    ax2.plot([-1, 1], [-1, 1], color=P.INK, lw=0.8, ls=":", label="correlation law: kept = ρ")
    ax2.scatter(b22.rho, b22.kept, s=12, color=np.where(b22.kept < 0, P.ORANGE, P.BLUE), zorder=3)
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(-1.2, 1.05)
    ax2.set_xlabel("ρ(human clock, carbon) within day")
    ax2.set_ylabel("share of carbon optimum kept\nby capacity valley filling")
    ax2.legend(fontsize=7, loc="upper left")
    ax2.set_title("(b) capacity spends slack at night", fontsize=9)
    fig.tight_layout()
    P.save(fig, "patience_price")
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_patience_price.pdf")


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    a = part_a()
    a.to_csv(RESULTS / "patience_price_wedge.csv", index=False)
    summ_a = []
    for y, g in a.groupby("year"):
        summ_a.append({"year": y, "zones": len(g), "median_slack24_g": g.slack24_g_per_kwh.median(),
                       "max_slack24_g": g.slack24_g_per_kwh.max(),
                       "median_carbon_value_usd_kwh": g.carbon_value_usd_kwh.median(),
                       **{f"median_wedge_{k}": g[f"wedge_{k}"].median() for k in pp.GPU_HOUR_USD},
                       **{f"min_wedge_{k}": g[f"wedge_{k}"].min() for k in pp.GPU_HOUR_USD},
                       "median_breakeven_central": g.breakeven_usd_t_central.median(),
                       "min_breakeven_low": g.breakeven_usd_t_low.min(),
                       "median_carbon_funded_discount_central": g.carbon_funded_discount_central.median(),
                       "max_carbon_funded_discount_low": g.carbon_funded_discount_low.max(),
                       "median_energy_share": g.energy_share_of_value.median()})
    sa = pd.DataFrame(summ_a)
    sa.to_csv(RESULTS / "patience_price_wedge_summary.csv", index=False)
    print(sa.T.to_string())

    b = run_b()
    b.to_csv(RESULTS / "patience_price_spend.csv", index=False)
    sb = pd.DataFrame([{"year": y, **summarise_b(g)} for y, g in b.groupby("year")] + [{"year": "all", **summarise_b(b)}])
    sb.to_csv(RESULTS / "patience_price_spend_summary.csv", index=False)
    print(sb.T.to_string())
    print(b[b.year == 2022].sort_values("kept")[["zone", "rho", "kept", "capacity_saving_pct", "carbon_saving_pct"]].to_string())

    sens = []
    for peak in (12, 14, 15, 17, 19):
        for ratio in (0.3, 0.5, 0.8):
            for phi in (0.25, 0.5):
                g = run_b(peak, ratio, phi, years=(2022,))
                sens.append({"peak": peak, "ratio": ratio, "phi": phi, **summarise_b(g)})
    sc = pd.DataFrame(sens)
    sc.to_csv(RESULTS / "patience_price_sensitivity.csv", index=False)
    print(sc[["peak", "ratio", "phi", "share_raises", "pooled_kept", "median_kept", "median_capacity_pct", "median_carbon_pct"]].to_string())
    plot(a, b)


if __name__ == "__main__":
    main()
