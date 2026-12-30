"""F70: the margin has a timescale; a clean region is clean only for the load it already has.

(A) Every US balancing authority with reported demand, 2022-2024 (EIA-930 via PUDL: hourly
    demand and net generation by fuel; net imports = demand - local generation). Response
    shares of each source to a demand change, band by band (intraday, days, weeks, season),
    and the consequential margin (imports priced at the interconnection's margin in the same
    band). Load-serving BAs only (net exports below 60% of demand).
(B) Regions: the hydro Northwest (BPAT + the mid-Columbia PUDs + Seattle, Tacoma, PSE, PGE,
    PacifiCorp West, Avista), the Western and Eastern interconnections; per year as well.
(C) Second method: first differences (hour-to-hour within a day; day-to-day).
(D) What it means for spatial migration: the saving of moving a persistent load from each large
    Western fossil BA to the hydro Northwest, scored on the average signal (what spatial
    carbon-aware studies use) and on the days / weeks margins.

Outputs: results/timescale_*.csv, paper/sigmetrics/fig_timescale.pdf.
Run: python scripts/timescale_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from carbonshift import timescale as ts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG = ROOT / "paper" / "sigmetrics" / "fig_timescale.pdf"


def main() -> None:
    df = ts.load()
    # (A) per BA
    r = ts.per_ba(df)
    r = r[r.import_frac > -0.6]
    r.to_csv(RESULTS / "timescale_per_ba.csv", index=False)
    p = r.pivot_table(index="ba", columns="band", values="margin")
    lines = {"n_ba": len(p),
             "share_days_gt_intraday": float((p["days"] > p["intraday"]).mean()),
             "share_weeks_gt_intraday": float((p["weeks"] > p["intraday"]).mean()),
             "median_ratio_days_intraday": float((p["days"] / p["intraday"]).median()),
             "median_ratio_weeks_intraday": float((p["weeks"] / p["intraday"]).median())}
    h = r.pivot_table(index="ba", columns="band", values="share_hydro")
    hf = r.groupby("ba")["hydro_frac"].first()
    rho = spearmanr(hf.loc[h.index], h["intraday"] - h["weeks"])
    lines["spearman_hydrofrac_vs_hydro_drop"] = float(rho.statistic)
    lines["spearman_p"] = float(rho.pvalue)
    avg = r.groupby("ba")["average"].first()
    lines["spearman_average_vs_weeks_margin"] = float(spearmanr(avg.loc[p.index], p["weeks"]).statistic)

    # (B)+(C) regions, both methods, pooled and per year
    east = [b for b in df.ba.unique() if ts.interconnection(b) == "east"]
    reg = []
    for years in (ts.YEARS, (2022,), (2023,), (2024,)):
        d = df if len(years) == 3 else df[df.utc.dt.year == years[0]]
        tag = "2022-24" if len(years) == 3 else str(years[0])
        for meth in ("bands", "diff"):
            w = ts.region(d, ts.WEST, meth)
            mx = dict(zip(w.band, w.margin))
            for name, mem, ext in (("west", ts.WEST, None), ("east", east, None),
                                   ("northwest", ts.NORTHWEST, mx), ("caiso", ["CISO"], mx)):
                reg.append(ts.region(d, mem, meth, ext).assign(region=name, years=tag))
    reg = pd.concat(reg, ignore_index=True)
    reg.to_csv(RESULTS / "timescale_regions.csv", index=False)

    # (D) migration of a persistent load into the hydro Northwest
    nw = reg[(reg.region == "northwest") & (reg.years == "2022-24") & (reg.method == "bands")].set_index("band")
    mig = []
    for ba in sorted(r[(r.interconnection == "west") & (r.hydro_frac < 0.3) & (r.demand_mw > 1000) & ~r.ba.isin(ts.NORTHWEST)].ba.unique()):
        q = r[r.ba == ba].set_index("band")
        row = {"origin": ba, "average_origin": q["average"].iloc[0], "average_nw": nw["average"].iloc[0]}
        for b in ("days", "weeks"):
            row[f"margin_origin_{b}"] = q.loc[b, "margin"]
            row[f"margin_nw_{b}"] = nw.loc[b, "margin"]
        row["saving_average"] = row["average_origin"] - row["average_nw"]
        row["saving_days"] = row["margin_origin_days"] - row["margin_nw_days"]
        row["saving_weeks"] = row["margin_origin_weeks"] - row["margin_nw_weeks"]
        row["pct_average"] = row["saving_average"] / row["average_origin"]
        row["pct_weeks"] = row["saving_weeks"] / row["margin_origin_weeks"]
        mig.append(row)
    mig = pd.DataFrame(mig)
    mig.to_csv(RESULTS / "timescale_migration.csv", index=False)
    lines["migration_median_pct_average"] = float(mig.pct_average.median())
    lines["migration_median_pct_weeks"] = float(mig.pct_weeks.median())
    lines["migration_median_saving_average"] = float(mig.saving_average.median())
    lines["migration_median_saving_weeks"] = float(mig.saving_weeks.median())
    for ic in ("west", "east"):
        for b in ("intraday", "days", "weeks"):
            dsp = ts.dispersion(r, ic, b)
            lines[f"dispersion_{ic}_{b}_ratio"] = dsp["std_margin"] / dsp["std_average"]
    for _, z in nw.iterrows():
        lines[f"nw_{z.name}_hydro"] = z.share_hydro
        lines[f"nw_{z.name}_imports"] = z.share_imports
        lines[f"nw_{z.name}_margin"] = z.margin
    lines["nw_average"] = float(nw["average"].iloc[0])
    er = ts.emissions_regression(df, ts.NORTHWEST)
    er.to_csv(RESULTS / "timescale_emissions_regression.csv", index=False)
    for _, z in er.iterrows():
        lines[f"nw_{z.band}_emissions_regression"] = z.dE_d_inside
        lines[f"nw_{z.band}_corr_inside_outside"] = z["corr"]
    pd.Series(lines).to_csv(RESULTS / "timescale_summary.csv", header=["value"])
    print(pd.Series(lines).round(3).to_string())
    print(mig.round(0).to_string())
    figure(reg)


def figure(reg: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["intraday", "days", "weeks"]
    lab = ["< 1 day", "1-7 days", "1-4 weeks"]
    q = reg[(reg.years == "2022-24") & (reg.method == "bands")]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    nw = q[q.region == "northwest"].set_index("band").loc[order]
    x = np.arange(3)
    ax[0].plot(x, nw.share_hydro, "o-", color="#1f77b4", label="local hydro")
    ax[0].plot(x, nw.share_imports, "s-", color="#d62728", label="net imports")
    ax[0].plot(x, nw.share_gas + nw.share_coal, "^-", color="#7f7f7f", label="local fossil")
    ax[0].set_xticks(x, lab)
    ax[0].set_ylabel("share of a demand change")
    ax[0].set_title("Hydro Northwest: who answers", fontsize=9)
    ax[0].set_ylim(0, 0.85)
    ax[0].legend(fontsize=6.5, frameon=False, loc="upper center", ncol=3, handlelength=1.5)
    for name, c in (("northwest", "#1f77b4"), ("caiso", "#ff7f0e"), ("west", "#2ca02c"), ("east", "#7f7f7f")):
        z = q[q.region == name].set_index("band").loc[order]
        ax[1].plot(x, z.margin, "o-", color=c, label=name)
        ax[1].axhline(z.average.iloc[0], color=c, ls=":", lw=1)
    ax[1].set_xticks(x, lab)
    ax[1].set_ylabel("margin, g CO$_2$e/kWh")
    ax[1].set_title("Margin by timescale (dotted: average)", fontsize=9)
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG)
    fig.savefig(ROOT / "figures" / "timescale.png", dpi=150)


if __name__ == "__main__":
    main()
