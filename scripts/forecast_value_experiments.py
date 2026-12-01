"""F39: forecast quality is not forecast value. The level/shape split of day-ahead carbon forecasts.

For every zone (Electricity Maps, 123 zones), forecasters trained on 2020 and scored
on 2021-2022 (main split), and trained on 2021 and scored on 2022 (second split).
phi = 0.5, daily-block water-filling at +42% headroom and uncapped.

Outputs:
* results/forecast_value_zones.csv     one row per zone x forecaster x split
* results/forecast_value_summary.csv   medians per forecaster
* results/forecast_value_checks.csv    level-invariance, decomposition identity,
                                       metric-vs-value fits, LP cross-check
* figures/forecast_value.png, paper/sigmetrics/fig_forecast_value.pdf

`--plot-only` re-plots from the CSVs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from carbonshift import forecast_value as FV
from carbonshift.data import load_carbon
from carbonshift.facility import capped_shift

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI = 0.5
SPLITS = {"2020->2021-22": (None, 366), "2021->2022": (2021, 365)}


def _zone(args):
    zone, series, split, train_days = args
    if np.nanstd(series) < 1e-6:
        return []
    rows = FV.evaluate(series, PHI, caps=(1.42, np.inf), train_days=train_days)
    for r in rows:
        r.update(zone=zone, split=split)
    return rows


def lp_crosscheck(df: pd.DataFrame, zones: list[str]) -> pd.DataFrame:
    """Independent check: rolling 24 h slack LP (facility.capped_shift), not daily blocks."""
    out = []
    for z in zones:
        D, F = FV.day_ahead_forecasts(df[z].to_numpy(float), 366)
        T = D[366:].ravel()
        best = capped_shift(T, PHI, 1.42, 24)
        s_best = best.baseline_g - best.optimised_g
        for name in FV.FORECASTERS:
            f = F[name][366:].ravel()
            served = capped_shift(f, PHI, 1.42, 24).served
            got = float(PHI * T.mean() - (T * served).mean())
            out.append({"zone": z, "forecaster": name, "kept_lp_rolling": got / s_best})
    return pd.DataFrame(out)


def run():
    allc = load_carbon(None)
    jobs = []
    for split, (year, td) in SPLITS.items():
        d = allc if year is None else allc[allc.index.year >= year]
        for z in d.columns:
            jobs.append((z, d[z].to_numpy(float), split, td))
    with ProcessPoolExecutor() as ex:
        rows = [r for rs in ex.map(_zone, jobs, chunksize=4) for r in rs]
    Z = pd.DataFrame(rows)
    Z.to_csv(OUT / "forecast_value_zones.csv", index=False)

    cols = ["mape", "rmse", "level_share", "rho", "concordance", "kept_1.42", "kept_inf"]
    S = Z.groupby(["split", "forecaster"])[cols].median().reset_index()
    S.to_csv(OUT / "forecast_value_summary.csv", index=False)

    checks = []
    for split, g in Z.groupby("split"):
        main = g[g.forecaster != "shape_nolevel"].dropna(subset=["kept_1.42"])
        for metric in ("mape", "rmse", "concordance", "rho"):
            checks.append({"split": split, "check": f"spearman(kept_1.42, {metric})",
                           "value": spearmanr(main[metric], main["kept_1.42"])[0]})
        a, b = np.polyfit(main["rho"], main["kept_1.42"], 1)
        r2 = np.corrcoef(main["rho"], main["kept_1.42"])[0, 1] ** 2
        checks += [{"split": split, "check": "kept_1.42 = a*rho + b: a", "value": a},
                   {"split": split, "check": "kept_1.42 = a*rho + b: b", "value": b},
                   {"split": split, "check": "R2(kept_1.42 ~ rho)", "value": r2},
                   {"split": split, "check": "median |kept_1.42 - rho|", "value": (main["kept_1.42"] - main["rho"]).abs().median()}]
        # best-by-MAPE vs best-by-value among the four standard forecasters
        std4 = g[g.forecaster.isin(["persist24", "persist168", "clim28", "ridge"])].dropna(subset=["kept_1.42"])
        agree = [gg.loc[gg.mape.idxmin(), "forecaster"] == gg.loc[gg["kept_1.42"].idxmax(), "forecaster"]
                 for _, gg in std4.groupby("zone") if len(gg) == 4]
        checks.append({"split": split, "check": "share of zones where lowest-MAPE forecaster is most valuable", "value": float(np.mean(agree))})
        piv = g.pivot(index="zone", columns="forecaster", values="kept_1.42")
        pm = g.pivot(index="zone", columns="forecaster", values="mape")
        checks.append({"split": split, "check": "share of zones clim28 kept > ridge kept", "value": float((piv.clim28 > piv.ridge).mean())})
        checks.append({"split": split, "check": "share of zones clim28 MAPE > ridge MAPE", "value": float((pm.clim28 > pm.ridge).mean())})
        checks.append({"split": split, "check": "share of zones shape kept > ridge kept", "value": float((piv["shape"] > piv.ridge).mean())})
        # exact level invariance
        checks.append({"split": split, "check": "max |kept(shape) - kept(shape_nolevel)| (level invariance)",
                       "value": float(np.nanmax(np.abs(piv["shape"] - piv["shape_nolevel"])))})
        dec = (g["level_mse"] + g["shape_mse"] - g["rmse"] ** 2).abs().max()
        checks.append({"split": split, "check": "max |level_mse + shape_mse - mse| (decomposition)", "value": float(dec)})

    # independent rederivation with the rolling-window LP on a 24-zone subset
    zones = sorted(Z.zone.unique())[:: max(1, len(Z.zone.unique()) // 24)][:24]
    L = lp_crosscheck(allc, zones)
    L.to_csv(OUT / "forecast_value_lp.csv", index=False)
    med = L.groupby("forecaster").kept_lp_rolling.median()
    for k, v in med.items():
        checks.append({"split": "2020->2021-22", "check": f"LP rolling-window median kept, {k} (24 zones)", "value": float(v)})
    C = pd.DataFrame(checks)
    C.to_csv(OUT / "forecast_value_checks.csv", index=False)
    print(S.to_string())
    print(C.to_string())


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z = pd.read_csv(OUT / "forecast_value_zones.csv")
    g = Z[(Z.split == "2020->2021-22") & (Z.forecaster != "shape_nolevel")].dropna(subset=["kept_1.42"])
    colors = {"persist24": "#1f77b4", "persist168": "#9467bd", "clim28": "#2ca02c", "ridge": "#d62728", "shape": "#ff7f0e"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for name, c in colors.items():
        s = g[g.forecaster == name]
        axes[0].scatter(100 * s.mape, s["kept_1.42"], s=6, alpha=0.6, color=c, label=name)
        axes[1].scatter(s.rho, s["kept_1.42"], s=6, alpha=0.6, color=c)
    axes[0].set_xlim(0, 40)
    axes[0].set_xlabel("MAPE (%)")
    axes[0].set_ylabel("share of perfect-forecast saving")
    axes[1].plot([0, 1], [0, 1], "k--", lw=0.8)
    axes[1].set_xlabel(r"within-day shape correlation $\rho$")
    axes[0].legend(fontsize=6, markerscale=2, loc="lower left")
    for ax in axes:
        ax.set_ylim(-0.1, 1.02)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "forecast_value.png", dpi=200)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_forecast_value.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
