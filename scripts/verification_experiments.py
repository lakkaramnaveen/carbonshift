"""F50: can anyone measure a carbon-aware saving? Switchback trials on the real CAISO grid.

CAISO 2021-2024 (data/caiso), 1,457 whole days. A fleet of mean load P (100 MW .. 8 GW,
phi = 0.5, +42% cap, day windows) runs carbon-aware on randomly chosen days and flat on
the others; the outcome is the grid's real daily emissions (490 g x thermal + 428 g x
imports) plus the fleet's true effect (curtailment free, then the clean net-load MEF of
the season x hour bin, or a flat 490 g/kWh gas margin).

* analytic MDE and days-to-detect for i.i.d. (Bernoulli) and paired switchbacks, with the
  controls refitted within each year (the noise a one-year trial faces);
* independent re-derivation: Monte Carlo trials on random one-year windows of real days,
  estimating the effect by OLS (with pair fixed effects for the paired design);
* observational floor: the weather-adjusted year-to-year drift of daily emissions.

Outputs: results/verification_{noise,grid,mc,drift,summary}.csv,
paper/sigmetrics/fig_verification.pdf and figures/verification.png. `--plot-only` re-plots.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import verification as V

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SIZES = (100, 250, 500, 1000, 2000, 4000, 8000)
TIER = "weather"


def main():
    if "--plot-only" in sys.argv:
        plot()
        return
    g = V.grid_panel()
    df = V.daily_outcomes(g)
    mean_load = float(g.load.mean())
    noise = []
    for tier in V.CONTROLS:
        r = V.residuals(df, tier)
        noise.append({"tier": tier, "sd_kt_pooled": V.residual_sd(df, tier) / 1e6,
                      "sd_kt_by_year": V.residual_sd(df, tier, by_year=True) / 1e6,
                      "paired_sd_kt_by_year": V.paired_sd(df, tier, by_year=True) / 1e6,
                      "rho1": float(np.corrcoef(r[:-1], r[1:])[0, 1]),
                      "mean_daily_kt": float(df.emis.mean() / 1e6)})
    noise = pd.DataFrame(noise)
    noise.to_csv(OUT / "verification_noise.csv", index=False)
    print(noise.round(3).to_string(index=False))
    s_b = V.residual_sd(df, TIER, by_year=True)
    s_p = V.paired_sd(df, TIER, by_year=True)
    rows, mc = [], []
    for sched in ("average", "oracle"):
        for truth in ("mef", "gas"):
            for P in SIZES:
                tau = V.fleet_effect(g, P, sched, truth)
                claim = V.claimed_effect(g, P, sched, truth)
                base = (g.mef.to_numpy() if truth == "mef" else np.full(len(g), 490.0)).mean() * P * 24
                t = float(tau.mean())
                rows.append({"schedule": sched, "truth": truth, "size_mw": P, "share_of_load": P / mean_load,
                             "true_t_per_day": -t / 1e3, "claimed_t_per_day": -float(claim.mean()) / 1e3,
                             "true_pct_of_fleet": -100 * t / base,
                             "true_pct_of_grid": -100 * t / df.emis.mean(),
                             "mde_1y_bernoulli_t": V.mde(s_b, 365) / 1e3, "mde_1y_paired_t": V.mde(s_p, 365) / 1e3,
                             "years_bernoulli": V.days_needed(s_b, t) / 365, "years_paired": V.days_needed(s_p, t) / 365})
                for design in ("bernoulli", "paired"):
                    r = V.monte_carlo(df, tau, TIER, 364, reps=400, design=design, seed=P)
                    mc.append({"schedule": sched, "truth": truth, "size_mw": P, "design": design, **r})
    grid = pd.DataFrame(rows)
    grid.to_csv(OUT / "verification_grid.csv", index=False)
    mc = pd.DataFrame(mc)
    mc.to_csv(OUT / "verification_mc.csv", index=False)
    drift = V.before_after(df, TIER)
    drift.to_csv(OUT / "verification_drift.csv", index=False)
    print(grid.round(3).to_string(index=False))
    print(mc.round(3).to_string(index=False))
    print(drift)

    # summary: the analytic-vs-Monte-Carlo agreement and the headline cells
    m = mc.merge(grid, on=["schedule", "truth", "size_mw"])
    se_an = np.where(m.design == "bernoulli", 2 * s_b / np.sqrt(364), 2 * s_p / np.sqrt(364))
    a = grid[(grid.schedule == "average") & (grid.truth == "mef")].set_index("size_mw")
    summ = {
        "sigma_bernoulli_kt": s_b / 1e6, "sigma_paired_kt": s_p / 1e6,
        "se_ratio_mc_over_analytic_median": float(np.median(m.sd_est_kg / se_an)),
        "se_ratio_mc_over_analytic_max_abs_dev": float(np.max(np.abs(m.sd_est_kg / se_an - 1))),
        "max_abs_bias_over_se": float(np.max(np.abs(m.bias_kg) / m.sd_est_kg * np.sqrt(400))),
        "peak_true_t_per_day_average_mef": float(a.true_t_per_day.max()),
        "peak_size_mw_average_mef": int(a.true_t_per_day.idxmax()),
        "min_years_bernoulli_average_mef": float(a.years_bernoulli.min()),
        "min_years_paired_average_mef": float(a.years_paired.min()),
        "min_years_bernoulli_any": float(grid.years_bernoulli.min()),
        "min_years_paired_any": float(grid.years_paired.min()),
        "years_bernoulli_100mw": float(a.loc[100, "years_bernoulli"]),
        "years_paired_100mw": float(a.loc[100, "years_paired"]),
        "years_bernoulli_1gw": float(a.loc[1000, "years_bernoulli"]),
        "years_paired_1gw": float(a.loc[1000, "years_paired"]),
        "power_1y_bernoulli_1gw": float(mc[(mc.schedule == "average") & (mc.truth == "mef") & (mc.size_mw == 1000) & (mc.design == "bernoulli")].power.iloc[0]),
        "power_1y_paired_1gw": float(mc[(mc.schedule == "average") & (mc.truth == "mef") & (mc.size_mw == 1000) & (mc.design == "paired")].power.iloc[0]),
        "claim_over_true_1gw": float(a.loc[1000, "claimed_t_per_day"] / a.loc[1000, "true_t_per_day"]),
        "max_abs_drift_over_peak_effect": float(drift.drift_kg_per_day.abs().max() / 1e3 / a.true_t_per_day.max()),
        "min_abs_drift_over_peak_effect": float(drift.drift_kg_per_day.abs().min() / 1e3 / a.true_t_per_day.max()),
    }
    pd.DataFrame([summ]).T.rename(columns={0: "value"}).to_csv(OUT / "verification_summary.csv")
    print(pd.Series(summ).round(3).to_string())
    plot()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grid = pd.read_csv(OUT / "verification_grid.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for (sched, truth), col, ls in ((("average", "mef"), "k", "-"), (("average", "gas"), "k", ":"),
                                    (("oracle", "mef"), "C2", "-"), (("oracle", "gas"), "C2", ":")):
        q = grid[(grid.schedule == sched) & (grid.truth == truth)]
        ax[0].plot(q.size_mw / 1e3, q.true_t_per_day, ls, color=col, marker="o", ms=3,
                   label=f"true, {'avg-signal' if sched == 'average' else 'oracle'} fleet, {truth} margin")
    q = grid[(grid.schedule == "average") & (grid.truth == "mef")]
    ax[0].plot(q.size_mw / 1e3, q.claimed_t_per_day, "-o", color="C3", ms=3, label="claimed (average signal)")
    ax[0].axhline(q.mde_1y_bernoulli_t.iloc[0], color="C0", ls="--", lw=1, label="MDE, 1-yr i.i.d. trial")
    ax[0].axhline(q.mde_1y_paired_t.iloc[0], color="C1", ls="--", lw=1, label="MDE, 1-yr paired trial")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_ylim(0.05, 1e4)
    ax[0].set_xlabel("fleet mean load, GW")
    ax[0].set_ylabel("daily saving, t CO$_2$")
    ax[0].legend(fontsize=5.5, frameon=False, loc="lower left")
    for design, col in (("years_bernoulli", "C0"), ("years_paired", "C1")):
        for truth, ls in (("mef", "-"), ("gas", ":")):
            q = grid[(grid.schedule == "average") & (grid.truth == truth)]
            ax[1].plot(q.size_mw / 1e3, q[design], ls, color=col, marker="o", ms=3,
                       label=f"{'i.i.d.' if design == 'years_bernoulli' else 'paired'} days, {truth} margin")
    ax[1].axhline(1, color="grey", lw=0.5)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_ylim(0.3, 3e3)
    ax[1].set_xlabel("fleet mean load, GW")
    ax[1].set_ylabel("years of trial for 80% power")
    ax[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    dst = ROOT / "paper" / "sigmetrics" / "fig_verification.pdf"
    fig.savefig(dst)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "verification.png", dpi=150)
    print("wrote", dst.relative_to(ROOT))


if __name__ == "__main__":
    main()
