"""F54: edges and plateaus. The ramp a carbon-aware fleet puts on the grid, and what a ramp limit costs.

For every zone (Electricity Maps, 123 zones, 2022; phi = 0.5, cap +20% and +50%, 24 h
day windows) compute
  * the hourly carbon-optimal (water-filling) schedule and its top-of-hour steps;
  * the exact ramp-limited optimum (HiGHS LP on a 5-minute grid, one week per month)
    for ramp limits rho in {4, 2, 1, 0.5, 0.25} flexible ranges per hour (a full swing
    in 15 min .. 4 h), on the piecewise-constant hourly signal and on a smooth
    (interpolated) signal;
  * the closed-form ramp-cost law (optimally placed and centred ramps) on the same weeks.
Fleet side: a fleet spread over the Continental European synchronous area (equal
weights, and concentrated in three hub zones) and over the US Eastern Interconnection:
largest aggregate top-of-hour step per unit of fleet flexible range (synchronisation),
and the fleet size whose step equals the CE reference incident (3 GW).
Dithering check: N facilities with uniform random switch offsets reproduce the centred
ramp in aggregate and its cost in expectation.

Outputs: results/ramp_{zones,summary,fleet,checks}.csv, figures/ramp.png,
paper/sigmetrics/fig_ramp.pdf. ``--plot-only`` re-plots from the CSVs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import ramp as R
from carbonshift.data import load_carbon
from carbonshift.waterfill import saving_waterfill

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
YEAR = 2022
PHI = 0.5
HS = (0.2, 0.5)
RHOS = (4.0, 2.0, 1.0, 0.5, 0.25)
N = 12  # grid points per hour (5 min)
WEEK_STARTS = [d * 24 for d in range(3, 365 - 7, 30)]  # one week per ~month (12 weeks)
CE = ["AT", "BA", "BE", "BG", "CH", "CZ", "DE", "DK-DK1", "ES", "FR", "GR", "HR", "HU", "IT-CNO",
      "IT-CSO", "IT-NO", "IT-SAR", "IT-SIC", "IT-SO", "LU", "NL", "PL", "PT", "RO", "SI", "SK"]
CE_HUBS = ["DE", "NL", "FR"]
EI_PREFIX = ("US-CAR", "US-FLA", "US-MIDA", "US-MIDW", "US-CENT", "US-NE", "US-NY", "US-SE", "US-TEN")
CE_REFERENCE_INCIDENT_GW = 3.0


def _zone(args):
    z, ci = args
    rows = []
    for h in HS:
        r = PHI + h
        x, lam = R.waterfill_day_schedule(ci, PHI, h)
        st = R.step_stats(x, r)
        S_year = R.baseline_saving(ci, x, PHI)
        row = dict(zone=z, h=h, saving_year=S_year, saving_check=saving_waterfill(ci, PHI, 1 + h),
                   mean_ci=float(np.mean(ci)), **st)
        kinds = ("step", "linear") if h == HS[0] else ("step",)
        for kind in kinds:
            s0 = 0.0
            lost = {rho: 0.0 for rho in RHOS}
            law = {rho: 0.0 for rho in RHOS}
            lawc = {rho: 0.0 for rho in RHOS}
            for w0 in WEEK_STARTS:
                w = ci[w0:w0 + 7 * 24]
                cf = R.fine_signal(w, N, kind)
                x0 = R.ramp_lp(cf, N, PHI, h, np.inf)
                base = R.lp_saving(cf, x0, PHI)
                s0 += base
                for rho in RHOS:
                    xr = R.ramp_lp(cf, N, PHI, h, rho)
                    lost[rho] += base - R.lp_saving(cf, xr, PHI)
                    if kind == "step":
                        law[rho] += R.ramp_cost_law(w, PHI, h, rho)
                        lawc[rho] += R.ramp_cost_law(w, PHI, h, rho, centred=True)
            row[f"{kind}_weeks_saving"] = s0 / len(WEEK_STARTS)
            for rho in RHOS:
                row[f"{kind}_lost_pct_rho{rho:g}"] = 100 * lost[rho] / s0 if s0 > 0 else np.nan
                if kind == "step":
                    row[f"law_pct_rho{rho:g}"] = 100 * law[rho] / s0 if s0 > 0 else np.nan
                    row[f"lawc_pct_rho{rho:g}"] = 100 * lawc[rho] / s0 if s0 > 0 else np.nan
        rows.append(row)
    return rows


def fleet_table(df, year=YEAR):
    out = []
    ei = [c for c in df.columns if c.startswith(EI_PREFIX)]
    areas = {f"CE equal ({len(CE)} zones)": (CE, None), "CE hubs DE/NL/FR": (CE_HUBS, None),
             f"US Eastern Interconnection ({len(ei)} BAs)": (ei, None), "single zone (DE)": (["DE"], None)}
    for h in HS:
        r = PHI + h
        for name, (zones, _) in areas.items():
            X = np.column_stack([R.waterfill_day_schedule(df[z].to_numpy(), PHI, h)[0].ravel() for z in zones])
            st = R.fleet_steps(X, np.ones(len(zones)), r)
            # fleet mean load (GW) whose largest top-of-hour step equals the CE reference incident
            fleet_gw = CE_REFERENCE_INCIDENT_GW / (st["max_step"] * r)
            out.append(dict(year=year, area=name, h=h, n_zones=len(zones), **st, fleet_gw_for_3gw_step=fleet_gw,
                            ramp_1h_gw_per_min_per_gw=st["max_step"] * r / 60))
    return pd.DataFrame(out)


def dither_check(ci, h=0.2, n_fac=4000, seed=0):
    """N facilities, same signal, uniform switch offsets in [-1/2, 1/2] h on a 1-minute grid
    over one week: aggregate vs the centred 1-hour ramp, and mean extra carbon vs the law."""
    rng = np.random.default_rng(seed)
    w = ci[100 * 24:107 * 24]
    x, lam = R.waterfill_day_schedule(w, PHI, h)
    xs = np.repeat(x.ravel(), 60)  # 1-min
    cs = np.repeat(w, 60)
    T = len(xs)
    agg = np.zeros(T)
    extra = []
    for _ in range(n_fac):
        off = int(rng.integers(-30, 30))
        xi = np.roll(xs, off)
        if off > 0:
            xi[:off] = xs[0]
        elif off < 0:
            xi[off:] = xs[-1]
        agg += xi
        extra.append(np.mean(cs * (xi - xs)) )
    agg /= n_fac
    # centred 1-hour ramp = moving average of the step schedule over 60 minutes
    k = np.ones(60) / 60
    ramp = np.convolve(np.pad(xs, (30, 29), mode="edge"), k, mode="valid")
    inner = slice(60, T - 60)
    # energy-neutral by construction to O(1/n); compare cost to centred law (rho = 1 per range)
    law_c = R.ramp_cost_law(w, PHI, h, 1.0, centred=True)
    # per-day energy drift from rolling across midnight is a boundary effect; report it
    return dict(max_abs_gap_agg_vs_ramp=float(np.abs(agg - ramp)[inner].max() / (PHI + h)),
                max_agg_step_per_min=float(np.abs(np.diff(agg)).max() / (PHI + h)),
                max_raw_step_per_min=float(np.abs(np.diff(xs)).max() / (PHI + h)),
                mean_extra=float(np.mean(extra)), mc_se=float(np.std(extra) / np.sqrt(n_fac)),
                centred_law_unconstrained=float(np.mean(cs * (ramp - xs))), centred_law=law_c)


def summarise(z):
    rows = []
    for h, g in z.groupby("h"):
        row = dict(h=h, zones=len(g), median_saving=g.saving_year.median(),
                   median_steps_per_day=g.steps_per_day.median(),
                   median_full_steps_per_day=g.full_steps_per_day.median(),
                   share_max_step_full=float((g.max_step > 0.999).mean()))
        for kind in ("step", "linear"):
            for rho in RHOS:
                col = f"{kind}_lost_pct_rho{rho:g}"
                if col in g:
                    v = g[col].dropna()
                    row[f"{kind}_lost_median_rho{rho:g}"] = v.median()
                    row[f"{kind}_lost_p90_rho{rho:g}"] = v.quantile(0.9)
        for rho in RHOS:
            col = f"law_pct_rho{rho:g}"
            v = g[[col, f"step_lost_pct_rho{rho:g}"]].dropna()
            row[f"law_median_rho{rho:g}"] = v[col].median()
            row[f"law_over_lp_median_rho{rho:g}"] = (v[col] / v[f"step_lost_pct_rho{rho:g}"]).replace(
                [np.inf, -np.inf], np.nan).median()
            row[f"law_lp_spearman_rho{rho:g}"] = v[col].corr(v[f"step_lost_pct_rho{rho:g}"], method="spearman")
        rows.append(row)
    return pd.DataFrame(rows)


def plot():
    from carbonshift import plotting as PL
    import matplotlib.pyplot as plt
    PL.setup()
    z = pd.read_csv(OUT / "ramp_zones.csv")
    g = z[z.h == HS[0]]
    tau = [60 / r for r in RHOS]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for kind, ls, lab in (("step", "-", "hourly step signal (LP)"), ("linear", "--", "smooth signal (LP)")):
        med = [g[f"{kind}_lost_pct_rho{r:g}"].median() for r in RHOS]
        p90 = [g[f"{kind}_lost_pct_rho{r:g}"].quantile(0.9) for r in RHOS]
        ax[0].plot(tau, med, ls, marker="o", color="C0" if kind == "step" else "C1", label=lab + ", median")
        ax[0].plot(tau, p90, ls, color="C0" if kind == "step" else "C1", alpha=0.45, label=lab + ", p90")
    law = [g[f"law_pct_rho{r:g}"].median() for r in RHOS]
    ax[0].plot(tau, law, ":", marker="x", color="k", label="closed-form law, median")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xticks(tau)
    ax[0].set_xticklabels([f"{t:g}" for t in tau])
    ax[0].xaxis.set_minor_locator(plt.NullLocator())
    ax[0].set_xlabel("time for a full on/off swing (min)")
    ax[0].set_ylabel("saving lost to the ramp limit (%)")
    ax[0].legend(fontsize=6)
    f = pd.read_csv(OUT / "ramp_fleet.csv")
    f = f[f.h == HS[0]]
    ax[1].barh(f.area, f.max_step, color="C2")
    ax[1].set_xlabel("largest top-of-hour fleet step\n(share of fleet flexible range)")
    ax[1].set_xlim(0, 1.05)
    fig.tight_layout()
    PL.save(fig, "ramp")
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_ramp.pdf")


def main():
    if "--plot-only" in sys.argv:
        plot()
        return
    df = load_carbon(YEAR)
    jobs = [(z, df[z].to_numpy()) for z in df.columns if np.isfinite(df[z].to_numpy()).all()]
    with ProcessPoolExecutor() as ex:
        rows = [r for rs in ex.map(_zone, jobs) for r in rs]
    z = pd.DataFrame(rows)
    z.to_csv(OUT / "ramp_zones.csv", index=False)
    s = summarise(z)
    s.to_csv(OUT / "ramp_summary.csv", index=False)
    f = fleet_table(df)
    f.to_csv(OUT / "ramp_fleet.csv", index=False)
    fy = pd.concat([fleet_table(load_carbon(y), y) for y in (2020, 2021, 2022)])
    fy.to_csv(OUT / "ramp_fleet_years.csv", index=False)
    # independent re-derivation: the hourly optimum from an LP (n = 1) instead of sorting
    Xlp = np.column_stack([np.concatenate([R.ramp_lp(df[z].to_numpy()[w * 168:(w + 1) * 168], 1, PHI, HS[0], np.inf)
                                           for w in range(52)]) for z in CE])
    checks = dict(max_rel_err_saving_vs_waterfill=float(
        (abs(z.saving_year - z.saving_check) / z.saving_check.abs().clip(lower=1e-9)).max()),
        ce_max_step_sorted=float(f[(f.h == HS[0]) & f.area.str.startswith("CE equal")].max_step.iloc[0]),
        ce_max_step_lp=R.fleet_steps(Xlp, np.ones(len(CE)), PHI + HS[0])["max_step"])
    checks.update({f"dither_{k}": v for k, v in dither_check(df["DE"].to_numpy()).items()})
    pd.DataFrame([checks]).T.rename(columns={0: "value"}).to_csv(OUT / "ramp_checks.csv")
    print(s.T.to_string())
    print(f.to_string())
    print(pd.Series(checks).to_string())
    plot()


if __name__ == "__main__":
    main()
