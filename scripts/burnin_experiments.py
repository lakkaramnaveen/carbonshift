"""F58: burn-in before you shift. A job's information is at its front, its energy at its back.

Real GPU-cluster job table (Microsoft Philly, 111,846 jobs, Jeon et al. ATC'19) x the
EuroSys'24 carbon data (123 zones, 2022; 2020 and 2021 as checks):

* failure hazard by job age (actuarial table) and a right-censored Weibull fit;
* the information/energy Lorenz curve: share of failures revealed vs share of GPU
  energy spent by a burn-in of p minutes, with an independent re-derivation of the
  energy share by integrating the empirical survival curve;
* per zone, the energy-weighted saving of whole-job deferral (24 h slack,
  interruptible) vs burn-in-then-defer, against the closed form 1 - e(p);
* per zone, the extra delay before a failure is seen (whole-job vs burn-in).

Outputs: results/burnin_{hazard,lorenz,zones,summary}.csv, figures/burnin.png,
paper/sigmetrics/fig_burnin.pdf. ``--plot-only`` re-plots.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import burnin as b
from carbonshift import slowdown as sd
from carbonshift.data import as_matrix, load_carbon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
P_MIN = [2, 5, 10, 30, 60]


def energy_share_by_survival(jobs: pd.DataFrame, p_h: float) -> float:
    """Independent route: GPU energy of burn-in = integral_0^p of GPUs still running at age t."""
    L = jobs.run_h.to_numpy(float)
    g = jobs.gpus.to_numpy(float)
    order = np.argsort(L)
    Ls, gs = L[order], g[order]
    # GPUs running at age t = sum of g over jobs with L > t; integrate piecewise.
    knots = np.concatenate(([0.0], Ls[Ls < p_h], [p_h]))
    running = gs[::-1].cumsum()[::-1]  # running[i] = sum g for jobs i.. (L >= Ls[i])
    area = 0.0
    for k in range(len(knots) - 1):
        t0, t1 = knots[k], knots[k + 1]
        idx = np.searchsorted(Ls, t0, side="right")
        area += (running[idx] if idx < len(running) else 0.0) * (t1 - t0)
    return area / (g * L).sum()


def run() -> None:
    jobs = sd.load_jobs()
    RES.mkdir(exist_ok=True)
    hz = b.hazard_table(jobs)
    hz.to_csv(RES / "burnin_hazard.csv", index=False)
    k, lam = b.weibull_mle(jobs.run_h, jobs.status == "Failed")
    grid = np.concatenate((np.array(P_MIN) / 60, np.geomspace(1 / 600, 2000, 120)))
    lz = b.lorenz(jobs, np.sort(np.unique(grid)))
    lz.to_csv(RES / "burnin_lorenz.csv", index=False)
    checks = {p: energy_share_by_survival(jobs, p / 60) for p in P_MIN}

    rows = []
    for year in (2022, 2021, 2020):
        M, zones = as_matrix(load_carbon(year))
        for j, z in enumerate(zones):
            ci = M[:, j]
            cache: dict = {}
            for p in P_MIN:
                r = b.burnin_saving(ci, jobs, p / 60, 24, cache)
                row = {"year": year, "zone": z, "p_min": p, **r}
                if year == 2022 and p in (10, 60):
                    row.update(b.discovery_delay(ci, jobs, p / 60, 24))
                rows.append(row)
        print(year, "done", flush=True)
    zt = pd.DataFrame(rows)
    zt.to_csv(RES / "burnin_zones.csv", index=False)

    summ = []
    for p in P_MIN:
        lp = lz[np.isclose(lz.p_min, p)].iloc[0]
        z22 = zt[(zt.year == 2022) & (zt.p_min == p)]
        zall = zt[zt.p_min == p]
        d = {"p_min": p, "energy_share": lp.energy_share, "energy_share_survival_check": checks[p],
             "failures_caught": lp.failures_caught, "kills_by_p": lp.kills_by_p,
             "failed_energy_caught": lp.failed_energy_caught,
             "retained_median_2022": z22.retained.median(), "retained_min_2022": z22.retained.min(),
             "retained_min_all_years": zall.retained.min(),
             "closed_form": z22.closed_form.iloc[0],
             "closed_form_weighted_median_2022": z22.closed_form_weighted.median(),
             "max_abs_gap_table_vs_weighted": (zall.retained - zall.closed_form_weighted).abs().max(),
             "whole_saving_median_2022": z22.whole.median()}
        if "mean_whole_h" in z22 and z22.mean_whole_h.notna().any():
            d.update({"delay_whole_mean_median_zone": z22.mean_whole_h.median(),
                      "delay_burnin_mean_median_zone": z22.mean_burnin_h.median(),
                      "delay_whole_median_median_zone": z22.median_whole_h.median(),
                      "share_seen_at_once": z22.share_zero_burnin.median()})
        summ.append(d)
    s = pd.DataFrame(summ)
    s["weibull_shape"] = k
    s["weibull_scale_h"] = lam
    s["dfr_lorenz_min_gap"] = b.dfr_dominance(jobs)
    s.to_csv(RES / "burnin_summary.csv", index=False)
    print(hz.round(4).to_string())
    print(f"Weibull shape {k:.3f}, scale {lam:.1f} h")
    print(s.round(4).T.to_string())


def plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lz = pd.read_csv(RES / "burnin_lorenz.csv").sort_values("energy_share")
    hz = pd.read_csv(RES / "burnin_hazard.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    mid = np.where(np.isinf(hz.hi_h), hz.lo_h * 3, np.sqrt(np.maximum(hz.lo_h, 1 / 600) * hz.hi_h))
    ax[0].loglog(mid * 60, hz.hazard_per_job_h, "o-", color="#3366aa")
    ax[0].set_xlabel("job age (minutes)")
    ax[0].set_ylabel("failures per job-hour")
    ax[0].set_title("Failure hazard (Philly)", fontsize=9)
    ax[1].semilogx(lz.energy_share * 100, lz.failures_caught * 100, color="#aa3333", label="failures revealed")
    ax[1].semilogx(lz.energy_share * 100, lz.energy_share * 100, ":", color="grey", label="no information advantage")
    for p in P_MIN[1:4]:
        r = lz[np.isclose(lz.p_min, p)].iloc[0]
        ax[1].plot(r.energy_share * 100, r.failures_caught * 100, "k.")
        ax[1].annotate(f"{p} min", (r.energy_share * 100, r.failures_caught * 100), fontsize=7,
                       xytext=(3, -9), textcoords="offset points")
    ax[1].set_xlabel("GPU energy spent in burn-in (%)")
    ax[1].set_ylabel("failed jobs revealed (%)")
    ax[1].set_xlim(0.01, 100)
    ax[1].legend(fontsize=7, loc="lower right")
    ax[1].set_title("Information vs energy", fontsize=9)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "burnin.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_burnin.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
