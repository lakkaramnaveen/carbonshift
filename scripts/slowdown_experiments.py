"""F57: flexibility in the wrong unit, absolute slack versus slowdown.

Real GPU-cluster job mix (Microsoft Philly, 111,846 jobs, Jeon et al. ATC'19) x the
EuroSys'24 carbon data (123 zones, 2020-2022). For each slack policy:

* fleet saving weighted by energy (GPU-hours) and by job count, per zone, from the
  exact per-arrival bounds of temporal.shift_one_zone (interruptible and
  non-interruptible);
* what the policy asks of users: mean / median slack per job, share of jobs
  delayed, median and p90 slowdown bound, GPU-hour-weighted slack;
* a check of the expected-shortfall law (closed form for long jobs under relative
  slack) against the exact bound;
* a fleet simulation on the real Philly arrival stream (Aug-Dec, mapped onto the
  2022 signal by weekday) for 12 zones: realised saving (an independent code path
  for the energy-weighted number) and the peak GPU demand the policy creates when
  every job picks its own cleanest hours (herding, relative to cluster size).

Outputs: results/slowdown_{mix,policies,zones,law,fleet}.csv, figures/slowdown.png,
paper/sigmetrics/fig_slowdown.pdf. ``--plot-only`` re-plots.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import slowdown as sd
from carbonshift.data import as_matrix, load_carbon

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
POLICIES = [("abs", 6), ("abs", 24), ("abs", 72), ("abs", 168),
            ("mice", 1, 24), ("mice", 6, 24),
            ("rel", 0.1), ("rel", 0.25), ("rel", 0.5), ("rel", 1.0), ("rel", 2.0)]
FLEET_ZONES = ["DE", "GB", "US-CAL-CISO", "ES", "PL", "AU-NSW", "IN-WE", "FR", "JP-TK", "NL", "IE", "IT-NO"]


def name(p) -> str:
    if p[0] == "abs":
        return f"abs {p[1]} h"
    if p[0] == "rel":
        return f"slowdown <= {1 + p[1]:g}"
    return f"jobs <= {p[1]} h get {p[2]} h"


def run() -> None:
    RES.mkdir(exist_ok=True)
    jobs = sd.load_jobs()
    mix = sd.length_mix(jobs)
    mix.to_csv(RES / "slowdown_mix.csv")
    zone_rows, pol_rows = [], []
    for year in (2020, 2021, 2022):
        m, z = as_matrix(load_carbon(year))
        for p in POLICIES:
            for inter in (True, False):
                if not inter and p[0] == "mice":
                    continue
                e = sd.evaluate(m, z, mix, p, interruptible=inter)
                for zone, r in e.iterrows():
                    zone_rows.append(dict(year=year, policy=name(p), interruptible=inter, zone=zone, **r.to_dict()))
                w = sd.waiting_stats(jobs, p)
                pol_rows.append(dict(year=year, policy=name(p), kind=p[0], interruptible=inter,
                                     energy_weighted_median=e.energy_weighted.median(),
                                     energy_weighted_mean=e.energy_weighted.mean(),
                                     job_weighted_median=e.job_weighted.median(), **w))
                print(year, name(p), inter, round(e.energy_weighted.median(), 4), flush=True)
    pd.DataFrame(zone_rows).to_csv(RES / "slowdown_zones.csv", index=False)
    pd.DataFrame(pol_rows).to_csv(RES / "slowdown_policies.csv", index=False)

    # Closed form vs exact (2022).
    m, z = as_matrix(load_carbon(2022))
    law_rows = []
    for k in (0.25, 0.5, 1.0):
        for L in (24, 48, 96, 168, 384):
            for j, zone in enumerate(z):
                ci = m[:, j]
                if ci.std() < 1e-6:
                    continue
                law_rows.append(dict(kappa=k, L=L, zone=zone, exact=sd.reduction(ci, L, int(round(k * L))),
                                     law=sd.expected_shortfall_law(ci, L, k)))
    pd.DataFrame(law_rows).to_csv(RES / "slowdown_law.csv", index=False)

    # Fleet simulation on the real arrival stream.
    off = (pd.Timestamp("2022-08-08") - pd.Timestamp("2022-01-01")).days * 24  # Monday, as 2017-08-07
    G = sd.cluster_gpus()
    span = int(np.ceil(jobs.submit_h.max())) + 1
    fleet = []
    for zone in FLEET_ZONES:
        ci = m[:, z.index(zone)]
        for p in [("abs", 24), ("mice", 1, 24), ("rel", 0.25), ("rel", 0.5), ("rel", 1.0)]:
            b, s = sd.fleet_schedule(ci, jobs, p, len(ci), off)
            win = slice(off, off + span)
            fleet.append(dict(zone=zone, policy=name(p), saving=1 - (s @ ci) / (b @ ci),
                              base_peak=b[win].max() / G, shift_peak=s.max() / G, mean_occupancy=b[win].mean() / G,
                              hours_over_cluster=float((s[win] > G).mean()), base_hours_over=float((b[win] > G).mean())))
    pd.DataFrame(fleet).to_csv(RES / "slowdown_fleet.csv", index=False)


def plot() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pol = pd.read_csv(RES / "slowdown_policies.csv")
    pol = pol[(pol.year == 2022) & pol.interruptible]
    mix = pd.read_csv(RES / "slowdown_mix.csv")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    x = np.arange(len(mix))
    ax[0].bar(x - 0.2, mix.job_share * 100, 0.4, label="share of jobs", color="#9aa5b1")
    ax[0].bar(x + 0.2, mix.energy_share * 100, 0.4, label="share of GPU-hours", color="#c2410c")
    ax[0].set_xticks(x[::3]); ax[0].set_xticklabels(mix.L[::3])
    ax[0].set_xlabel("job length (h)"); ax[0].set_ylabel("%"); ax[0].legend(frameon=False, fontsize=8)
    ax[0].set_title("Philly: jobs are mice, energy is elephants", fontsize=9)
    colors = {"abs": "#1f4e79", "rel": "#c2410c", "mice": "#6b7280"}
    for kind, g in pol.groupby("kind"):
        g = g.sort_values("mean_slack_h")
        ax[1].plot(g.mean_slack_h, g.energy_weighted_median * 100, "o-", color=colors[kind],
                   label={"abs": "absolute slack", "rel": "slowdown bound", "mice": "defer short jobs only"}[kind])
        ax[2].plot(g.energy_weighted_slack_h, g.energy_weighted_median * 100, "o-", color=colors[kind])
    ax[1].set_xscale("log"); ax[1].set_xlabel("mean slack per job (h)"); ax[1].set_ylabel("fleet saving, median zone (%)")
    ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("per-job waiting", fontsize=9)
    ax[2].set_xscale("log"); ax[2].set_xlabel("GPU-hour-weighted slack (h)")
    ax[2].set_title("energy-weighted waiting", fontsize=9)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "slowdown.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_slowdown.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
