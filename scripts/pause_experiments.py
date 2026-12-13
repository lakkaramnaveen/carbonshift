"""F53: pausing is level-crossing. Suspend/resume with a resume overhead.

For every zone (Electricity Maps, 123 zones, 2022) and job/slack pair, compute
Sukprasert's three bounds (run now, defer = best contiguous block, interrupt =
cleanest J hours) plus the exact optimum when each resume costs ``kappa`` hours
of the job's power at the resume hour, and the optimum with at most K blocks.

Checks (written to results/pause_checks.csv):
* kappa = 0 run emissions equal temporal.shift_one_zone's interrupt bound and
  K = 1 equals its defer bound (exact);
* envelope theorem: d(cost*)/d(kappa) = emissions of the optimum's resumes,
  i.e. (blocks - 1) x mean resume intensity, checked by finite difference;
* discrete-time Rice formula vs the free optimum's block count.

Outputs: results/pause_{zones,summary,checks}.csv, figures/pause.png,
paper/sigmetrics/fig_pause.pdf. ``--plot-only`` re-plots from the CSVs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import pause as P
from carbonshift import temporal
from carbonshift.data import as_matrix, load_carbon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
YEAR = 2022
CASES = ((6, 24), (24, 24), (24, 168), (168, 168))
STRIDE = {24: 7, 168: 13}
KAPPAS = (0.0, 1 / 60, 5 / 60, 0.25, 0.5, 1.0, 2.0)
BUDGETS = (2, 3, 4)
YEAR_JOBS = (24, 168)
YEAR_KAPPAS = (0.0, 5 / 60, 0.25, 1.0)


def _zone(args):
    z, ci = args
    rows, checks = [], []
    for job, slack in CASES:
        W = P.windows(ci, job, slack, stride=STRIDE[slack])
        ok = np.isfinite(W).all(axis=1)
        W = W[ok]
        base = W[:, :job].sum(axis=1)
        defer = P.budgeted(W, job, 1)
        ref = temporal.shift_one_zone(ci, job, slack)
        free = P.costed(W, job, 0.0)
        extra = (defer - free.run).mean()
        row = dict(zone=z, job=job, slack=slack, base=base.mean(), defer=defer.mean(),
                   interrupt=free.run.mean(), extra_pct=100 * extra / base.mean(),
                   defer_pct=100 * (base - defer).mean() / base.mean(),
                   blocks_free=free.blocks.mean(), blocks_threshold=P.free_blocks(W, job).mean(),
                   rice=P.rice_segments(W, job))
        for k in KAPPAS[1:]:
            r = P.costed(W, job, k)
            row[f"keep_k{k * 60:.0f}m"] = 100 * (defer - r.cost).mean() / extra if extra > 0 else np.nan
            row[f"blocks_k{k * 60:.0f}m"] = r.blocks.mean()
            # envelope check at this kappa: slope vs resume emissions
            h = 1e-4
            r2 = P.costed(W, job, k + h)
            slope = (r2.cost - r.cost).mean() / h
            resume_em = ((r.cost - r.run) / k).mean()
            checks.append(dict(zone=z, job=job, slack=slack, kappa=k, fd_slope=slope,
                               resume_emissions=resume_em))
        for K in BUDGETS:
            row[f"keep_K{K}"] = 100 * (defer - P.budgeted(W, job, K)).mean() / extra if extra > 0 else np.nan
        sel = np.arange(0, len(ci) - job, STRIDE[slack])[ok]
        checks.append(dict(zone=z, job=job, slack=slack, kappa=-1,
                           max_err_interrupt=float(np.abs(free.run - ref.interrupt[sel]).max()),
                           max_err_defer=float(np.abs(defer - ref.defer[sel]).max())))
        rows.append(row)
    for job in YEAR_JOBS:
        ref = temporal.shift_one_zone(ci, job, 10**6)
        extra = (ref.defer - ref.interrupt).mean()
        row = dict(zone=z, job=job, slack=8760, base=ref.baseline.mean(), defer=ref.defer.mean(),
                   interrupt=ref.interrupt.mean(), extra_gjh=extra / job,
                   extra_pct=100 * extra / ref.baseline.mean(),
                   defer_pct=100 * (ref.baseline - ref.defer).mean() / ref.baseline.mean())
        for k in YEAR_KAPPAS:
            r = P.costed_to_year_end(ci, job, k)
            if k == 0:
                row["blocks_free"] = r.blocks.mean()
                checks.append(dict(zone=z, job=job, slack=8760, kappa=-1,
                                   max_err_interrupt=float(np.abs(r.run - ref.interrupt).max())))
            else:
                row[f"keep_k{k * 60:.0f}m"] = 100 * (ref.defer - r.cost).mean() / extra if extra > 0 else np.nan
                row[f"blocks_k{k * 60:.0f}m"] = r.blocks.mean()
                row[f"extra_k{k * 60:.0f}m_gjh"] = (ref.defer - r.cost).mean() / job
        rows.append(row)
    return rows, checks


def run():
    M, zones = as_matrix(load_carbon(YEAR))
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(_zone, [(z, M[:, j]) for j, z in enumerate(zones)]))
    df = pd.DataFrame([r for rows, _ in out for r in rows])
    ck = pd.DataFrame([c for _, cs in out for c in cs])
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "pause_zones.csv", index=False)
    ck.to_csv(OUT / "pause_checks.csv", index=False)
    return df, ck


def summarise(df):
    num = df.drop(columns="zone")
    med = num.groupby(["job", "slack"]).median().reset_index()
    med.insert(2, "stat", "median")
    # pooled (Sukprasert-style): extra and kept extra averaged over zones
    pooled = []
    for (job, slack), g in df.groupby(["job", "slack"]):
        r = dict(job=job, slack=slack, stat="pooled",
                 extra_pct=100 * (g.defer - g.interrupt).sum() / g.base.sum())
        for c in g.columns:
            if c.startswith("keep_k") and g[c].notna().any():
                m = g[c].notna()  # zones with a constant signal have no bonus
                w = (g.defer - g.interrupt)[m]
                r[c] = float((g[c][m] * w).sum() / w.sum())
        if "extra_gjh" in g and g.extra_gjh.notna().all():
            r["extra_gjh"] = g.extra_gjh.mean()  # Sukprasert's pooled g per job-hour
            for c in g.columns:
                if c.startswith("extra_k"):
                    r[c] = g[c].mean()
        pooled.append(r)
    s = pd.concat([med, pd.DataFrame(pooled)], ignore_index=True)
    s.to_csv(OUT / "pause_summary.csv", index=False)
    return s


def plot(df):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    km = [k * 60 for k in KAPPAS[1:]]
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for (job, slack), c in zip(CASES, cols):
        g = df[(df.job == job) & (df.slack == slack)]
        keep = [g[f"keep_k{k:.0f}m"].median() for k in km]
        lo = [g[f"keep_k{k:.0f}m"].quantile(0.25) for k in km]
        hi = [g[f"keep_k{k:.0f}m"].quantile(0.75) for k in km]
        ax[0].plot(km, keep, "o-", color=c, label=f"J={job} h, S={slack} h")
        ax[0].fill_between(km, lo, hi, color=c, alpha=0.15)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("resume overhead (minutes of job power)")
    ax[0].set_ylabel("interruption bonus kept (%)")
    ax[0].set_ylim(0, 100)
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("(a) the bonus is priced by checkpoints", fontsize=9)
    g = df[df.slack < 8760]
    for (job, slack), c in zip(CASES, cols):
        h = g[(g.job == job) & (g.slack == slack)]
        ax[1].scatter(h.rice, h.blocks_free, s=8, color=c, alpha=0.6, label=f"J={job}, S={slack}")
    m = float(np.nanmax(g[["rice", "blocks_free"]].to_numpy()))
    ax[1].plot([1, m], [1, m], "k--", lw=0.8)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("Rice prediction (variance, lag-1 corr.)")
    ax[1].set_ylabel("blocks of free optimum")
    ax[1].set_title("(b) pauses are level crossings", fontsize=9)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "pause.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_pause.pdf")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        df = pd.read_csv(OUT / "pause_zones.csv")
    else:
        df, ck = run()
        env = ck[ck.kappa > 0]
        rel = (env.fd_slope - env.resume_emissions).abs() / env.resume_emissions.abs().clip(lower=1e-9)
        print("envelope check: median rel err", float(rel.median()), "p95", float(rel.quantile(0.95)))
        lim = ck[ck.kappa == -1]
        print("max |interrupt - Sukprasert|", float(lim.max_err_interrupt.max()),
              "max |defer - Sukprasert|", float(lim.max_err_defer.max()))
    s = summarise(df)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(s.round(2).to_string())
    plot(df)
