"""F47: nervous schedulers. Re-planning on fresher carbon information, across 120 zones.

For every zone (Electricity Maps, 2020-2022; zones with a non-constant signal), a
damped-anomaly forecaster (28-day clock + lead-dependent decay of the current anomaly,
fitted on 2020) is scored on 2021-2022 (second split: fitted on 2021, scored on 2022).
phi = 0.5, cap 1.42 (Google-real headroom, F12) and 1.20, daily blocks.

Policies (all execute hour by hour; the day-ahead plan is the commitment):
* da         day-ahead plan, never revised;
* model_th   hourly re-planning on the model re-issued every hour, deadband theta g/kWh
             (theta = 0: model-predictive control);
* splice     the measured intensity of the current hour (perfect) + the forecast for later
             hours issued an hour earlier ("run now if now is cleaner than the forecast");
* anchored   the same measurement, with the forecast for later hours re-issued from it;
* clock_splice the splice with a pure 28-day clock as the forecast (larger level error);
* oracle6    a perfect 6-hour nowcast, anchored (upper bound for better intraday models).

Independent checks (results/replan_checks.csv): the yield bound (min slack >= 0 over every
re-plan of every zone), the envelope scaling (gain ~ delta^2, moved ~ delta) on 12 zones,
an LP (HiGHS) re-solve of the splice re-plan for 200 random zone-days, and the
splice-loss mechanism (regression of each day's splice loss on the forecast's level error).

Outputs: results/replan_{zones,summary,checks,envelope}.csv, figures/replan.png,
paper/sigmetrics/fig_replan.pdf. `--plot-only` redraws.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from carbonshift import replan as R
from carbonshift.data import load_carbon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI = 0.5
THETAS = (0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)
CONFIGS = {
    "model": dict(thetas=THETAS),
    "splice": dict(thetas=(0.0, 10.0), nowcast=1),
    "anchored": dict(thetas=(0.0,), nowcast=1, anchored=True),
    "clock_splice": dict(thetas=(0.0,), nowcast=1, clock_only=True),
    "clock_model": dict(thetas=(0.0,), clock_only=True),
    "oracle6": dict(thetas=(0.0,), nowcast=6, anchored=True),
}
SPLITS = {"2020->2021-22": (None, 366), "2021->2022": (2021, 365)}


def _zone(args):
    zone, series, split, train_days, cap = args
    rows = []
    for name, kw in CONFIGS.items():
        if split != "2020->2021-22" and name not in ("model", "splice", "anchored"):
            continue
        o = R.evaluate(series, PHI, cap, train_days, **kw)
        for th, p in o["policies"].items():
            rows.append({"zone": zone, "split": split, "cap": cap, "config": name, "theta": th,
                         "kept_da": o["kept_da"], "da_yield": o["da_yield"],
                         "rev_mean": o["rev_mean"], "rev_p95": o["rev_p95"],
                         "decay_a1": o["decay_a1"], "decay_a24": o["decay_a24"], **p})
    return rows


def _series(df, split):
    if split == "2021->2022":
        return df[df.index.year >= 2021]
    return df


def run():
    df = load_carbon(None)
    zones = [z for z in df.columns if df[z].std() > 1e-6]
    jobs = []
    for split, (_, td) in SPLITS.items():
        d = _series(df, split)
        for z in zones:
            jobs.append((z, d[z].to_numpy(float), split, td, 1.42))
            if split == "2020->2021-22":
                jobs.append((z, d[z].to_numpy(float), split, td, 1.20))
    with ProcessPoolExecutor() as ex:
        rows = [r for rs in ex.map(_zone, jobs, chunksize=2) for r in rs]
    Z = pd.DataFrame(rows)
    Z.to_csv(OUT / "replan_zones.csv", index=False)
    summ = (Z.groupby(["split", "cap", "config", "theta"])
             [["kept_da", "kept", "gain_share", "dev_share", "churn_share", "yield", "da_yield", "rev_mean", "bound_slack"]]
             .median().reset_index())
    worse = Z.assign(worse=Z.gain_share < 0).groupby(["split", "cap", "config", "theta"]).worse.mean().reset_index()
    summ = summ.merge(worse, on=["split", "cap", "config", "theta"])
    mins = Z.groupby(["split", "cap", "config", "theta"]).bound_slack.min().rename("bound_slack_min").reset_index()
    summ = summ.merge(mins, on=["split", "cap", "config", "theta"])
    summ.to_csv(OUT / "replan_summary.csv", index=False)
    print(summ.to_string())
    checks(df, zones)


def _lp_fill(f, work, rate):
    n = len(f)
    res = linprog(f, A_eq=np.ones((1, n)), b_eq=[work], bounds=[(0, rate)] * n, method="highs")
    return res.x, res.fun


def checks(df, zones):
    rng = np.random.default_rng(47)
    rows = []
    # 1. LP re-solve of splice re-plans on random zone-days (objective equality).
    worst = 0.0
    for _ in range(200):
        z = zones[rng.integers(len(zones))]
        c, m, a, stack = R.zone_forecasts(df[z].to_numpy(float), 366, nowcast=1)
        d = int(rng.integers(366, len(c) // 24))
        k = int(rng.integers(1, 24))
        fc = stack(d)
        g = fc[k][k:]
        work = min(24 * PHI * rng.uniform(0.2, 1.0), 0.92 * (24 - k))
        x = R.fill(g, work, 0.92)
        _, obj = _lp_fill(g, work, 0.92)
        worst = max(worst, abs(float(g @ x) - obj) / max(1.0, abs(obj)))
    rows.append({"check": "fill_vs_lp_rel_err_max", "value": worst})
    # 2. Envelope scaling on 12 zones (2022): slopes of log gain and log moved on log delta.
    env = []
    sample = [z for z in ["DE", "GB", "PL", "FR", "ES", "US-CAL-CISO", "US-TEX-ERCO", "AU-NSW",
                          "IN-WE", "JP-TK", "NL", "IT-NO"] if z in df.columns]
    deltas = np.array([0.25, 0.5, 1.0, 2.0, 4.0])
    d22 = df[df.index.year == 2022]
    for z in sample:
        for r in R.envelope(d22[z].to_numpy(float), PHI, 1.42, deltas, rng):
            env.append({"zone": z, **r})
    E = pd.DataFrame(env)
    E.to_csv(OUT / "replan_envelope.csv", index=False)
    sl_g, sl_m = [], []
    for z, g in E.groupby("zone"):
        sl_g.append(np.polyfit(np.log(g.delta), np.log(g.gain), 1)[0])
        sl_m.append(np.polyfit(np.log(g.delta), np.log(g.moved), 1)[0])
    rows.append({"check": "envelope_gain_slope_median", "value": float(np.median(sl_g))})
    rows.append({"check": "envelope_moved_slope_median", "value": float(np.median(sl_m))})
    # 3. Mechanism: per-day splice loss vs the forecast's level error at the reading hour.
    lv, loss = [], []
    for z in sample:
        c, m, a, stack_m = R.zone_forecasts(df[z].to_numpy(float), 366)
        _, _, _, stack_s = R.zone_forecasts(df[z].to_numpy(float), 366, nowcast=1)
        for d in range(366, len(c) // 24):
            cd = c[24 * d: 24 * d + 24]
            fm, fs = stack_m(d), stack_s(d)
            xm = R.run_day(cd, fm, PHI, 1.42, 0.0)["x"]
            xs = R.run_day(cd, fs, PHI, 1.42, 0.0)["x"]
            sd = cd.std()
            if sd <= 0:
                continue
            # mean |forecast - truth| of the current hour over the day, in units of the day's swing
            err = np.mean([abs(fm[k][k] - cd[k]) for k in range(1, 24)]) / sd
            lv.append(err)
            loss.append(float(cd @ xs - cd @ xm) / (sd * 24 * PHI))
    lv, loss = np.array(lv), np.array(loss)
    q = np.quantile(lv, [0.25, 0.75])
    rows.append({"check": "splice_loss_low_level_err_q1", "value": float(loss[lv <= q[0]].mean())})
    rows.append({"check": "splice_loss_high_level_err_q4", "value": float(loss[lv >= q[1]].mean())})
    rows.append({"check": "splice_loss_vs_level_err_corr", "value": float(np.corrcoef(lv, loss)[0, 1])})
    C = pd.DataFrame(rows)
    C.to_csv(OUT / "replan_checks.csv", index=False)
    print(C.to_string())


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Z = pd.read_csv(OUT / "replan_zones.csv")
    Z = Z[(Z.split == "2020->2021-22") & (Z.cap == 1.42)]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    m = Z[Z.config == "model"].groupby("theta")[["gain_share", "dev_share"]].median()
    ax = axes[0]
    ax.plot(100 * m.dev_share, 100 * m.gain_share, "o-", color="#1f77b4", label="re-plan on model (deadband θ)")
    for th, r in m.iterrows():
        if th in (0.0, 5.0, 20.0):
            ax.annotate(f"θ={th:g}", (100 * r.dev_share, 100 * r.gain_share), fontsize=6,
                        xytext=(3, 3), textcoords="offset points")
    for name, col, lab in [("splice", "#d62728", "perfect reading + forecast"),
                           ("anchored", "#2ca02c", "perfect reading, anchored"),
                           ("clock_splice", "#9467bd", "reading + clock"),
                           ("oracle6", "#ff7f0e", "perfect 6 h nowcast")]:
        s = Z[(Z.config == name) & (Z.theta == 0.0)]
        ax.scatter(100 * s.dev_share.median(), 100 * s.gain_share.median(), color=col, s=25, label=lab, zorder=3)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlim(-1, 45)
    ax.set_xlabel("energy off the day-ahead commitment (%)")
    ax.set_ylabel("gain over day-ahead plan\n(% of perfect saving)")
    ax.legend(fontsize=5.5, loc="upper right", framealpha=0.9)
    ax.grid(alpha=0.3)
    ax = axes[1]
    s = Z[(Z.config == "splice") & (Z.theta == 0.0)]
    a = Z[(Z.config == "anchored") & (Z.theta == 0.0)]
    md = Z[(Z.config == "model") & (Z.theta == 0.0)]
    data = [100 * md.gain_share.to_numpy(), 100 * s.gain_share.to_numpy(), 100 * a.gain_share.to_numpy()]
    ax.boxplot(data, showfliers=False)
    ax.set_xticks([1, 2, 3], ["re-plan\n(model)", "splice", "anchored"], fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("gain over day-ahead\n(% of perfect saving)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "replan.png", dpi=200)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_replan.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    plot()
