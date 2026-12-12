"""F52: slack cuts work. Carbon-aware shifting of superseding work.

For superseding work (a run processes the current state, so one run covers all
pending triggers), compare five policies on real carbon traces:
immediate, timing-only (standard carbon-aware, no coalescing), lazy (carbon-blind
debounce: run at the oldest pending trigger's deadline), greedy (carbon-aware
coalescing: run at the cleanest hour of the oldest trigger's window) and the
offline optimum (lot-sizing DP, checked against a MILP).

Grid:
* flat Poisson triggers, 123 Electricity Maps zones, 2020-2022, 3 seeds,
  rate lambda in {1/168, 1/24, 1/6, 1, 4} per hour, slack s in {1, 4, 12, 24} h,
  superseding share e0 in {1, 0.5} (e1 = 1 - e0 additive);
* workday triggers (80% in local 09-18 Mon-Fri), 47 hub zones, 2022, e0 = 1;
* EIA-930 2022, 47 US BAs, average and marginal signals, flat, e0 = 1.

Checks: DP vs scipy MILP on random small instances; lazy energy vs the renewal
law 1 / (lambda (s + 1/p)); lazy uses the fewest runs (interval stabbing);
optimal <= every heuristic.

Outputs: results/coalesce_{zones,summary,checks}.csv, figures/coalesce.png,
paper/sigmetrics/fig_coalesce.pdf. `--plot-only` re-plots from the CSVs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import coalesce as C
from carbonshift.cooling import HUBS
from carbonshift.data import as_matrix, load_carbon
from carbonshift.phase import utc_offset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
RATES = (1 / 168, 1 / 24, 1 / 6, 1.0, 4.0)
SLACKS = (1, 4, 12, 24)
E0S = (1.0, 0.5)
YEARS = (2020, 2021, 2022)
SEEDS = (0, 1, 2)
POL = ("timing", "lazy", "greedy", "optimal")


def _clean(ci):
    ci = np.asarray(ci, float)
    col = np.nanmean(ci, axis=0)
    return np.where(np.isnan(ci), col, ci)


def run_case(args):
    """One (signal, arrivals, year, seed, rate, slack, e0) case over all zones."""
    tag, arrivals, year, seed, lam, s, e0, ci, zones, rates = args
    T, Z = ci.shape
    rng = np.random.default_rng([seed, int(round(lam * 1e4)), s, year])
    rows = []
    if rates is None:
        groups = [(np.arange(Z), C.poisson_triggers(T, lam, rng))]
    else:  # per-zone rate profile (local time)
        groups = [(np.array([k]), C.poisson_triggers(T, rates[k], rng)) for k in range(Z)]
    for idx, n in groups:
        if n.sum() == 0:
            continue
        cz = ci[:, idx]
        e1 = 1.0 - e0
        imm, eimm = C.immediate(cz, n, e0, e1)
        tim, _ = C.timing_only(cz, n, s, e0, e1)
        opt, eopt = C.optimal(cz, n, s, e0, e1)
        for j, k in enumerate(idx):
            lz, elz = C.lazy(cz[:, j], n, s, e0, e1)
            gr, egr = C.greedy(cz[:, j], n, s, e0, e1)
            rows.append(dict(signal=tag, arrivals=arrivals, year=year, seed=seed, rate=lam,
                             slack=s, e0=e0, zone=zones[k], triggers=int(n.sum()),
                             mean_ci=float(cz[:, j].mean()),
                             S_timing=1 - tim[j] / imm[j], S_lazy=1 - lz / imm[j],
                             S_greedy=1 - gr / imm[j], S_optimal=1 - opt[j] / imm[j],
                             E_lazy=elz / eimm, E_greedy=egr / eimm, E_optimal=float(eopt[j]) / eimm))
    return rows


def cases():
    out = []
    for year in YEARS:
        ci, zones = as_matrix(load_carbon(year))
        ci = _clean(ci)
        for seed in SEEDS:
            for lam in RATES:
                for s in SLACKS:
                    for e0 in E0S:
                        out.append(("electricitymaps", "flat", year, seed, lam, s, e0, ci, zones, None))
    df = load_carbon(2022)
    hubs = [z for z in HUBS if z in df.columns]
    ci = _clean(df[hubs].to_numpy())
    for lam in RATES:
        for s in SLACKS:
            rates = [C.workday_rate(len(ci), lam, utc_offset(z), start_weekday=5) for z in hubs]
            for seed in SEEDS:
                out.append(("electricitymaps", "workday", 2022, seed, lam, s, 1.0, ci, hubs, rates))
    from carbonshift.eia930 import signals
    sig = signals()
    for col in ("average", "marginal"):
        w = sig.pivot(index="utc", columns="ba", values=col).sort_index()
        w = w.loc[:, w.notna().mean() > 0.9]
        ci = _clean(w.to_numpy())
        for lam in RATES:
            for s in SLACKS:
                for seed in SEEDS:
                    out.append((f"eia930_{col}", "flat", 2022, seed, lam, s, 1.0, ci, list(w.columns), None))
    return out


def checks():
    rng = np.random.default_rng(7)
    rows, gap, stab = [], 0.0, True
    for _ in range(200):
        T = int(rng.integers(8, 40)); s = int(rng.integers(0, 6))
        lam = float(rng.choice([0.05, 0.2, 0.6, 2.0])); e0 = float(rng.choice([1.0, 0.5, 0.0]))
        ci = rng.uniform(20, 800, T); n = C.poisson_triggers(T, lam, rng)
        if n.sum() == 0:
            continue
        dp, eo = C.optimal(ci, n, s, e0, 1 - e0)
        gap = max(gap, abs(dp - C.lp_optimal(ci, n, s, e0, 1 - e0)) / dp)
        assert C.lazy(ci, n, s, e0, 1 - e0)[0] >= dp - 1e-9
        assert C.greedy(ci, n, s, e0, 1 - e0)[0] >= dp - 1e-9
        if e0 == 1.0:
            stab &= C.lazy(ci, n, s)[1] <= eo + 1e-9  # lazy = fewest runs
    rows.append(dict(check="DP vs MILP, 200 random instances, max relative gap", value=gap))
    rows.append(dict(check="lazy uses the fewest runs (interval stabbing), all instances", value=float(stab)))
    # renewal law, long series
    for lam in RATES:
        for s in SLACKS:
            T = 24 * 365 * 20
            n = C.poisson_triggers(T, lam, np.random.default_rng(3))
            sim = C.lazy(np.ones(T), n, s)[1] / n.sum()
            rows.append(dict(check=f"lazy energy share lam={lam:.4g} s={s}: simulated / renewal law",
                             value=sim / C.lazy_energy_share(lam, s)))
    return pd.DataFrame(rows)


def summarise(z):
    g = z.groupby(["signal", "arrivals", "e0", "rate", "slack"])
    med = g[[f"S_{p}" for p in POL] + ["E_lazy", "E_greedy", "E_optimal"]].median()
    med["greedy_worse_than_lazy"] = g.apply(lambda d: (d.S_greedy < d.S_lazy - 1e-12).mean())
    med["timing_beats_lazy"] = g.apply(lambda d: (d.S_timing > d.S_lazy + 1e-12).mean())
    med["optimal_minus_lazy_pp"] = 100 * (med.S_optimal - med.S_lazy)
    med["law_lazy_energy"] = [C.lazy_energy_share(r, s) for (_, _, _, r, s) in med.index]
    # break-even trigger interval (hours) above which timing beats coalescing
    tau = med.S_timing.clip(1e-9, 0.99)
    sl = med.index.get_level_values("slack").to_numpy(float)
    med["breakeven_interval_h"] = 1.0 / C.breakeven_rate(tau.to_numpy(), sl)
    return med.reset_index()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sm = pd.read_csv(OUT / "coalesce_summary.csv")
    d = sm[(sm.signal == "electricitymaps") & (sm.arrivals == "flat") & (sm.e0 == 1.0)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    for s, ls in zip((4, 24), ("--", "-")):
        e = d[d.slack == s].sort_values("rate")
        x = 1 / e.rate
        ax.plot(x, 100 * e.S_optimal, ls, color="#1b6ca8", label=f"optimal, s={s} h")
        ax.plot(x, 100 * e.S_lazy, ls, color="#7aa6c2", lw=1, label=f"carbon-blind debounce, s={s} h")
        ax.plot(x, 100 * e.S_greedy, ls, color="#d1495b", lw=1, label=f"carbon-aware greedy, s={s} h")
        ax.plot(x, 100 * e.S_timing, ls, color="#888888", label=f"timing only, s={s} h")
    ax.set_xscale("log"); ax.set_xlabel("mean time between triggers (h)")
    ax.set_ylabel("emissions saved vs run-on-arrival (%)")
    ax.legend(fontsize=5, frameon=False, loc="upper right")
    ax = axes[1]
    e = d[d.slack == 24].sort_values("rate")
    ax.bar(np.arange(len(e)) - 0.2, 100 * (1 - e.E_optimal), 0.4, color="#1b6ca8", label="energy cut (runs skipped)")
    ax.bar(np.arange(len(e)) + 0.2, 100 * e.S_timing, 0.4, color="#888888", label="timing-only saving")
    ax.set_xticks(np.arange(len(e)), [f"{1/r:.3g}" for r in e.rate])
    ax.set_xlabel("mean time between triggers (h), s = 24 h"); ax.set_ylabel("%")
    ax.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "coalesce.png", dpi=160)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_coalesce.pdf")


def main():
    if "--plot-only" in sys.argv:
        plot(); return
    cs = cases()
    with ProcessPoolExecutor(4) as ex:
        rows = [r for rr in ex.map(run_case, cs, chunksize=4) for r in rr]
    z = pd.DataFrame(rows)
    z.to_csv(OUT / "coalesce_zones.csv.gz", index=False, float_format="%.5g")
    sm = summarise(z)
    sm.to_csv(OUT / "coalesce_summary.csv", index=False, float_format="%.5g")
    ck = checks()
    ck.to_csv(OUT / "coalesce_checks.csv", index=False, float_format="%.6g")
    print(ck.to_string())
    plot()


if __name__ == "__main__":
    main()
