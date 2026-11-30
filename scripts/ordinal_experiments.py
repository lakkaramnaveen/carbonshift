"""F38: the carbon signal is an ordering. How many bits does a scheduler need, and of what?

For every zone (Electricity Maps, 123 zones, 2022; 2020-2021 as a stability check),
phi = 0.5, 24 h rolling slack, headroom h in {0.2, 0.42, uncapped}:

* ordinal invariance: the LP optimum on log(c), c^3 and rank(c) saves exactly what
  the optimum on c saves (Edmonds' greedy over a polymatroid base);
* b-bit codes, b = 1..5 (2^b equal-count levels), random tie-break, scored on the
  true signal: absolute gram bands, trailing-30-day percentile, trailing-14-day
  min-max index, +-24 h window percentile, within-day rank; plus the exact
  within-day rank (24 levels) and a gram forecast with 10% iid error;
* checks: (1) the within-day rank's ceiling equals the daily-block optimum /
  rolling optimum, computed independently from order statistics; (2) the
  closed-form expected loss of the day-rank code on daily blocks vs Monte Carlo
  tie-breaks; (3) earliest (least-delay) tie-break instead of random.

Outputs: results/ordinal_{zones,summary,checks}.csv, figures/ordinal_bits.png,
paper/sigmetrics/fig_ordinal.pdf. `--plot-only` re-plots from the CSVs.
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import ordinal as O
from carbonshift import provenance as pv
from carbonshift.data import load_carbon
from carbonshift.waterfill import saving_waterfill

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI = 0.5
HS = (0.2, 0.42, np.inf)
BITS = (1, 2, 3, 4, 5)
CODES = ("absolute", "trailing", "minmax14", "window", "dayrank")


def zone_rows(args):
    zone, year, ci, full = args
    ci = np.asarray(ci, float)
    rows, checks = [], []
    for h in HS:
        cap = 1 + h
        best = O.saving_of_cost(ci, ci, PHI, cap)
        if best < 1e-6:  # flat signal (e.g. a constant hydro zone): nothing to keep
            continue
        row = dict(zone=zone, year=year, h=h, opt=best, mean=float(ci.mean()))

        def k(cost):
            return O.saving_of_cost(ci, cost, PHI, cap) / best

        if full:
            for name, f in (("log", np.log(np.maximum(ci, 1e-3))), ("cube", ci ** 3),
                            ("rank", np.argsort(np.argsort(ci, kind="stable"), kind="stable").astype(float))):
                row[f"inv_{name}"] = k(f)
            for code in CODES:
                for b in BITS:
                    row[f"{code}_{b}"] = k(O.tiebroken(O.CODES[code](ci, b)))
            row["absolute_3_earliest"] = k(O.tiebroken(O.code_absolute(ci, 3), "earliest"))
            row["dayrank_full_earliest"] = k(O.tiebroken(O.code_dayrank_full(ci), "earliest"))
            noisy = ci * (1 + np.random.default_rng(1).normal(0, 0.10, len(ci)))
            row["gram_noise10"] = k(noisy)
        else:
            for code, b in (("absolute", 3), ("absolute", 5), ("window", 5), ("dayrank", 3)):
                row[f"{code}_{b}"] = k(O.tiebroken(O.CODES[code](ci, b)))
        row["dayrank_full"] = k(O.tiebroken(O.code_dayrank_full(ci)))
        # independent route to the day-relative ceiling: daily-block optimum / rolling optimum
        row["block_over_rolling"] = saving_waterfill(ci, PHI, cap) / best
        rows.append(row)
        if full and h == 0.42:
            for b in (1, 2, 3):
                exp_s, opt_s = O.expected_loss_dayrank(ci, PHI, cap, b)
                mc = np.mean([pv.saving_of(ci, pv.waterfill_schedule(O.tiebroken(O.code_dayrank(ci, b), seed=s), PHI, cap), PHI)
                              for s in range(20)])
                checks.append(dict(zone=zone, bits=b, closed_form=exp_s / opt_s, monte_carlo=mc / opt_s))
    return rows, checks


def run():
    jobs = []
    for year in (2022, 2021, 2020):
        df = load_carbon(year)
        jobs += [(z, year, df[z].values, year == 2022) for z in df.columns]
    rows, checks = [], []
    with ProcessPoolExecutor() as ex:
        for r, c in ex.map(zone_rows, jobs, chunksize=2):
            rows += r
            checks += c
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "ordinal_zones.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "ordinal_checks.csv", index=False)


def summarise():
    z = pd.read_csv(OUT / "ordinal_zones.csv")
    z22 = z[z.year == 2022]
    out = []
    for h, g in z22.groupby("h"):
        for col in [c for c in g.columns if c not in ("zone", "year", "h", "opt", "mean")]:
            v = g[col].dropna()
            if len(v):
                out.append(dict(h=h, metric=col, median=v.median(), p10=v.quantile(0.1), p90=v.quantile(0.9),
                                min=v.min(), n=len(v)))
    for (y, h), g in z.groupby(["year", "h"]):
        for col in ("absolute_3", "absolute_5", "window_5", "dayrank_full", "block_over_rolling"):
            out.append(dict(h=h, metric=f"{col}@{y}", median=g[col].median(), p10=g[col].quantile(0.1),
                            p90=g[col].quantile(0.9), min=g[col].min(), n=len(g)))
    s = pd.DataFrame(out)
    s.to_csv(OUT / "ordinal_summary.csv", index=False)
    return s


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    z = pd.read_csv(OUT / "ordinal_zones.csv")
    z = z[z.year == 2022]
    labels = {"absolute": "fixed gram bands", "trailing": "30-day percentile", "minmax14": "14-day min-max index",
              "window": "$\\pm$24 h percentile", "dayrank": "rank within the day"}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7), sharey=True)
    for ax, h, title in zip(axes, (0.42, np.inf), ("headroom +42%", "uncapped")):
        g = z[np.isclose(z.h, h) | (np.isinf(z.h) & np.isinf(h))]
        for code in CODES:
            med = [1 - g[f"{code}_{b}"].median() for b in BITS]
            ax.semilogy(BITS, med, marker="o", ms=3, label=labels[code])
        base = 4.0 if np.isfinite(h) else 2.0  # interior boundary: band width squared; extreme hour: width
        ax.semilogy(BITS, [(1 - g["absolute_1"].median()) * base ** -(b - 1) for b in BITS], "k:", lw=1,
                    label=f"${int(base)}^{{-b}}$")
        ax.axhline(1 - g["gram_noise10"].median(), color="grey", lw=0.8, ls="--", label="grams, 10% error")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("bits per hour")
        ax.set_xticks(BITS)
        ax.grid(alpha=0.3, which="both")
    axes[0].set_ylabel("share of saving lost (median zone)")
    axes[1].legend(fontsize=6.5, loc="lower left")
    axes[0].legend(handles=axes[0].get_lines()[5:6], fontsize=6.5, loc="lower left")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "ordinal_bits.png", dpi=200)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_ordinal.pdf")


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        run()
    s = summarise()
    pd.set_option("display.width", 200)
    print(s.to_string())
    c = pd.read_csv(OUT / "ordinal_checks.csv")
    print(c.groupby("bits")[["closed_form", "monte_carlo"]].median(),
          "max |cf-mc|", (c.closed_form - c.monte_carlo).abs().max())
    plot()
