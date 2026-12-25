"""F65: the headroom is the oldest hardware (a mixed-vintage fleet makes the virtual battery lossy).

(A) 123 zones x 2020-2022 (Electricity Maps average signal), phi = 0.5, 24 h day-block slack,
    h = 0.2 / 0.5. Two-tier fleet (new generation up to load 1, headroom on a generation k times
    less efficient), k in {1, 1.1, 1.25, 1.5, 2, 3}. Per zone-year: the homogeneous (F21) saving,
    the vintage-aware optimum and the F21 schedule run on the mixed fleet (naive), as shares of
    the flat schedule's emissions; share kept; energy increase; share of days the naive schedule
    raises emissions.
(B) Vintage ladder: n = 5 equal yearly vintages over [0, 1 + h], each r = 1.05 / 1.1 / 1.2 / 1.3
    times less efficient than the next newer one (merit-order dispatch).
(C) 48 US balancing authorities, 2022 (EIA-930), average and marginal signals, same fleets.
(D) Second derivations: the pairing closed form vs the greedy on every zone-year (k = 1.25,
    h = 0.2), the greedy vs a HiGHS LP on 40 random zone-days of the ladder fleet, and the
    uniform fleet vs waterfill.saving_waterfill.

Outputs: results/vintage_*.csv, figures/vintage.png, paper/sigmetrics/fig_vintage.pdf.
Run: python scripts/vintage_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from carbonshift import eia930
from carbonshift import vintage as v
from carbonshift import waterfill as wf
from carbonshift.data import as_matrix, load_carbon

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2020, 2021, 2022)
PHI = 0.5
HS = (0.2, 0.5)
KS = (1.0, 1.1, 1.25, 1.5, 2.0, 3.0)
RS = (1.05, 1.1, 1.2, 1.3)


def fleets(h):
    for k in KS:
        yield "two_tier", k, v.fleet_two_tier(h, k)
    for r in RS:
        yield "ladder5", r, v.fleet_ladder(h, 5, r)


def run_signal(X: np.ndarray, zones: list[str], **key) -> list[dict]:
    rows = []
    for i, z in enumerate(zones):
        ci = X[:, i]
        if not np.isfinite(ci).all() or ci.min() <= 0:
            continue
        R = v.breakeven_k(ci)
        for h in HS:
            for kind, par, f in fleets(h):
                rows.append(dict(**key, zone=z, h=h, fleet=kind, gap=par,
                                 day_ratio_median=float(np.median(R)),
                                 **v.evaluate(ci, PHI, h, f)))
    return rows


def summarise(df: pd.DataFrame, by) -> pd.DataFrame:
    g = df.groupby(by)
    return pd.DataFrame({
        "n": g.size(),
        "saving_hom_median": g.saving_hom.median(),
        "kept_aware_median": g.kept_aware.median(),
        "kept_aware_p25": g.kept_aware.quantile(0.25),
        "kept_aware_p75": g.kept_aware.quantile(0.75),
        "kept_naive_median": g.kept_naive.median(),
        "share_naive_raises": g.saving_naive.apply(lambda s: float((s < -1e-9).mean())),
        "saving_prorata_median": g.saving_prorata.median(),
        "share_prorata_worse_than_flat": g.saving_prorata.apply(lambda s: float((s < 0).mean())),
        "energy_naive_median": g.energy_naive.median(),
        "days_naive_raise_median": g.days_naive_raise.median(),
    }).reset_index()


def checks(X: np.ndarray) -> pd.DataFrame:
    out = []
    # pairing closed form vs greedy (two-tier)
    diffs = []
    for i in range(X.shape[1]):
        ci = X[:, i]
        f = v.fleet_two_tier(0.2, 1.25)
        g = v.emissions(ci, v.schedule_flat(ci), f) - v.emissions(ci, v.schedule_aware(ci, PHI, 0.2, f), f)
        diffs.append(abs(g - v.pairing_saving_two_tier(ci, PHI, 0.2, 1.25)))
    out.append(dict(check="pairing_vs_greedy_two_tier_k1.25_h0.2", max_abs_diff_g=float(max(diffs)), n=len(diffs)))
    # uniform fleet vs the F21 order statistic
    diffs = []
    for i in range(X.shape[1]):
        ci = X[:, i]
        f = v.fleet_uniform(0.2)
        s = v.emissions(ci, v.schedule_flat(ci), f) - v.emissions(ci, v.schedule_naive(ci, PHI, 0.2), f)
        diffs.append(abs(s - wf.saving_waterfill(ci, PHI, 1.2)))
    out.append(dict(check="uniform_vs_saving_waterfill_h0.2", max_abs_diff_g=float(max(diffs)), n=len(diffs)))
    # greedy vs HiGHS LP, ladder fleet, random real zone-days
    rng = np.random.default_rng(65)
    D = X[: X.shape[0] // 24 * 24].reshape(-1, 24, X.shape[1])
    diffs = []
    for _ in range(40):
        c = D[rng.integers(D.shape[0]), :, rng.integers(X.shape[1])]
        h = 0.2
        f = v.fleet_ladder(h, 5, 1.2)
        b = np.concatenate([[0.0], np.cumsum([s[0] for s in f])])
        e = np.array([s[1] for s in f])
        lo, cap = 1 - PHI, 1 + h
        w = np.clip(np.minimum(b[1:], cap) - np.maximum(b[:-1], lo), 0, None)
        cost = (c[:, None] * e[None, :]).ravel()
        res = linprog(cost, A_eq=np.ones((1, cost.size)), b_eq=[24 * PHI],
                      bounds=[(0, wj) for _ in range(24) for wj in w], method="highs")
        lp = (c * v.energy(np.full(24, lo), f)).sum() + res.fun
        gr = (c * v.energy(v.schedule_aware(c, PHI, h, f), f)).sum()
        diffs.append(abs(lp - gr) / lp)
    out.append(dict(check="greedy_vs_highs_lp_ladder5_r1.2_rel", max_abs_diff_g=float(max(diffs)), n=40))
    return pd.DataFrame(out)


def figure(df: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = df[(df.fleet == "two_tier") & (df.h == 0.2)]
    g = d.groupby("gap")
    ks = np.array(sorted(d.gap.unique()))
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for col, lab, colr in (("kept_aware", "vintage-aware optimum", "#1f6f8b"),
                           ("kept_naive", "F21 water-filling on the mixed fleet", "#c0504d")):
        med = g[col].median().reindex(ks)
        lo = g[col].quantile(0.25).reindex(ks)
        hi = g[col].quantile(0.75).reindex(ks)
        ax.plot(ks, med, marker="o", color=colr, label=lab)
        ax.fill_between(ks, lo, hi, color=colr, alpha=0.18, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.axhline(1, color="grey", lw=0.6, ls=":")
    ax.set_xscale("log")
    ax.set_xticks(ks)
    ax.set_xticklabels([f"{k:g}" for k in ks])
    ax.set_ylim(-3, 1.1)
    ax.set_xlabel("energy gap of the headroom generation, k")
    ax.set_ylabel("share of the homogeneous saving")
    ax.legend(fontsize=7, loc="lower left", frameon=False)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures/vintage.png", dpi=160)
    out = ROOT / "paper/sigmetrics/fig_vintage.pdf"
    if out.parent.exists():
        fig.savefig(out)
    plt.close(fig)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for y in YEARS:
        X, zones = as_matrix(load_carbon(y))
        rows += run_signal(X, zones, source="electricitymaps_average", year=y)
        if y == 2022:
            chk = checks(X)
    sig = eia930.signals()
    for col in ("average", "marginal"):
        P = sig.pivot(index="utc", columns="ba", values=col).sort_index()
        X, bas = as_matrix(P)
        rows += run_signal(X, bas, source=f"eia930_{col}", year=2022)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "vintage_per_zone.csv", index=False)
    s = summarise(df, ["source", "fleet", "gap", "h"])
    s.to_csv(RESULTS / "vintage_summary.csv", index=False)
    chk.to_csv(RESULTS / "vintage_checks.csv", index=False)
    # where does the vintage-aware optimum keep anything? the median day's dirty/clean ratio
    em = df[(df.source == "electricitymaps_average") & (df.fleet == "two_tier") & (df.h == 0.2)]
    ratio = em[em.gap == 1.0][["year", "zone", "day_ratio_median"]]
    ratio.describe().to_csv(RESULTS / "vintage_day_ratio.csv")
    figure(df[df.source == "electricitymaps_average"])
    pd.set_option("display.width", 200)
    print(s.round(3).to_string(index=False))
    print(chk.to_string(index=False))
    print(ratio.day_ratio_median.describe())


if __name__ == "__main__":
    main()
