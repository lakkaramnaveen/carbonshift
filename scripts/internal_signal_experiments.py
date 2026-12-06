"""F46: inside a carbon-aware facility, the clean hours are already taken.

For every zone (Electricity Maps, 123 zones, 2020-2022), flexible share phi in
{0.13 (Google PowerData2019 non-production share, median), 0.25, 0.5}, headroom h in
{0.2, 0.42 (Google-real, F12), 1.0}, 24 h day windows, compute the internal marginal
carbon m_t = max(c_t, lam_day) of the optimal (water-filling) schedule and

* second_layer_kept: what a second carbon-aware layer (a tenant scheduler on top of the
  provider's) saves per unit moved, as a share of what the grid signal promises;
* understatement: how much per-job footprints at the grid intensity understate the
  marginal carbon of inflexible work;
* clean_owned: share of below-mean hours whose internal marginal is above the grid value;
* rent identity: marginal charging over-collects exactly cap x sum (lam - c)^+.

On 53 US balancing authorities (EIA-930 2022) the same on the marginal signal.

Independent checks (results/internal_signal_checks.csv): LP duals (HiGHS) on 30 days of
12 zones vs the closed form; a finite-difference re-solve of the facility with a small
tenant job vs the closed-form second-layer saving; and a non-flat base load (Google
fleet-median weekly shape) solved by LP duals, 2022, h = 0.42, phi = 0.5.

Outputs: results/internal_signal_{zones,bas,summary,checks,shaped}.csv,
figures/internal_signal.png, paper/sigmetrics/fig_internal.pdf. `--plot-only` redraws.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import internal_signal as isg
from carbonshift.data import load_carbon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHIS = (0.13, 0.25, 0.5)
HS = (0.2, 0.42, 1.0)


def run_zones() -> pd.DataFrame:
    rows = []
    for year in (2020, 2021, 2022):
        df = load_carbon(year)
        for zone in df.columns:
            ci = df[zone].to_numpy(dtype=float)
            for phi in PHIS:
                for h in HS:
                    r = isg.analyse(ci, phi, 1.0 + h)
                    rows.append({"year": year, "zone": zone, "phi": phi, "h": h, **r.__dict__})
    return pd.DataFrame(rows)


def run_bas() -> pd.DataFrame:
    from carbonshift.eia930 import signals

    s = signals()
    rows = []
    for ba, d in s.groupby("ba"):
        d = d.sort_values("utc")
        for sig in ("average", "marginal"):
            ci = d[sig].to_numpy(dtype=float)
            if not np.isfinite(ci).all():
                continue
            for h in HS:
                r = isg.analyse(ci, 0.5, 1.0 + h)
                rows.append({"ba": ba, "signal": sig, "phi": 0.5, "h": h, **r.__dict__})
    return pd.DataFrame(rows)


def run_checks() -> pd.DataFrame:
    df = load_carbon(2022)
    rng = np.random.default_rng(46)
    zones = sorted(rng.choice(df.columns, 11, replace=False).tolist() + ["US-CAL-CISO"])
    rows = []
    for zone in zones:
        ci = df[zone].to_numpy(dtype=float)
        for phi, h in ((0.5, 0.2), (0.5, 0.42), (0.25, 1.0)):
            cap = 1.0 + h
            days = ci[: 30 * 24].reshape(-1, 24)
            m = isg.internal_signal(ci[: 30 * 24], phi, cap).reshape(-1, 24)
            lp = np.vstack([isg.lp_duals(dd, phi, cap) for dd in days])
            naive, fd = isg.nested_saving(ci, phi, cap, eps=1e-4)
            cf = isg.analyse(ci, phi, cap)
            rows.append({"zone": zone, "phi": phi, "h": h,
                         "max_abs_lp_vs_closed": float(np.abs(lp - m).max()),
                         "second_layer_closed": cf.second_layer_true, "second_layer_resolve": fd,
                         "abs_diff_resolve": abs(cf.second_layer_true - fd),
                         "rent": cf.rent_per_day, "capacity_rent": cf.capacity_rent,
                         "abs_diff_rent": abs(cf.rent_per_day - cf.capacity_rent)})
    return pd.DataFrame(rows)


def run_shaped() -> pd.DataFrame:
    """Non-flat inflexible base (Google fleet-median weekly shape), LP duals, 2022, phi 0.5, h 0.42."""
    from carbonshift.google_power import tile, week_profile

    df = load_carbon(2022)
    prof = week_profile()
    phi, cap = 0.5, 1.42
    base = (1.0 - phi) * tile(prof, df.index)
    # the cap must still admit every day's flexible work: scale cap per facility is fixed at 1.42
    rows = []
    for zone in df.columns:
        ci = df[zone].to_numpy(dtype=float)
        n = len(ci) // 24
        naive, true, under = [], [], []
        for d in range(n):
            c = ci[d * 24:(d + 1) * 24]
            b = base[d * 24:(d + 1) * 24]
            m = isg.lp_duals(c, phi, cap, base=b)
            naive.append(c.mean() - c.min())
            true.append(m.mean() - m.min())
            under.append(((m - c) * b).sum() / (c * b).sum())
        rows.append({"zone": zone, "second_layer_kept": np.sum(true) / np.sum(naive),
                     "understatement": float(np.mean(under))})
    return pd.DataFrame(rows)


def summarise(z: pd.DataFrame, b: pd.DataFrame, shaped: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (year, phi, h), g in z.groupby(["year", "phi", "h"]):
        out.append({"set": "zones", "year": year, "phi": phi, "h": h, "n": len(g),
                    "kept_median": g.second_layer_kept.median(),
                    "kept_p10": g.second_layer_kept.quantile(0.1), "kept_p90": g.second_layer_kept.quantile(0.9),
                    "pooled_kept": g.second_layer_true.sum() / g.second_layer_naive.sum(),
                    "understatement_median": g.understatement.median(),
                    "clean_owned_median": g.clean_owned.median(),
                    "flattening_median": g.flattening.median()})
    for (sig, h), g in b.groupby(["signal", "h"]):
        out.append({"set": f"bas_{sig}", "year": 2022, "phi": 0.5, "h": h, "n": len(g),
                    "kept_median": g.second_layer_kept.median(),
                    "kept_p10": g.second_layer_kept.quantile(0.1), "kept_p90": g.second_layer_kept.quantile(0.9),
                    "pooled_kept": g.second_layer_true.sum() / g.second_layer_naive.sum(),
                    "understatement_median": g.understatement.median(),
                    "clean_owned_median": g.clean_owned.median(),
                    "flattening_median": g.flattening.median()})
    out.append({"set": "zones_shaped_base", "year": 2022, "phi": 0.5, "h": 0.42, "n": len(shaped),
                "kept_median": shaped.second_layer_kept.median(),
                "kept_p10": shaped.second_layer_kept.quantile(0.1), "kept_p90": shaped.second_layer_kept.quantile(0.9),
                "understatement_median": shaped.understatement.median()})
    return pd.DataFrame(out)


def plot(z: pd.DataFrame) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_carbon(2022)
    ci = df["US-CAL-CISO"].to_numpy(dtype=float)
    day = 160
    c = ci[day * 24:(day + 1) * 24]
    m = isg.internal_signal(c, 0.5, 1.42)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    t = np.arange(24)
    ax[0].step(t, c, where="mid", color="#888888", label="grid intensity $c_t$")
    ax[0].step(t, m, where="mid", color="#1f5fa8", lw=2, label=r"internal marginal $\max(c_t,\lambda)$")
    ax[0].axhline(m.min(), color="#1f5fa8", ls=":", lw=1)
    ax[0].set_xlabel("hour of day (UTC)")
    ax[0].set_ylabel("g CO$_2$/kWh")
    ax[0].set_title("CAISO, one day, $\\varphi$=0.5, +42%", fontsize=9)
    ax[0].legend(fontsize=7, frameon=False)
    g = z[(z.year == 2022) & (z.phi == 0.5)]
    for h, col in zip(HS, ("#c0392b", "#1f5fa8", "#2e8b57")):
        v = np.sort(g[g.h == h].second_layer_kept.dropna().to_numpy())
        ax[1].plot(v, np.linspace(0, 1, len(v)), color=col, label=f"h = +{int(h * 100)}%")
    ax[1].set_xlabel("second layer's saving / grid-signal promise")
    ax[1].set_ylabel("share of zones (CDF)")
    ax[1].set_xlim(0, 1)
    ax[1].legend(fontsize=7, frameon=False)
    ax[1].set_title("123 zones, 2022, $\\varphi$=0.5", fontsize=9)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "internal_signal.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_internal.pdf")


def main() -> None:
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(OUT / "internal_signal_zones.csv"))
        return
    z = run_zones()
    z.to_csv(OUT / "internal_signal_zones.csv", index=False)
    b = run_bas()
    b.to_csv(OUT / "internal_signal_bas.csv", index=False)
    ch = run_checks()
    ch.to_csv(OUT / "internal_signal_checks.csv", index=False)
    sh = run_shaped()
    sh.to_csv(OUT / "internal_signal_shaped.csv", index=False)
    s = summarise(z, b, sh)
    s.to_csv(OUT / "internal_signal_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(index=False))
    print(ch[["max_abs_lp_vs_closed", "abs_diff_resolve", "abs_diff_rent"]].max())
    plot(z)


if __name__ == "__main__":
    main()
