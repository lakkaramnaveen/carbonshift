"""F45: a rate is a subsidy. Does minimising carbon per unit of work (SCI) add emissions?

For every zone (Electricity Maps, 123 zones, 2022) with phi = 0.5, 24 h day windows, and
headroom h in {0.2, 0.42 (Google-real, F12), 1.0}, under four accounting variants
(operational only; + idle power p0 = 0.257, SPECpower 2024 x86 mean, F33; + embodied
CPU-server carbon 2,000 kg/kW over 5 years, F8; both), compare

* shift:  the total-emission-optimal operator (water-fills the flexible half, no filler);
* filler: phi = 0, the SCI-optimal operator that only adds elastic work (no shifting);
* sci:    the SCI-optimal operator with both levers (Dinkelbach threshold rule).

and, on 47 US balancing authorities (EIA-930 2022), the marginal emissions of each
schedule chosen on the average signal.

Independent checks (results/ratemetric_checks.csv): the bisection threshold equals the
closed-form water level and an exhaustive threshold scan (phi = 0), and the Dinkelbach
SCI equals a Charnes-Cooper LP on the first 60 days (phi = 0.5) for 12 zones.

Outputs: results/ratemetric_{zones,bas,summary,checks}.csv, figures/ratemetric.png,
paper/sigmetrics/fig_ratemetric.pdf. `--plot-only` redraws from the CSVs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import ratemetric as rm
from carbonshift.data import load_carbon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI = 0.5
HS = (0.2, 0.42, 1.0)
E_CPU = rm.embodied_g_per_kwh(2000.0, 5.0)  # 45.7 g per kW-capacity-hour
VARIANTS = {"operational": (0.0, 0.0), "idle": (0.257, 0.0), "embodied": (0.0, E_CPU), "full": (0.257, E_CPU)}


def run_zones():
    df = load_carbon(2022)
    rows = []
    for z in df.columns:
        ci = df[z].to_numpy()
        for h in HS:
            for v, (p0, e) in VARIANTS.items():
                r = rm.compare(ci, PHI, h, p0, e)
                f = rm.compare(ci, 0.0, h, p0, e)  # filler only (no flexible work)
                rows.append({
                    "zone": z, "h": h, "variant": v, "cbar": r["cbar"], "lambda": r["lambda"],
                    "shift_dsci": r["shift_dsci_pct"], "shift_dE": r["shift_dE_pct"],
                    "filler_dsci": f["sci_dsci_pct"], "filler_dE": f["sci_dE_pct"], "filler_work": f["work_gain_pct"],
                    "sci_dsci": r["sci_dsci_pct"], "sci_dE": r["sci_dE_pct"], "sci_work": r["work_gain_pct"],
                    "sci_vs_shift_dE": 100.0 * (r["sci_E"] / r["shift_E"] - 1.0),
                    "filled_share": r["filled_share"],
                })
    return pd.DataFrame(rows)


def run_bas():
    from carbonshift.eia930 import signals
    s = signals()
    rows = []
    for ba, d in s.groupby("ba"):
        d = d.sort_values("utc")
        a, m = d["average"].to_numpy(), d["marginal"].to_numpy()
        if np.isnan(m).any() or np.isnan(a).any():
            continue
        for v, (p0, e) in VARIANTS.items():
            r = rm.compare(a, PHI, 0.42, p0, e, mci=m)
            f = rm.compare(a, 0.0, 0.42, p0, e, mci=m)
            rows.append({"ba": ba, "variant": v, "shift_dsci": r["shift_dsci_pct"], "sci_dsci": r["sci_dsci_pct"],
                         "sci_dE": r["sci_dE_pct"], "shift_dmE": r["shift_dmE_pct"], "sci_dmE": r["sci_dmE_pct"],
                         "filler_dmE": f["sci_dmE_pct"], "filler_dE": f["sci_dE_pct"],
                         "sci_vs_shift_dmE": 100.0 * (r["sci_mE"] / r["shift_mE"] - 1.0)})
    return pd.DataFrame(rows)


def checks():
    df = load_carbon(2022)
    zones = list(df.columns[:: max(1, len(df.columns) // 12)])[:12]
    rows = []
    for z in zones:
        ci = df[z].to_numpy()
        for p0, e in VARIANTS.values():
            lam0, _ = rm.sci_optimal(ci, 0.0, 0.42, p0, e)
            short = ci[: 24 * 60]
            lam5, _ = rm.sci_optimal(short, PHI, 0.42, p0, e)
            rows.append({"zone": z, "p0": p0, "e": e, "bisection_phi0": lam0,
                         "closed_form_phi0": rm.threshold_closed_form(ci, 0.42, p0, e),
                         "scan_phi0": rm.sci_bruteforce(ci, 0.42, p0, e),
                         "dinkelbach_60d": lam5, "lp_60d": rm.sci_lp(short, PHI, 0.42, p0, e)})
    c = pd.DataFrame(rows)
    c["max_abs_diff"] = np.max(np.abs(np.c_[c.bisection_phi0 - c.closed_form_phi0, c.bisection_phi0 - c.scan_phi0,
                                            c.dinkelbach_60d - c.lp_60d]), axis=1)
    return c


def summarise(z, b):
    out = []
    for (h, v), g in z.groupby(["h", "variant"]):
        out.append({"set": "zones", "h": h, "variant": v, "n": len(g),
                    "shift_dsci_med": g.shift_dsci.median(), "filler_dsci_med": g.filler_dsci.median(),
                    "sci_dsci_med": g.sci_dsci.median(), "filler_dE_med": g.filler_dE.median(),
                    "filler_dE_min": g.filler_dE.min(), "sci_dE_med": g.sci_dE.median(),
                    "share_sci_raises_E": (g.sci_dE > 0).mean(), "sci_vs_shift_dE_med": g.sci_vs_shift_dE.median(),
                    "share_filler_beats_shift_on_sci": (g.filler_dsci < g.shift_dsci).mean(),
                    "filled_share_med": g.filled_share.median(), "lambda_over_cbar_med": (g["lambda"] / g.cbar).median(),
                    "sci_work_med": g.sci_work.median()})
    for v, g in b.groupby("variant"):
        out.append({"set": "bas_marginal", "h": 0.42, "variant": v, "n": len(g),
                    "shift_dsci_med": g.shift_dsci.median(), "sci_dsci_med": g.sci_dsci.median(),
                    "sci_dE_med": g.sci_dE.median(), "share_sci_raises_E": (g.sci_dmE > 0).mean(),
                    "sci_vs_shift_dE_med": g.sci_vs_shift_dmE.median(), "filler_dE_med": g.filler_dmE.median(),
                    "filler_dE_min": g.filler_dmE.min(), "shift_dmE_med": g.shift_dmE.median(),
                    "sci_dmE_med": g.sci_dmE.median()})
    return pd.DataFrame(out)


def plot(z):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = z[(z.h == 0.42)]
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, v, title in ((axes[0], "operational", "operational SCI"), (axes[1], "full", "SCI with idle power + embodied")):
        d = g[g.variant == v]
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(0, color="0.6", lw=0.8)
        ax.scatter(d.shift_dsci, d.shift_dE, s=10, color="#1f77b4", label="shift (min. emissions)")
        ax.scatter(d.sci_dsci, d.sci_dE, s=10, color="#d62728", label="min. SCI (shift + filler)")
        ax.scatter(d.filler_dsci, d.filler_dE, s=10, color="#ff7f0e", marker="x", label="filler only")
        ax.set_xlabel("change in reported SCI (%)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("change in absolute emissions (%)")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "ratemetric.png", dpi=150)
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_ratemetric.pdf")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(OUT / "ratemetric_zones.csv"))
        sys.exit()
    z = run_zones()
    z.to_csv(OUT / "ratemetric_zones.csv", index=False)
    b = run_bas()
    b.to_csv(OUT / "ratemetric_bas.csv", index=False)
    s = summarise(z, b)
    s.to_csv(OUT / "ratemetric_summary.csv", index=False)
    c = checks()
    c.to_csv(OUT / "ratemetric_checks.csv", index=False)
    plot(z)
    pd.set_option("display.width", 250)
    print(s.round(3).to_string())
    print("max check diff:", c.max_abs_diff.max())
