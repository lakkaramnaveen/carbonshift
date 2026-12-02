"""F40: the counterfactual battery. Carbon-aware shifting when grid storage investment responds.

CAISO 2021-2024, F24/F32 model (curtailment free, otherwise a 490 g/kWh gas margin).
A new data-centre fleet (P = 0.1 or 1 GW mean, phi = 0.5, cap 1/0.70, 24 h slack) is
flat or carbon-aware. Extra 4 h storage (eta) is built by free entry: until the last MWh
of capacity displaces N* MWh of gas per year (N* in equivalent full cycles per year).

For each (year, P, eta) we trace gas_f(K), gas_s(K) on a coarse grid (to locate K*_f),
then on a fine grid around it, and report short-run (storage fixed) and long-run
(storage re-optimised) savings, the storage crowded out, the envelope identity, and
the long-run embodied carbon of the batteries not built.

Second method: the same with the no-LP greedy model (`crowding.greedy_gas`).
Checks: perfect-substitute curve gives LR = 0; identity LR >= SR - N* dK.

Outputs: results/crowding_{grid,summary}.csv, paper/sigmetrics/fig_crowding.pdf.
`--plot-only` redraws from the CSVs.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import crowding as cr
from carbonshift import storage_competition as sc
from carbonshift.curtailment import caiso_hourly

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI, CAP, M_GAS = 0.5, 1 / 0.70, 490.0
N_STARS = (10, 20, 40, 60)
BATT_EMBODIED_KG_PER_KWH = (54.0, 69.0)  # LFP cells+pack, Peiseler 2024 (as in embodied.py)
BATT_LIFE_Y = 15.0


def run_case(S, G, P, eta, method, workers=4):
    coarse_step = 1000.0 if P >= 1000 else 250.0
    coarse = np.arange(0, 40001, coarse_step)
    gf_c = cr.gas_curve(S, G, P, PHI, CAP, eta, coarse, shifted=False, method=method, workers=workers)
    rows = []
    for n in N_STARS:
        _, k0, _ = cr.free_entry(coarse, gf_c, n)
        step = 250.0 if P >= 1000 else 50.0
        span = 8000.0 if P >= 1000 else 1500.0
        fine = np.arange(max(0.0, k0 - span), k0 + 0.5 * span + 1, step)
        gf = cr.gas_curve(S, G, P, PHI, CAP, eta, fine, shifted=False, method=method, workers=workers)
        gs = cr.gas_curve(S, G, P, PHI, CAP, eta, fine, shifted=True, method=method, workers=workers)
        r = cr.long_run(fine, gf, gs, n)
        edge = r.k_shift <= fine[0] + 1e-9 and fine[0] > 0
        flex_mwh = 24 * PHI * P * len(S)
        emb = [r.crowded_out * 1e3 * e / BATT_LIFE_Y / 1e3 for e in BATT_EMBODIED_KG_PER_KWH]  # t/yr
        rows.append(dict(method=method, fleet_mw=P, eta=eta, n_star=n, k_flat_mwh=r.k_flat, k_shift_mwh=r.k_shift,
                         crowded_out_mwh=r.crowded_out, sr_gas_mwh=r.short_run, lr_gas_mwh=r.long_run,
                         sr_g_per_flex_kwh=M_GAS * r.short_run / flex_mwh, lr_g_per_flex_kwh=M_GAS * r.long_run / flex_mwh,
                         additionality=r.additionality, crowding_share=r.capex_gas_equiv / r.short_run if r.short_run else np.nan,
                         identity_gap_share=r.identity_gap / r.short_run if r.short_run else np.nan,
                         embodied_avoided_t_lo=emb[0], embodied_avoided_t_hi=emb[1],
                         lr_t=M_GAS * r.long_run / 1e3, sr_t=M_GAS * r.short_run / 1e3, window_edge=edge))
        print(rows[-1]["method"], P, eta, n, r.k_flat, r.k_shift, round(r.additionality, 3), flush=True)
    return rows


def main():
    rows = []
    for year in (2021, 2022, 2023, 2024):
        S, G = sc.caiso_days(caiso_hourly(year))
        for P in (100, 1000):
            for eta in (0.85, 1.0):
                for method in ("lp", "greedy"):
                    if method == "greedy" and eta != 0.85:
                        continue
                    for r in run_case(S, G, P, eta, method):
                        rows.append(dict(year=year, **r))
        pd.DataFrame(rows).to_csv(OUT / "crowding_grid.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "crowding_grid.csv", index=False)
    summarise(df)


def summarise(df):
    s = {}
    df = df.copy()
    df["interior"] = (df.k_flat_mwh > 0) & (df.k_flat_mwh < 40000)  # storage built, not at the grid top
    s["cases_no_storage_built"] = int((df.k_flat_mwh == 0).sum())
    s["cases_k_at_grid_top"] = int((df.k_flat_mwh >= 40000).sum())
    df = df[df.interior]
    main_ = df[(df.method == "lp") & (df.eta == 0.85)]
    for P in (100, 1000):
        g = main_[main_.fleet_mw == P]
        s[f"additionality_median_P{P}"] = g.additionality.median()
        s[f"additionality_min_P{P}"] = g.additionality.min()
        s[f"additionality_max_P{P}"] = g.additionality.max()
        s[f"crowding_share_median_P{P}"] = g.crowding_share.median()
        s[f"crowded_out_mwh_per_mw_median_P{P}"] = (g.crowded_out_mwh / P).median()
        s[f"embodied_over_lr_median_P{P}"] = ((g.embodied_avoided_t_lo + g.embodied_avoided_t_hi) / 2 / g.lr_t).median()
    for P in (100, 1000):
        a = main_[main_.fleet_mw == P].set_index(["year", "n_star"]).additionality
        b = df[(df.method == "lp") & (df.eta == 1.0) & (df.fleet_mw == P)].set_index(["year", "n_star"]).additionality
        s[f"additionality_eta1_median_P{P}"] = b.median()
        gr = df[(df.method == "greedy") & (df.fleet_mw == P)].set_index(["year", "n_star"]).additionality
        s[f"greedy_additionality_median_P{P}"] = gr.median()
        s[f"greedy_vs_lp_spearman_P{P}"] = a.rank().corr(gr.reindex(a.index).rank())
    s["identity_gap_share_min"] = df.identity_gap_share.min()
    s["identity_gap_share_median"] = df.identity_gap_share.median()
    s["cases_at_window_edge"] = int(df.window_edge.sum())
    ser = pd.Series(s)
    ser.to_csv(OUT / "crowding_summary.csv", header=["value"])
    print(ser.round(3).to_string())


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = pd.read_csv(OUT / "crowding_grid.csv")
    df = df[(df.k_flat_mwh > 0) & (df.k_flat_mwh < 40000)]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for (P, eta), g in df[df.method == "lp"].groupby(["fleet_mw", "eta"]):
        m = g.groupby("n_star")[["additionality"]].median()
        lo = g.groupby("n_star").additionality.min()
        hi = g.groupby("n_star").additionality.max()
        lab = f"{P/1000:g} GW fleet, $\\eta$={eta:g}"
        ax[0].errorbar(m.index, m.additionality, yerr=[m.additionality - lo, hi - m.additionality], marker="o",
                       capsize=2, ls="-" if eta < 1 else "--", label=lab)
    ax[0].axhline(1, color="grey", lw=0.6, ls=":")
    ax[0].set_xlabel("free-entry threshold $N^*$ (cycles / yr)")
    ax[0].set_ylabel("long-run / short-run saving")
    ax[0].set_ylim(0, 1.3)
    ax[0].legend(fontsize=6, frameon=False)
    g = df[(df.method == "lp") & (df.eta == 0.85) & (df.fleet_mw == 1000)].groupby("n_star")[["sr_t", "lr_t", "embodied_avoided_t_lo", "embodied_avoided_t_hi"]].median()
    x = np.arange(len(g))
    ax[1].bar(x - 0.27, g.sr_t / 1e3, 0.27, label="short run (F32)")
    ax[1].bar(x, g.lr_t / 1e3, 0.27, label="long run, operational")
    ax[1].bar(x + 0.27, (g.embodied_avoided_t_lo + g.embodied_avoided_t_hi) / 2e3, 0.27, label="embodied, batteries not built")
    ax[1].set_xticks(x, [str(n) for n in g.index])
    ax[1].set_xlabel("$N^*$ (cycles / yr), 1 GW fleet")
    ax[1].set_ylabel("kt CO$_2$ / yr (median 2021-24)")
    ax[1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_crowding.pdf")
    fig.savefig(ROOT / "figures" / "crowding.png", dpi=200)


if __name__ == "__main__":
    if "--plot-only" not in sys.argv:
        main()
    else:
        summarise(pd.read_csv(OUT / "crowding_grid.csv"))
    plot()
