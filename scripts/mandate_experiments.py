"""F59: the target eats the saving. Under a binding clean-energy target, shifting saves money, not carbon.

CAISO 2021-2024, the F49 net-load-floor model (`crowd_in.caiso_arrays`, floor = 1st percentile).
A data-centre fleet (P = 0.1 / 0.3 / 1 GW, phi = 0.5, cap 1/0.70, 24 h slack) is flat or
carbon-aware. Solar (today's profile x (1 + k)) is built to a target: the flat world's gas at
the mandated build k_m (k_m = 0: today's solar; 0.25 / 0.5 / 1.0: a future with more solar
mandated). An RPS share and an emissions target are the same constraint in this model.

Part A (target regime): short-run saving SR (solar fixed), long-run LR (solar re-planned to
the same target), solar crowded out dSOL, nu_bar = SR / dSOL, and the procurement dividend per
claimed tonne at LCOE 30 / 50 / 80 $/MWh.
Part B (regime map): merchant entry at u* = f x u*_cal (f = 0.85..1.15) on top of the k_m = 0
target; LR/SR as a function of f (F49's multiplier where merchant binds, 0 where the target binds).
Checks: (1) SR re-derived as the integral of the marginal useful share nu_s(k) over the
cancelled build; (2) the whole target calculation re-done with the F32 daily LP (bisection on
LP gas) at four points; (3) LR = 0 to solver tolerance in every target-regime row.

Outputs: results/mandate_{target,regime,checks}.csv, paper/sigmetrics/fig_mandate.pdf,
figures/mandate.png. `--plot-only` redraws; `--no-lp` skips check 2.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import crowd_in as ci
from carbonshift import mandate as md
from carbonshift.curtailment import caiso_hourly

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI, CAP, M_GAS = 0.5, 1 / 0.70, 490.0
YEARS = (2021, 2022, 2023, 2024)
FLEETS = (100.0, 300.0, 1000.0)
KMS = (0.0, 0.25, 0.5, 1.0)
LCOES = (30.0, 50.0, 80.0)
FS = np.round(np.linspace(0.85, 1.15, 31), 3)


def target_rows():
    rows, checks = [], []
    for y in YEARS:
        S, G, sol = ci.caiso_arrays(caiso_hourly(y), 0.01)
        for P in FLEETS:
            flex = 24 * PHI * P * len(S)
            for km in KMS:
                r = md.mandate_long_run(S, G, sol, P, PHI, CAP, km)
                row = dict(year=y, fleet_mw=P, k_m=km, k_shift=r.k_shift, regime=f"{r.regime_flat}/{r.regime_shift}",
                           sr_g_per_flex_kwh=M_GAS * r.short_run / flex, lr_g_per_flex_kwh=M_GAS * r.long_run / flex,
                           crowd_out_mwh=r.crowd_out_mwh, crowd_out_per_flex=r.crowd_out_mwh / flex,
                           crowd_out_avg_mw=r.crowd_out_mwh / (24 * len(S)), solar_per_gas=1 / r.nu_bar, nu_bar=r.nu_bar,
                           sr_kt=M_GAS * r.short_run / 1e6)
                for c in LCOES:
                    row[f"dividend_usd_t_lcoe{int(c)}"] = md.dividend_per_tonne(c, r.nu_bar, M_GAS)
                rows.append(row)
                integ, _ = md.crowd_out_integral(S, G, sol, P, PHI, CAP, r.k_shift, km, n=81)
                checks.append(dict(kind="integral", year=y, fleet_mw=P, k_m=km, sr=r.short_run, value=integ,
                                   rel_err=(integ - r.short_run) / r.short_run, lr_over_sr=r.long_run / r.short_run))
        print(y, "target done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(checks)


def regime_rows():
    rows = []
    for y in YEARS:
        S, G, sol = ci.caiso_arrays(caiso_hourly(y), 0.01)
        u_cal = ci.marginal_useful(S, G, sol, 0.0, PHI, CAP, 0.0, False)
        for P in (100.0, 1000.0):
            for f in FS:
                r = md.mandate_long_run(S, G, sol, P, PHI, CAP, 0.0, u_star=f * u_cal)
                rows.append(dict(year=y, fleet_mw=P, f=f, u_star=f * u_cal, u_cal=u_cal, k_flat=r.k_flat, k_shift=r.k_shift,
                                 regime=f"{r.regime_flat}/{r.regime_shift}", sr=r.short_run, lr=r.long_run,
                                 lr_over_sr=r.additionality))
        print(y, "regime done", flush=True)
    return pd.DataFrame(rows)


def lp_rows():
    rows = []
    for y, P, km in ((2022, 1000.0, 0.0), (2022, 1000.0, 0.5), (2024, 1000.0, 0.5), (2024, 300.0, 1.0)):
        S, G, sol = ci.caiso_arrays(caiso_hourly(y), 0.01)
        gf = lambda k: ci.gas_lp(S, G, k * sol, P, PHI, CAP, shifted=False)  # noqa: E731
        gs = lambda k: ci.gas_lp(S, G, k * sol, P, PHI, CAP, shifted=True)  # noqa: E731
        gamma = gf(km)
        kt = md.target_k(S, G, sol, P, PHI, CAP, gamma, True, k_lo=km - 0.5, k_hi=km, tol=1e-5, gas=gs)
        sr, lr = gamma - gs(km), gamma - gs(kt)
        r = md.mandate_long_run(S, G, sol, P, PHI, CAP, km)
        rows.append(dict(kind="lp", year=y, fleet_mw=P, k_m=km, sr=r.short_run, value=sr,
                         rel_err=(sr - r.short_run) / r.short_run, k_shift_closed=r.k_shift, k_shift_lp=kt,
                         lr_over_sr=lr / sr))
        print("lp", y, P, km, flush=True)
    return pd.DataFrame(rows)


def plot(tg, rg):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for y, col in zip(YEARS, ("C0", "C1", "C2", "C3")):
        e = rg[(rg.year == y) & (rg.fleet_mw == 1000.0)]
        ax[0].plot(e.f, e.lr_over_sr, color=col, marker=".", ms=3, label=str(y))
    ax[0].axhline(1, color="k", lw=0.6)
    ax[0].axvline(1, color="0.6", lw=0.6, ls=":")
    ax[0].set_xlabel("solar cost / today's break-even ($u^*/u^*_{cal}$)")
    ax[0].set_ylabel("long run / short run")
    ax[0].set_title("(a) 1 GW fleet, today's solar mandated", fontsize=8)
    ax[0].text(0.86, 16, "merchant panel\n(F49 crowd-in)", fontsize=6)
    ax[0].text(1.07, 6, "mandated panel:\nsaving = 0", fontsize=6)
    ax[0].legend(fontsize=6, frameon=False)
    d = tg[tg.fleet_mw == 1000.0]
    for y, col in zip(YEARS, ("C0", "C1", "C2", "C3")):
        e = d[d.year == y]
        ax[1].plot(e.k_m, e.dividend_usd_t_lcoe50, color=col, marker="o", ms=3, label=str(y))
    ax[1].set_xlabel("mandated extra solar $k_m$ (x today's)")
    ax[1].set_ylabel("$ saved per claimed t")
    ax[1].set_title("(b) target binding: LR = 0, LCOE \\$50/MWh", fontsize=8)
    ax[1].legend(fontsize=6, frameon=False)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    out = ROOT / "paper" / "sigmetrics" / "fig_mandate.pdf"
    fig.savefig(out)
    fig.savefig(ROOT / "figures" / "mandate.png", dpi=150)
    print("wrote", out)


def main():
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(OUT / "mandate_target.csv"), pd.read_csv(OUT / "mandate_regime.csv"))
        return
    tg, chk = target_rows()
    tg.to_csv(OUT / "mandate_target.csv", index=False)
    rg = regime_rows()
    rg.to_csv(OUT / "mandate_regime.csv", index=False)
    if "--no-lp" not in sys.argv:
        chk = pd.concat([chk, lp_rows()], ignore_index=True)
    chk.to_csv(OUT / "mandate_checks.csv", index=False)
    plot(tg, rg)


if __name__ == "__main__":
    main()
