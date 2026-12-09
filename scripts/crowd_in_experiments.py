"""F49: crowd-in. Carbon-aware shifting changes what gets built, and solar beats storage.

CAISO 2021-2024, net-load-floor model (`crowd_in.caiso_arrays`): observed curtailment
is a free surplus; thermal + imports can be displaced down to the year's demonstrated
floor (1st percentile; 0.5% and 2% as sensitivity). A new data-centre fleet
(P = 0.1 / 0.3 / 1 GW, phi = 0.5, cap 1/0.70, 24 h slack) is flat or carbon-aware.
Solar (today's profile scaled by k) is built by free entry until its marginal output
displaces u* of gas; u* is calibrated so that CAISO's observed solar is exactly at
the margin without the fleet (u*_cal), and swept over 0.6-0.9.

Part A (closed form, continuous root): short-run (solar fixed) vs long-run (solar
re-optimised) saving, crowd-in, identity LR >= SR + u* dSOL.
Part B (LP): joint free entry of solar and 4 h storage (eta 0.85, N* in {20, 40}),
so F40's crowd-out and the crowd-in are measured in one model.
Checks: closed form = LP; root = fine-grid argmin; LR - SR re-derived by integrating
the marginal useful fraction of solar.

Outputs: results/crowd_in_{solar,joint,checks}.csv, paper/sigmetrics/fig_crowd_in.pdf.
`--plot-only` redraws from the CSVs; `--no-joint` skips part B.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import crowd_in as ci
from carbonshift.curtailment import caiso_hourly

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
PHI, CAP, M_GAS = 0.5, 1 / 0.70, 490.0
YEARS = (2021, 2022, 2023, 2024)
FLEETS = (100.0, 300.0, 1000.0)
U_SWEEP = (0.6, 0.7, 0.8, 0.9)
FLOORS = (0.005, 0.01, 0.02)
N_STARS = (20.0, 40.0)


def solar_rows():
    rows, checks = [], []
    for y in YEARS:
        df = caiso_hourly(y)
        for q in FLOORS:
            S, G, sol = ci.caiso_arrays(df, q)
            SOL = sol.sum()
            u_cal = ci.marginal_useful(S, G, sol, 0.0, PHI, CAP, 0.0, False)
            us = [("cal", u_cal)] + [(f"{u:.1f}", u) for u in U_SWEEP if u < u_cal]
            for P in FLEETS:
                flex_mwh = 24 * PHI * P * len(S)
                for tag, u in us:
                    kf = ci.k_star_root(S, G, sol, P, PHI, CAP, u, False, tol=1e-6)
                    ks = ci.k_star_root(S, G, sol, P, PHI, CAP, u, True, tol=1e-6)
                    gf = ci.gas_closed(S, G, kf * sol, P, PHI, CAP, False)
                    gs_f = ci.gas_closed(S, G, kf * sol, P, PHI, CAP, True)
                    gs_s = ci.gas_closed(S, G, ks * sol, P, PHI, CAP, True)
                    sr, lr = gf - gs_f, gf - gs_s
                    dsol = (ks - kf) * SOL
                    rows.append(dict(year=y, floor_q=q, fleet_mw=P, u_tag=tag, u_star=u, k_flat=kf, k_shift=ks,
                                     crowd_in_avg_mw=dsol / (len(S) * 24), crowd_in_mwh=dsol,
                                     crowd_in_per_flex=dsol / flex_mwh,
                                     sr_g_per_flex_kwh=M_GAS * sr / flex_mwh, lr_g_per_flex_kwh=M_GAS * lr / flex_mwh,
                                     additionality=lr / sr if sr else np.nan,
                                     identity_gap_share=(lr - sr - u * dsol) / sr if sr else np.nan,
                                     sr_kt=M_GAS * sr / 1e6, lr_kt=M_GAS * lr / 1e6))
                    if q == 0.01 and tag == "cal":
                        # check 1: LR - SR by integrating the marginal useful fraction from k_f to k_s
                        kk = np.linspace(kf, ks, 41)
                        nu = np.array([ci.marginal_useful(S, G, sol, P, PHI, CAP, k, True, dk=1e-5) for k in kk])
                        integ = np.trapezoid(nu, kk) * SOL
                        # check 2: fine-grid argmin of W(k)
                        grid = np.linspace(max(0, kf - 0.02), ks + 0.02, 801)
                        cf = ci.gas_curve(S, G, sol, P, PHI, CAP, grid, False)
                        cs = ci.gas_curve(S, G, sol, P, PHI, CAP, grid, True)
                        r = ci.long_run(grid, cf, cs, SOL, u)
                        checks.append(dict(year=y, fleet_mw=P, lr_minus_sr=lr - sr, integral=integ,
                                           rel_err_integral=(integ - (lr - sr)) / (lr - sr),
                                           k_flat_root=kf, k_flat_grid=r.k_flat, k_shift_root=ks, k_shift_grid=r.k_shift,
                                           lr_grid=r.long_run, lr_root=lr))
        print(y, "done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(checks)


def lp_check():
    rows = []
    for y in (2022, 2024):
        S, G, sol = ci.caiso_arrays(caiso_hourly(y), 0.01)
        for k in (0.0, 0.1):
            for sh in (False, True):
                a = ci.gas_closed(S, G, k * sol, 1000.0, PHI, CAP, sh)
                b = ci.gas_lp(S, G, k * sol, 1000.0, PHI, CAP, shifted=sh)
                rows.append(dict(year=y, k=k, shifted=sh, closed=a, lp=b, rel=(a - b) / abs(b)))
    return pd.DataFrame(rows)


def joint_rows(workers=4):
    rows = []
    for y in (2022, 2024):
        S, G, sol = ci.caiso_arrays(caiso_hourly(y), 0.01)
        SOL = sol.sum()
        u = ci.marginal_useful(S, G, sol, 0.0, PHI, CAP, 0.0, False)
        P = 1000.0
        ks = np.round(np.arange(0.0, 0.4001, 0.01), 4)
        ebs = np.arange(0.0, 24001.0, 2000.0)
        gf = ci.joint_surface(S, G, sol, P, PHI, CAP, ks, ebs, shifted=False, workers=workers)
        gs = ci.joint_surface(S, G, sol, P, PHI, CAP, ks, ebs, shifted=True, workers=workers)
        flex_mwh = 24 * PHI * P * len(S)
        for n in N_STARS:
            for mode in ("joint", "storage_only", "solar_only"):
                if mode == "storage_only":  # F40 in this model: solar fixed at its no-fleet margin (k = 0)
                    r = ci.joint_long_run(ks[:1], ebs, gf[:1], gs[:1], SOL, u, n)
                elif mode == "solar_only":
                    r = ci.joint_long_run(ks, ebs[:1], gf[:, :1], gs[:, :1], SOL, u, n)
                else:
                    r = ci.joint_long_run(ks, ebs, gf, gs, SOL, u, n)
                rows.append(dict(year=y, fleet_mw=P, u_star=u, n_star=n, mode=mode, k_flat=r.k_flat, k_shift=r.k_shift,
                                 e_flat=r.e_flat, e_shift=r.e_shift, sr_g=M_GAS * r.short_run / flex_mwh,
                                 lr_g=M_GAS * r.long_run / flex_mwh, lr_over_sr=r.long_run / r.short_run,
                                 solar_term_g=M_GAS * r.solar_term / flex_mwh, storage_term_g=M_GAS * r.storage_term / flex_mwh,
                                 identity_gap_g=M_GAS * r.identity_gap / flex_mwh,
                                 edge=bool(max(r.k_flat, r.k_shift) >= ks[-1] or max(r.e_flat, r.e_shift) >= ebs[-1])))
        print(y, "joint done", flush=True)
    return pd.DataFrame(rows)


def plot(sol):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = sol[(sol.floor_q == 0.01)]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for P, mk in zip(FLEETS, ("o", "s", "^")):
        c = d[(d.fleet_mw == P) & (d.u_tag == "cal")]
        ax[0].plot(c.year, c.sr_g_per_flex_kwh, marker=mk, ls="--", color="0.55", label=f"short run, {P/1000:g} GW")
        ax[0].plot(c.year, c.lr_g_per_flex_kwh, marker=mk, ls="-", color="C0", label=f"long run, {P/1000:g} GW")
    ax[0].set_ylabel("g CO$_2$ per flexible kWh")
    ax[0].set_xticks(list(YEARS))
    ax[0].set_title("(a) solar re-optimised ($u^*$ calibrated)", fontsize=8)
    ax[0].legend(fontsize=5.5, ncol=1, frameon=False)
    c = d[d.fleet_mw == 1000.0]
    for tag, col in zip(["cal", "0.9", "0.8", "0.7", "0.6"], ["C0", "C1", "C2", "C3", "C4"]):
        e = c[c.u_tag == tag]
        if len(e):
            ax[1].plot(e.year, e.additionality, marker="o", color=col, label=("$u^*$ cal" if tag == "cal" else f"$u^*$ = {tag}"))
    ax[1].axhline(1, color="k", lw=0.6)
    ax[1].axhline(0.5, color="0.5", lw=0.6, ls=":")
    ax[1].text(2021.05, 0.6, "F40 (storage only) ~0.5", fontsize=6, color="0.4")
    ax[1].set_yscale("log")
    ax[1].set_ylabel("long run / short run")
    ax[1].set_xticks(list(YEARS))
    ax[1].set_title("(b) 1 GW fleet", fontsize=8)
    ax[1].legend(fontsize=5.5, frameon=False)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    out = ROOT / "paper" / "sigmetrics" / "fig_crowd_in.pdf"
    fig.savefig(out)
    fig.savefig(ROOT / "figures" / "crowd_in.png", dpi=150)
    print("wrote", out)


def main():
    if "--joint-only" in sys.argv:
        joint_rows().to_csv(OUT / "crowd_in_joint.csv", index=False)
        return
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(OUT / "crowd_in_solar.csv"))
        return
    sol, chk = solar_rows()
    sol.to_csv(OUT / "crowd_in_solar.csv", index=False)
    lp = lp_check()
    chk = pd.concat([chk.assign(kind="root_grid_integral"), lp.assign(kind="closed_vs_lp")], ignore_index=True)
    chk.to_csv(OUT / "crowd_in_checks.csv", index=False)
    plot(sol)
    if "--no-joint" not in sys.argv:
        joint_rows().to_csv(OUT / "crowd_in_joint.csv", index=False)


if __name__ == "__main__":
    main()
