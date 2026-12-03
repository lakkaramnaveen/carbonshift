"""Coarse public carbon signals tame the herd (F41).

Setting: F24 (CAISO 2021-24, curtailed renewables free, gas margin 490 g/kWh, a new
fleet of mean load P with half its load flexible, 24 h slack). Every facility is a
price-taker on one public signal derived from CAISO average intensity. Compared:

  precise          the average-intensity signal itself (F24's uncapped herd)
  abs{b}_random    a b-bit code of fixed gram bands (F38), ties broken by each facility's own random key
  abs2_earliest    the 2-bit code with a common deterministic tie-break (serve earliest): coarse but not randomised
  curtflag_random  a 1-bit 'curtailed now' flag with random tie-breaks
  coordinated      the fleet LP that knows the curtailment (F24)

Shares of the coordinated saving are left blank where it is below 1 kt (8 GW: curtailment is used up).
Uncapped herds are scored with the exact mean-field profile (herding.meanfield_profile);
a sampled check with finite fleets (N = 10, 50, 200 facilities) confirms it. A +20% cap check
(N = 20 sampled facilities) shows what the code costs a fleet that is already capped.

Outputs: results/herding_fleet.csv, results/herding_summary.csv, results/herding_sampled.csv,
figures/herding.png, paper/sigmetrics/fig_herding.pdf
Run: python scripts/herding_experiments.py   (~3 min)
"""

from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from curtailment_experiments import PHI, SLACK, inputs  # noqa: E402

from carbonshift import plotting as P  # noqa: E402
from carbonshift.curtailment import caiso_hourly, coordinated_profile, fleet_emissions, herd_profile  # noqa: E402
from carbonshift.herding import meanfield_profile, sampled_profile  # noqa: E402
from carbonshift.ordinal import code_absolute, tiebroken  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FLEETS_MW = [10, 100, 250, 500, 1000, 2000, 4000, 8000]
BITS = [1, 2, 3, 4, 5, 6]
YEARS = [2021, 2022, 2023, 2024]


def profiles(C: np.ndarray, avg: np.ndarray) -> dict[str, np.ndarray]:
    a = PHI * np.ones(len(avg))
    base = 1.0 - PHI
    out = {"precise": herd_profile(avg, PHI, np.inf, SLACK)}
    for b in BITS:
        out[f"abs{b}_random"] = base + meanfield_profile(code_absolute(avg, b), a, SLACK)
    out["abs2_earliest"] = herd_profile(tiebroken(code_absolute(avg, 2), "earliest"), PHI, np.inf, SLACK)
    out["curtflag_random"] = base + meanfield_profile((C <= 0).astype(float), a, SLACK)
    return out


def _run(args):
    year, tv = args
    C, avg, m = inputs(tv, year)
    prof = profiles(C, avg)
    rows = []
    for P_mw in FLEETS_MW:
        base_t = fleet_emissions(P_mw * np.ones(len(C)), C, m)
        co = coordinated_profile(C / P_mw, m, PHI, np.inf, SLACK)
        coord = base_t - fleet_emissions(P_mw * co, C, m)
        for k, x in prof.items():
            sav = base_t - fleet_emissions(P_mw * x, C, m)
            rows.append({"year": year, "marginal": "eia930_hourly" if tv else "gas_constant", "fleet_mw": P_mw, "strategy": k,
                         "saving_t": sav, "coord_saving_t": coord, "share_of_coord": sav / coord if coord > 1000 else np.nan,
                         "peak_pu": float(x.max()), "p99_pu": float(np.quantile(x, 0.99))})
    return rows


def sampled_check() -> pd.DataFrame:
    C, avg, m = inputs(False, 2022)
    lev = code_absolute(avg, 2)
    mf = (1 - PHI) + meanfield_profile(lev, PHI * np.ones(len(avg)), SLACK)
    rows = []
    for n in [10, 50, 200]:
        s = sampled_profile(lev, PHI, np.inf, SLACK, n)
        for P_mw in [100, 1000, 4000]:
            base_t = fleet_emissions(P_mw * np.ones(len(C)), C, m)
            rows.append({"check": "uncapped_meanfield", "n_facilities": n, "fleet_mw": P_mw,
                         "mean_abs_profile_diff": float(np.abs(s - mf).mean()),
                         "saving_sampled_t": base_t - fleet_emissions(P_mw * s, C, m),
                         "saving_meanfield_t": base_t - fleet_emissions(P_mw * mf, C, m)})
    # +20% cap: precise herd vs 2-bit random code (N = 20), both against the capped coordinated LP
    cap = 1.2
    pre = herd_profile(avg, PHI, cap, SLACK)
    s2 = sampled_profile(lev, PHI, cap, SLACK, 20)
    for P_mw in [100, 1000, 4000]:
        base_t = fleet_emissions(P_mw * np.ones(len(C)), C, m)
        coord = base_t - fleet_emissions(P_mw * coordinated_profile(C / P_mw, m, PHI, cap, SLACK), C, m)
        for k, x in {"precise": pre, "abs2_random": s2}.items():
            rows.append({"check": "cap1.2", "n_facilities": 20 if k != "precise" else 1, "fleet_mw": P_mw, "strategy": k,
                         "saving_sampled_t": base_t - fleet_emissions(P_mw * x, C, m), "coord_saving_t": coord,
                         "share_of_coord": (base_t - fleet_emissions(P_mw * x, C, m)) / coord})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, chk: pd.DataFrame) -> dict:
    s = {}
    g = df[df.marginal == "gas_constant"]
    big = g[g.fleet_mw >= 500]
    for k in ["precise", "abs1_random", "abs2_random", "abs3_random", "abs4_random", "abs2_earliest", "curtflag_random"]:
        x = big[big.strategy == k].share_of_coord
        s[f"share_median_P>=500_{k}"] = float(x.median())
        s[f"share_min_P>=500_{k}"] = float(x.min())
        s[f"raises_emissions_cases_{k}"] = int((g[g.strategy == k].saving_t < 0).sum())
    s["cases_per_strategy"] = int((g.strategy == "precise").sum())
    for y in YEARS:
        for P_mw in [100, 1000, 4000]:
            r = g[(g.year == y) & (g.fleet_mw == P_mw)].set_index("strategy").share_of_coord
            s[f"share_{y}_P{P_mw}_precise"] = float(r["precise"])
            s[f"share_{y}_P{P_mw}_abs2"] = float(r["abs2_random"])
            best = r[[f"abs{b}_random" for b in BITS]]
            s[f"best_bits_{y}_P{P_mw}"] = int(best.idxmax()[3])
    # one fixed code for every fleet size: which b maximises the worst case over years x fleets >= 100 MW
    w = g[g.fleet_mw >= 100]
    worst = {b: float(w[w.strategy == f"abs{b}_random"].share_of_coord.min()) for b in BITS}
    s["robust_bits"] = int(max(worst, key=worst.get))
    for b in BITS:
        s[f"worst_share_P>=100_abs{b}"] = worst[b]
    tv = df[df.marginal == "eia930_hourly"]
    for k in ["precise", "abs2_random"]:
        x = tv[(tv.strategy == k) & (tv.fleet_mw >= 500)].share_of_coord
        s[f"tv_share_median_P>=500_{k}"] = float(x.median())
    p = g[(g.year == 2022) & (g.fleet_mw == 1000)].set_index("strategy")
    s["p99_pu_precise"] = float(p.loc["precise", "p99_pu"])
    s["p99_pu_abs2"] = float(p.loc["abs2_random", "p99_pu"])
    s["peak_pu_precise"] = float(p.loc["precise", "peak_pu"])
    s["peak_pu_abs2"] = float(p.loc["abs2_random", "peak_pu"])
    u = chk[chk.check == "uncapped_meanfield"]
    s["sampled_vs_meanfield_max_rel_gap_N200"] = float(
        ((u.saving_sampled_t - u.saving_meanfield_t).abs() / u.saving_meanfield_t.abs())[u.n_facilities == 200].max())
    c = chk[chk.check == "cap1.2"]
    for k in ["precise", "abs2_random"]:
        s[f"cap1.2_share_min_{k}"] = float(c[c.strategy == k].share_of_coord.min())
    return s


def figure(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    P.setup()
    d = df[(df.marginal == "gas_constant") & (df.year == 2022)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    lines = [("precise", P.ORANGE, "-", "precise signal"), ("abs1_random", P.INK_2, ":", "1 bit"),
             ("abs2_random", P.BLUE, "-", "2 bits"), ("abs3_random", P.BLUE, "--", "3 bits"),
             ("abs5_random", P.INK_2, "-.", "5 bits"), ("abs2_earliest", P.ORANGE, ":", "2 bits, common tie-break")]
    for k, col, ls, lab in lines:
        x = d[d.strategy == k]
        a.plot(x.fleet_mw / 1000, x.share_of_coord * 100, color=col, ls=ls, marker="o", ms=2.5, label=lab)
    a.axhline(0, color=P.INK_2, lw=0.6)
    a.set_xscale("log")
    a.set_ylim(-250, 110)
    a.set_xlabel("New flexible fleet, mean load (GW)")
    a.set_ylabel("Share of coordinated saving (%)")
    a.set_title("Uncapped fleet, CAISO 2022")
    a.legend(fontsize=6.3, loc="lower left")
    g = df[(df.marginal == "gas_constant") & (df.fleet_mw >= 100)]
    bits = BITS
    for y, col in zip(YEARS, [P.INK_2, P.BLUE, P.ORANGE, P.INK]):
        x = g[g.year == y]
        worst = [x[x.strategy == f"abs{bb}_random"].share_of_coord.min() * 100 for bb in bits]
        pre = x[x.strategy == "precise"].share_of_coord.min() * 100
        b.plot(bits, worst, color=col, marker="o", ms=3, label=f"{y}")
        b.scatter([7.2], [max(pre, -250)], color=col, marker="x", s=14)
    b.axhline(0, color=P.INK_2, lw=0.6)
    b.set_xticks(bits + [7.2])
    b.set_xticklabels([str(x) for x in bits] + ["exact"])
    b.set_ylim(-250, 110)
    b.set_xlabel("Bits in the public signal")
    b.set_ylabel("Worst case over 0.1-8 GW (%)")
    b.set_title("Two bits is the robust precision")
    b.legend(fontsize=6.3, loc="lower left")
    fig.tight_layout()
    P.save(fig, "herding")
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_herding.pdf")


def main() -> None:
    for y in YEARS:
        caiso_hourly(y)
    jobs = [(y, False) for y in YEARS] + [(2022, True)]
    with ProcessPoolExecutor() as ex:
        df = pd.DataFrame([r for rows in ex.map(_run, jobs) for r in rows])
    df.to_csv(RESULTS / "herding_fleet.csv", index=False)
    chk = sampled_check()
    chk.to_csv(RESULTS / "herding_sampled.csv", index=False)
    s = summarise(df, chk)
    pd.Series(s).to_csv(RESULTS / "herding_summary.csv", header=["value"])
    pv = df[(df.marginal == "gas_constant")].pivot_table(index=["year", "fleet_mw"], columns="strategy", values="share_of_coord")
    print(pv.round(2).to_string())
    print(chk.round(3).to_string())
    for k, v in s.items():
        print(f"{k:45s} {v:.4g}")
    figure(df)


if __name__ == "__main__":
    main()
