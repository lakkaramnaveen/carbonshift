"""Which signal will facilities choose? Accounting decides whether the herd returns (F43).

Setting as F41 (CAISO 2021-24, curtailed energy free, gas margin 490 g/kWh, phi = 0.5,
24 h slack, uncapped). A published menu: the precise average signal, b-bit fixed-band
codes (b = 1..6) and a 1-bit 'curtailed now' flag, each followed with random tie-breaks
(mean-field profiles, F41). Every facility picks one item.

  location-based accounting  facilities are charged the exogenous average signal; the
                             precise item is dominant, so the equilibrium is the herd
  marginal accounting        facilities are charged m 1[L > C]; potential game whose potential is
                             fleet emissions, equilibrium = emission-minimising mixture (LP)

Checks: exploitability of the LP equilibrium; time-averaged replicator dynamics from a uniform
and from a 94%-precise start (2022); the one-facility deviation gain from an all-2-bit fleet.

Outputs: results/signal_game.csv, results/signal_game_summary.csv, results/signal_game_replicator.csv,
figures/signal_game.png, paper/sigmetrics/fig_signal_game.pdf
Run: python scripts/signal_game_experiments.py   (~2 min)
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
from carbonshift import signal_game as G  # noqa: E402
from carbonshift.curtailment import caiso_hourly, coordinated_profile, fleet_emissions, herd_profile  # noqa: E402
from carbonshift.herding import coarse_herd_profile, meanfield_profile  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = [2021, 2022, 2023, 2024]
FLEETS_MW = [100, 250, 500, 1000, 2000, 4000]


def menu(C: np.ndarray, avg: np.ndarray) -> tuple[list[str], np.ndarray]:
    prof = {"precise": herd_profile(avg, PHI, np.inf, SLACK)}
    for b in range(1, 7):
        prof[f"abs{b}"] = coarse_herd_profile(avg, b, PHI, SLACK)
    prof["flag"] = (1 - PHI) + meanfield_profile((C <= 0).astype(float), PHI * np.ones(len(C)), SLACK)
    return list(prof), np.array(list(prof.values()))


def _run(year: int) -> list[dict]:
    C, avg, m = inputs(False, year)
    K, X = menu(C, avg)
    i2, ip = K.index("abs2"), K.index("precise")
    rows = []
    for P_mw in FLEETS_MW:
        base = fleet_emissions(P_mw * np.ones(len(C)), C, m)
        coord = base - fleet_emissions(P_mw * coordinated_profile(C / P_mw, m, PHI, np.inf, SLACK), C, m)
        w, e = G.menu_equilibrium(X, P_mw, C, m)
        e2 = np.eye(len(K))[i2]
        c2 = G.marginal_costs(e2, X, P_mw, C, m)
        # location-based accounting: cost of item k is mean(avg * X_k), independent of the others
        loc = (X * avg).mean(axis=1)
        row = {"year": year, "fleet_mw": P_mw, "coord_saving_t": coord,
               "share_precise_herd": (base - G.fleet_cost(np.eye(len(K))[ip], X, P_mw, C, m)) / coord,
               "share_abs2_only": (base - G.fleet_cost(e2, X, P_mw, C, m)) / coord,
               "share_menu_equilibrium": (base - e) / coord,
               "exploitability_g_per_kwh": G.exploitability(w, X, P_mw, C, m),
               "eq_mean_cost_g_per_kwh": float(w @ G.marginal_costs(w, X, P_mw, C, m)),
               "deviation_gain_abs2_to_precise_g_per_flex_kwh": float((c2[i2] - c2[ip]) / PHI),
               "location_dominant": K[int(np.argmin(loc))]}
        row.update({f"w_{k}": float(v) for k, v in zip(K, w)})
        rows.append(row)
    return rows


def replicator_check() -> pd.DataFrame:
    C, avg, m = inputs(False, 2022)
    K, X = menu(C, avg)
    rows = []
    for P_mw in [100, 1000, 4000]:
        base = fleet_emissions(P_mw * np.ones(len(C)), C, m)
        coord = base - fleet_emissions(P_mw * coordinated_profile(C / P_mw, m, PHI, np.inf, SLACK), C, m)
        _, e = G.menu_equilibrium(X, P_mw, C, m)
        for name, w0 in [("uniform", None), ("94pct_precise", np.r_[0.94, np.full(len(K) - 1, 0.06 / (len(K) - 1))])]:
            wr = G.replicator(X, P_mw, C, m, w0, iters=20000)
            rows.append({"fleet_mw": P_mw, "start": name, "share_replicator": (base - G.fleet_cost(wr, X, P_mw, C, m)) / coord,
                         "share_lp": (base - e) / coord, "w_precise": float(wr[0]),
                         "exploitability_g_per_kwh": G.exploitability(wr, X, P_mw, C, m)})
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame, rep: pd.DataFrame) -> dict:
    s = {}
    big = df[df.fleet_mw >= 500]
    for k in ["share_precise_herd", "share_abs2_only", "share_menu_equilibrium"]:
        s[f"{k}_median_P>=500"] = float(big[k].median())
        s[f"{k}_min_P>=500"] = float(big[k].min())
        s[f"{k}_median_all"] = float(df[k].median())
    s["menu_minus_abs2_median_pp"] = float((df.share_menu_equilibrium - df.share_abs2_only).median() * 100)
    s["w_precise_max"] = float(df.w_precise.max())
    s["w_abs2_plus_abs3_median"] = float((df.w_abs2 + df.w_abs3).median())
    s["exploitability_max_g_per_kwh"] = float(df.exploitability_g_per_kwh.max())
    s["exploitability_max_rel_to_cost"] = float((df.exploitability_g_per_kwh / df.eq_mean_cost_g_per_kwh).max())
    s["deviation_gain_median_g_per_flex_kwh"] = float(df["deviation_gain_abs2_to_precise_g_per_flex_kwh"].median())
    s["deviation_gain_positive_cases"] = int((df["deviation_gain_abs2_to_precise_g_per_flex_kwh"] > 0).sum())
    s["cases"] = len(df)
    s["location_dominant_is_precise_all"] = int((df.location_dominant == "precise").all())
    s["replicator_max_gap_pp"] = float((rep.share_replicator - rep.share_lp).abs().max() * 100)
    s["replicator_max_w_precise"] = float(rep.w_precise.max())
    return s


def figure(df: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    P.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    d = df[df.year == 2022].set_index("fleet_mw")
    items = [("precise", P.ORANGE), ("abs1", P.INK_2), ("abs2", P.BLUE), ("abs3", P.AQUA), ("abs4", P.YELLOW),
             ("abs5", P.MAGENTA), ("abs6", P.GRID), ("flag", P.INK)]
    x = np.arange(len(d))
    bottom = np.zeros(len(d))
    for k, col in items:
        v = d[f"w_{k}"].to_numpy() * 100
        a.bar(x, v, bottom=bottom, color=col, width=0.7, label=k.replace("abs", "") + (" bits" if k.startswith("abs") else ""))
        bottom += v
    a.set_xticks(x)
    a.set_xticklabels([f"{p / 1000:g}" for p in d.index])
    a.set_xlabel("New flexible fleet, mean load (GW)")
    a.set_ylabel("Share of facilities (%)")
    a.set_title("Equilibrium choice, marginal accounting")
    a.legend(fontsize=6, ncol=4, loc="upper center", frameon=False)
    a.set_ylim(0, 128)
    a.set_yticks([0, 20, 40, 60, 80, 100])
    big = df[df.fleet_mw >= 100]
    for k, col, lab in [("share_precise_herd", P.ORANGE, "location-based: everyone precise"),
                        ("share_abs2_only", P.INK_2, "everyone on 2 bits (F41)"),
                        ("share_menu_equilibrium", P.BLUE, "marginal: equilibrium mix")]:
        g = big.groupby("fleet_mw")[k]
        b.plot(g.median().index / 1000, g.median() * 100, color=col, marker="o", ms=3, label=lab)
        b.fill_between(g.min().index / 1000, g.min() * 100, g.max() * 100, color=col, alpha=0.15, lw=0)
    b.axhline(0, color=P.INK_2, lw=0.6)
    b.set_xscale("log")
    b.set_ylim(-250, 110)
    b.set_xlabel("New flexible fleet, mean load (GW)")
    b.set_ylabel("Share of coordinated saving (%)")
    b.set_title("Accounting decides the herd (2021-24)")
    b.legend(fontsize=6.3, loc="lower left")
    fig.tight_layout()
    P.save(fig, "signal_game")
    fig.savefig(ROOT / "paper" / "sigmetrics" / "fig_signal_game.pdf")


def main() -> None:
    for y in YEARS:
        caiso_hourly(y)
    with ProcessPoolExecutor() as ex:
        df = pd.DataFrame([r for rows in ex.map(_run, YEARS) for r in rows])
    df.to_csv(RESULTS / "signal_game.csv", index=False)
    rep = replicator_check()
    rep.to_csv(RESULTS / "signal_game_replicator.csv", index=False)
    s = summarise(df, rep)
    pd.Series(s).to_csv(RESULTS / "signal_game_summary.csv", header=["value"])
    print(df.round(3).to_string())
    print(rep.round(3).to_string())
    for k, v in s.items():
        print(f"{k:50s} {v:.4g}")
    figure(df)


if __name__ == "__main__":
    main()
