"""F71: daylight saving time is the grid's own carbon-aware shifting experiment.

(A) Every US balancing authority with reported demand (EIA-930 via PUDL, 2022-24), six DST
    transitions: clock-bound share kappa (projection on the one-hour template) and a second,
    independent estimate (the sub-hour lag that best aligns the after- and before-profiles),
    with Arizona (AZPS, SRP, TEPC; no DST) and placebo Sundays as falsification tests.
(B) What answers a re-timed MWh: pooled IV response shares of every source in the large DST
    BAs (cluster bootstrap over BAs), against the co-movement (F70 intraday band) shares of
    the same BAs: the regression margin every marginal signal is built on.
(C) Scale and detectability: energy re-timed per day; the average signal's claimed emission
    effect of that re-timing; the measured daily emission change against its placebo spread.
(D) Robustness: other placebo weeks and a shorter window.

Outputs: results/dst_*.csv, paper/sigmetrics/fig_dst.pdf, figures/dst.png.
Run: python scripts/dst_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import dst
from carbonshift import horizon as hz
from carbonshift import timescale as ts

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG = ROOT / "paper" / "sigmetrics" / "fig_dst.pdf"
FOS = ["coal", "gas", "oil"]
# US data centres: 176 TWh in 2023 (Shehabi et al., LBNL 2024) -> 20.1 GW mean; movable share 0.13 (F67).
US_DC_GW, PHI = 176e3 / 8760, 0.13


def em_kg(d: pd.DataFrame) -> float:
    return float(sum(ts.EF[f] * d[f].sum() for f in ts.FUELS))   # MWh x g/kWh = kg


def per_ba(E_by_ba, cleaned) -> pd.DataFrame:
    rows = []
    for ba, E in E_by_ba.items():
        c = cleaned[ba]
        k = [dst.kappa(e["d"], e["T"]) for e in E]
        sgn = [1 if e["season"] == "spring" else -1 for e in E]
        lag = [s * dst.clock_lag(e["before"]["demand"].to_numpy(), (e["before"]["demand"] + e["d"]["demand"]).to_numpy())
               for e, s in zip(E, sgn)]
        kp = [dst.kappa(p["d"], p["T"]) for e in E for p in e["placebos"]]
        sh = dst.shares([e["d"] for e in E], [e["T"] for e in E])
        co = ts.shares(ts.bands(c)["intraday"])
        day_kg = float(sum(ts.EF[f] * c[f].clip(lower=0) for f in ts.FUELS).mean() * 24)
        dE = np.mean([em_kg(e["d"]) for e in E])
        plE = [np.mean([em_kg(e["placebos"][j]["d"]) for e in E]) for j in range(len(E[0]["placebos"]))]
        claim = np.mean([dst.avg_intensity(e["before"]) @ (np.mean(k) * e["T"]) for e in E])
        moved = np.mean([0.5 * abs(np.mean(k)) * np.abs(e["T"]).sum() for e in E])
        a = (sum(ts.EF[f] * c[f].clip(lower=0) for f in ts.FUELS) / c[ts.FUELS].clip(lower=0).sum(axis=1)).to_numpy()
        a = a[: len(a) // 24 * 24].reshape(-1, 24)
        a = a[np.isfinite(a).all(axis=1)].ravel()
        draw = hz.waterfill_draw(a, phi=0.5, cap=1.2)
        wf_per_moved = hz.saving(a, draw) * 24 / float(np.mean(0.5 * np.abs(draw - 1).reshape(-1, 24).sum(axis=1)))
        rows.append(dict(
            ba=ba, interconnection=ts.interconnection(ba), dst=ba not in dst.NO_DST, n_events=len(E),
            mean_demand_mw=float(c.demand.mean()), kappa=float(np.mean(k)), kappa_lag=float(np.mean(lag)),
            kappa_placebo_sd=float(np.std(kp)),
            fossil_iv=float(sh["iv"][FOS].sum()), hydro_iv=float(sh["iv"]["hydro"]),
            imports_iv=float(sh["iv"]["imports"]), vre_nuc_iv=float(sh["iv"][["solar", "wind", "nuclear"]].sum()),
            fossil_comove=float(co[FOS].sum()), hydro_comove=float(co["hydro"]),
            fossil_avg_share=float(c[FOS].clip(lower=0).sum().sum() / c[ts.FUELS].clip(lower=0).sum().sum()),
            moved_mwh_day=float(moved), claimed_g_per_moved_kwh=float(claim / moved),
            waterfill_g_per_moved_kwh=float(wf_per_moved), claimed_pct=100 * claim / day_kg,
            measured_pct=100 * dE / day_kg, placebo_sd_pct=100 * float(np.std(plE)) / day_kg))
    return pd.DataFrame(rows).sort_values("mean_demand_mw", ascending=False)


def comove_pooled(cleaned, bas) -> pd.Series:
    num = {s: 0.0 for s in ts.SOURCES}
    den = 0.0
    for b in bas:
        x = ts.bands(cleaned[b])["intraday"][["demand"] + ts.SOURCES].dropna()
        dd = x["demand"] - x["demand"].mean()
        den += float(dd @ dd)
        for s in ts.SOURCES:
            num[s] += float((x[s] - x[s].mean()) @ dd)
    return pd.Series({s: num[s] / den for s in ts.SOURCES})


def figure(r: pd.DataFrame, big: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    d = r[r.mean_demand_mw > 1500]
    for flag, col, lab in ((True, "#2a6f97", "observes DST"), (False, "#c0392b", "Arizona (no DST)")):
        s = d[d.dst == flag]
        ax[0].scatter(s.kappa, s.kappa_lag, s=12 + 60 * np.sqrt(s.mean_demand_mw / d.mean_demand_mw.max()),
                      c=col, label=lab, alpha=0.8)
    ax[0].plot([-0.3, 1.4], [-0.3, 1.4], color="0.6", lw=0.8)
    ax[0].set_xlabel(r"clock-bound share $\kappa$ (projection)")
    ax[0].set_ylabel("clock lag (h, alignment)")
    ax[0].legend(fontsize=7, frameon=False)
    x = np.arange(len(big))
    ax[1].bar(x - 0.2, big.fossil_comove, 0.4, color="#7f7f7f", label="co-movement (regression)")
    ax[1].bar(x + 0.2, big.fossil_iv, 0.4, color="#2a6f97", label="DST (natural experiment)")
    ax[1].set_xticks(x, big.ba, rotation=90, fontsize=6)
    ax[1].set_ylabel("fossil share of the response")
    ax[1].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG)
    fig.savefig(ROOT / "figures" / "dst.png", dpi=150)


def main() -> None:
    df = ts.load()
    E_by_ba = dst.ba_events(df)
    cleaned = {}
    for ba, g in df.groupby("ba"):
        if ba in E_by_ba:
            cleaned[ba] = ts.clean(g.set_index("utc").drop(columns="ba"))
    r = per_ba(E_by_ba, cleaned)
    r.to_csv(RESULTS / "dst_per_ba.csv", index=False)

    big = r[(r.mean_demand_mw > 5000) & r.dst & (r.n_events >= 3)].copy()
    bas = list(big.ba)
    iv = dst.pooled(E_by_ba, bas)["iv"]
    bs = dst.bootstrap_pooled(E_by_ba, bas, n=1000)
    co = comove_pooled(cleaned, bas)
    fos_gap_bs = bs[FOS].sum(axis=1)
    pooled_tab = pd.DataFrame({"iv": iv, "iv_lo": bs.quantile(0.05), "iv_hi": bs.quantile(0.95), "comove": co})
    pooled_tab.loc["fossil"] = [iv[FOS].sum(), fos_gap_bs.quantile(0.05), fos_gap_bs.quantile(0.95), co[FOS].sum()]
    pooled_tab.to_csv(RESULTS / "dst_pooled_shares.csv")

    # (D) robustness of kappa and pooled fossil share
    rob = []
    for weeks, window in (((2, 3, 4), 7), ((3, 4, 5), 7), ((2, 3, 4), 5), ((2, 4, 6), 7)):
        Eb = dst.ba_events(df[df.ba.isin(bas + sorted(dst.NO_DST))], placebo_weeks=weeks, window=window)
        kb = [np.mean([dst.kappa(e["d"], e["T"]) for e in Eb[b]]) for b in bas if b in Eb]
        ka = [np.mean([dst.kappa(e["d"], e["T"]) for e in Eb[b]]) for b in dst.NO_DST if b in Eb]
        ivw = dst.pooled(Eb, [b for b in bas if b in Eb])["iv"]
        rob.append(dict(placebo_weeks=str(weeks), window=window, kappa_median_big=float(np.median(kb)),
                        kappa_arizona_mean=float(np.mean(ka)) if ka else np.nan,
                        fossil_iv=float(ivw[FOS].sum()), hydro_iv=float(ivw["hydro"]),
                        vre_nuc_iv=float(ivw[["solar", "wind", "nuclear"]].sum())))
    rob = pd.DataFrame(rob)
    rob.to_csv(RESULTS / "dst_robustness.csv", index=False)

    dstall = r[r.dst]
    az = r[~r.dst]
    moved = float(dstall.moved_mwh_day.sum()) / 1e3
    dc_bound = US_DC_GW * PHI * 24
    summ = {
        "n_bas": len(r), "n_big": len(big),
        "kappa_median_big": float(big.kappa.median()), "kappa_lag_median_big": float(big.kappa_lag.median()),
        "kappa_iqr_big": f"{big.kappa.quantile(0.25):.2f}-{big.kappa.quantile(0.75):.2f}",
        "kappa_kappa_lag_spearman_all": float(r[r.mean_demand_mw > 1500][["kappa", "kappa_lag"]].corr("spearman").iloc[0, 1]),
        "kappa_placebo_sd_median_big": float(big.kappa_placebo_sd.median()),
        "kappa_arizona": "; ".join(f"{b}={k:.2f} (lag {l:.2f}, n={n})" for b, k, l, n in zip(az.ba, az.kappa, az.kappa_lag, az.n_events)),
        "pooled_fossil_iv": float(iv[FOS].sum()), "pooled_fossil_iv_90ci": f"{fos_gap_bs.quantile(0.05):.2f}-{fos_gap_bs.quantile(0.95):.2f}",
        "pooled_fossil_comove": float(co[FOS].sum()),
        "pooled_hydro_iv": float(iv["hydro"]), "pooled_hydro_comove": float(co["hydro"]),
        "pooled_imports_iv": float(iv["imports"]), "pooled_imports_comove": float(co["imports"]),
        "pooled_vre_nuc_iv": float(iv[["solar", "wind", "nuclear"]].sum()),
        "pooled_vre_nuc_comove": float(co[["solar", "wind", "nuclear"]].sum()),
        "share_big_fossil_iv_below_comove": float((big.fossil_iv < big.fossil_comove).mean()),
        "moved_gwh_day_dst_bas": moved, "us_dc_movable_gwh_day_bound": dc_bound,
        "claimed_abs_g_per_moved_kwh_median_big": float(big.claimed_g_per_moved_kwh.abs().median()),
        "waterfill_g_per_moved_kwh_median_big": float(big.waterfill_g_per_moved_kwh.median()),
        "fossil_avg_share_median_big": float(big.fossil_avg_share.median()),
        "claimed_pct_median_big": float(big.claimed_pct.median()),
        "claimed_abs_pct_max_big": float(big.claimed_pct.abs().max()),
        "placebo_sd_pct_median_big": float(big.placebo_sd_pct.median()),
        "measured_pct_median_big": float(big.measured_pct.median()),
        "detectability_ratio_median": float((big.placebo_sd_pct / big.claimed_pct.abs()).median()),
    }
    pd.Series(summ).to_csv(RESULTS / "dst_summary.csv", header=["value"])
    figure(r, big)
    pd.set_option("display.width", 220)
    print(r.round(3).to_string(index=False))
    print(pooled_tab.round(3).to_string())
    print(rob.round(3).to_string(index=False))
    for k, v in summ.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
