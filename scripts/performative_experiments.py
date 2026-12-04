"""F44: Goodhart's law for marginal emission factors (the fleet that follows a signal corrupts its estimate).

CAISO 2021-2024 (data/caiso). Structural truth: fossil + import emissions respond to net
load with the clean net-load MEF of each season x hour bin. A fleet of mean load P
(250 MW .. 4 GW, phi = 0.5, +20% cap, 24 h slack) follows one of four signals; the MEF
provider re-estimates its regression (on demand, the textbook choice, or on net load,
best practice) from the data the fleet produced.

* exact decomposition of the MEF change (endogeneity vs margin moved), `performative.bias_decomposition`;
* independent re-derivation: brute-force least squares with bin dummies on the perturbed data;
* orthogonality audit: within-bin correlation of the signal's hourly change with the clean
  regression residual, the a-priori predictor of which signals corrupt the estimate.

Outputs: results/performative_{grid,summary,checks,audit}.csv and
paper/sigmetrics/fig_performative.pdf, figures/performative.png. `--plot-only` re-plots from the CSVs.
"""

import sys

from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import performative as P

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
YEARS = (2021, 2022, 2023, 2024)
SIZES = (250, 500, 1000, 2000, 4000)


def brute_force_mef(x, e, bins, nbins=96):
    """MEF per bin from a full least-squares fit with one slope and one intercept per bin."""
    dx, de, b = np.diff(x), np.diff(e), bins[1:]
    out = np.full(nbins, np.nan)
    for k in range(nbins):
        s = b == k
        A = np.column_stack([dx[s], np.ones(s.sum())])
        out[k] = np.linalg.lstsq(A, de[s], rcond=None)[0][0]
    return out


def checks():
    rows = []
    for year in (2022, 2024):
        d = P.caiso_grid(year)
        bins = d.bin.to_numpy()
        load, emis = d.load.to_numpy(), d.emis_kg.to_numpy()
        net = load - d.solar.to_numpy() - d.wind.to_numpy()
        m_true = P.mef_bins(net, emis, bins)
        for sig in ("average", "mef_clock"):
            s = {"average": d.average.to_numpy(), "mef_clock": m_true[bins]}[sig]
            shift = P.fleet_draw(s, 2000.0) - 2000.0
            g = m_true[bins] * shift
            for est, x in (("demand", load), ("net_load", net)):
                dec = P.bias_decomposition(x, emis, shift, g, bins)
                bf = brute_force_mef(x + shift, emis + g, bins)
                rows.append({"year": year, "signal": sig, "estimator": est,
                             "max_abs_diff_g": float(np.nanmax(np.abs(dec.m_reest.to_numpy() - bf)))})
    return pd.DataFrame(rows)


def audit():
    """Within-bin correlation of each signal's hourly change with the clean residual."""
    rows = []
    for year in YEARS:
        d = P.caiso_grid(year)
        bins = d.bin.to_numpy()
        b = bins[1:]
        load, emis = d.load.to_numpy(), d.emis_kg.to_numpy()
        net = load - d.solar.to_numpy() - d.wind.to_numpy()
        m_true = P.mef_bins(net, emis, bins)
        sigs = {"average": d.average.to_numpy(), "net_load": net,
                "average_clock": P.clock_of(d.average.to_numpy(), bins), "mef_clock": m_true[bins]}
        for est, x in (("demand", load), ("net_load", net)):
            m = P.mef_bins(x, emis, bins)
            dx, de = P._demean(np.diff(x), b, 96), P._demean(np.diff(emis), b, 96)
            r = de - m[b] * dx
            for name, s in sigs.items():
                ds = P._demean(np.diff(s), b, 96)
                c = [np.corrcoef(ds[b == k], r[b == k])[0, 1] if ds[b == k].std() > 1e-9 else 0.0 for k in range(96)]
                rows.append({"year": year, "estimator": est, "signal": name, "median_abs_corr": float(np.nanmedian(np.abs(c))),
                             "median_corr": float(np.nanmedian(c))})
    return pd.DataFrame(rows)


LABELS = {"average": "real-time average", "net_load": "real-time net load",
          "average_clock": "average, clock", "mef_clock": "MEF, clock"}


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = pd.read_csv(OUT / "performative_summary.csv")
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for est, ls in (("net_load", "-"), ("demand", ":")):
        for sig, col in zip(P.SIGNALS, ("C3", "C1", "C0", "C2")):
            q = s[(s.estimator == est) & (s.signal == sig)]
            ax[0].plot(100 * q.share_of_load, q.mean_abs_mef_change_g, ls, color=col, marker="o", ms=3,
                       label=LABELS[sig] if est == "net_load" else None)
    ax[0].set_xlabel("fleet, % of CAISO mean load")
    ax[0].set_ylabel("re-estimated MEF change, g/kWh")
    ax[0].legend(fontsize=7, frameon=False)
    ax[0].set_title("solid: net-load MEF; dotted: demand MEF", fontsize=8)
    q = s[(s.estimator == "net_load") & (s.signal == "average")]
    ax[1].plot(100 * q.share_of_load, q.true_saving_pct, "-o", color="k", ms=3, label="true")
    ax[1].plot(100 * q.share_of_load, q.claimed_post_pct, "-o", color="C3", ms=3, label="re-estimated MEF")
    ax[1].axhline(0, color="grey", lw=0.5)
    ax[1].set_xlabel("fleet, % of CAISO mean load")
    ax[1].set_ylabel("marginal saving, %")
    ax[1].set_title("fleet on the real-time average signal", fontsize=8)
    ax[1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    dst = ROOT / "paper" / "sigmetrics" / "fig_performative.pdf"
    fig.savefig(dst)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "performative.png", dpi=150)
    print("wrote", dst.relative_to(ROOT))


def main():
    if "--plot-only" in sys.argv:
        plot()
        return
    OUT.mkdir(exist_ok=True)
    grid = pd.DataFrame([P.experiment(y, s, sig, est) for y in YEARS for est in P.ESTIMATORS
                         for s in SIZES for sig in P.SIGNALS])
    grid["err_pre_pp"] = grid.claimed_pre_pct - grid.true_saving_pct
    grid["err_post_pp"] = grid.claimed_post_pct - grid.true_saving_pct
    grid.to_csv(OUT / "performative_grid.csv", index=False)
    summ = grid.groupby(["estimator", "signal", "size_mw"], as_index=False)[
        ["share_of_load", "true_saving_pct", "claimed_pre_pct", "claimed_post_pct", "err_pre_pp", "err_post_pp",
         "endogeneity_g", "moved_g", "mean_abs_mef_change_g"]].median()
    summ.to_csv(OUT / "performative_summary.csv", index=False)
    ch = checks()
    ch.to_csv(OUT / "performative_checks.csv", index=False)
    au = audit()
    au.to_csv(OUT / "performative_audit.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print(summ.round(3).to_string())
    print(ch.to_string())
    print(au.groupby(["estimator", "signal"])[["median_abs_corr", "median_corr"]].median().round(3))
    sign_flip = grid[(grid.estimator == "net_load") & (grid.signal == "average")]
    print("average-signal fleet, net-load estimator: post-fleet claim has the wrong sign in",
          int((np.sign(sign_flip.claimed_post_pct) != np.sign(sign_flip.true_saving_pct)).sum()), "of", len(sign_flip))
    plot()


if __name__ == "__main__":
    main()
