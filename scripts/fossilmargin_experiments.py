"""F68: under a clean-energy target, the carbon signal is the fossil margin.

(A) US balancing authorities with >= 5% fossil generation, 2022-2024 (EIA-930 hourly net
    generation by fuel, via PUDL; the F66 panel). Signals from the fuel mix (GWP100,
    inventory leakage, the reference factors of F66): average intensity a_t, short-run
    marginal m_t (Siler-Evans margin shares by season x hour) and the target signal
    m^T_t = sum_fossil (F_f - e_bar) beta_f (lemma in carbonshift.fossilmargin).
    Daily water-filling (phi = 0.5, h = 0.2, and uncapped) planned on each signal and scored
    on m (no target: the plan is fixed) and on m^T (binding clean-energy target).
(B) Robustness: e_bar weighted by VRE (main), solar only, wind only, annual fossil average;
    split-half (plan on betas from even weeks, score on betas from odd weeks).
(C) Second derivations: m^T from margin shares vs a direct per-bin regression of
    d(fossil emissions - e_bar fossil MWh) on d(total); covariance identity (F25) vs direct
    scoring; the lemma vs an explicitly re-solved merit-order target model.

Outputs: results/fossilmargin_*.csv, paper/sigmetrics/fig_fossilmargin.pdf.
Run: python scripts/fossilmargin_experiments.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from carbonshift import fossilmargin as fm
from carbonshift import horizon as hz

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
YEARS = (2022, 2023, 2024)
PHI, CAP = 0.5, 1.2
WEIGHTS = ("vre", "solar", "wind", "fossil_avg")


def bas_for(year: int) -> dict[str, pd.DataFrame]:
    df = hz.fuelmix(year)
    out = {}
    for ba in sorted(df.ba.unique()):
        g = hz.ba_hourly(df, ba, year)
        if g is None:
            continue
        tot = g.to_numpy().sum()
        if (g.coal.sum() + g.gas.sum()) / tot < 0.05:
            continue
        out[ba] = g
    return out


def parity_mask(g: pd.DataFrame, parity: int) -> pd.DataFrame:
    x = g.copy()
    week = (x.index.normalize() - x.index[0].normalize()).days // 7
    x.loc[(week % 2) != parity] = np.nan
    return x


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    f = hz.factors(*hz.REFERENCE)
    rows, rob, checks = [], [], []
    for year in YEARS:
        G = bas_for(year)
        for ba, g in G.items():
            tot = g.to_numpy().sum()
            coal, gas = g.coal.sum() / tot, g.gas.sum() / tot
            vre = (g.solar.sum() + g.wind.sum()) / tot
            b = hz.margin_shares(g)
            a = hz.intensity(g, f)
            m = hz.marginal_signal(g, f, b)
            eb = fm.displaced_intensity(g, b, f, "vre")
            mT = fm.target_signal(g, b, f, eb)
            marg = fm.fossil_margin(b, f)
            mu_coal_share = float(np.nanmean(b.coal / b[fm.FOSSIL].sum(axis=1).where(lambda s: s > 0.05)))
            for cap, tag in ((CAP, "h0.2"), (np.inf, "uncapped")):
                d = {k: hz.waterfill_draw(s, PHI, cap) for k, s in (("avg", a), ("marg", m), ("target", mT))}
                r = dict(year=year, ba=ba, cap=tag, coal=coal, gas=gas, vre=vre, e_bar=eb,
                         phi_mean=float(marg.phi.mean()), coal_margin_share=mu_coal_share,
                         m_mean=float(np.mean(m)), mT_std_within=float(np.mean(mT[: len(mT) // 24 * 24].reshape(-1, 24).std(1))),
                         m_std_within=float(np.mean(m[: len(m) // 24 * 24].reshape(-1, 24).std(1))))
                for k, dr in d.items():
                    r[f"{k}_short"] = hz.saving(m, dr)
                    r[f"{k}_target"] = hz.saving(mT, dr)
                    r[f"{k}_claimed"] = hz.saving(a, dr)
                rows.append(r)
            # (B) robustness on e_bar and split-half
            for w in WEIGHTS:
                e2 = fm.displaced_intensity(g, b, f, w)
                t2 = fm.target_signal(g, b, f, e2)
                rob.append(dict(year=year, ba=ba, kind=f"ebar_{w}", e_bar=e2,
                                avg_target=hz.saving(t2, hz.waterfill_draw(a, PHI, CAP)),
                                marg_target=hz.saving(t2, hz.waterfill_draw(m, PHI, CAP)),
                                target_own=hz.saving(t2, hz.waterfill_draw(t2, PHI, CAP))))
            be, bo = hz.margin_shares(parity_mask(g, 0)), hz.margin_shares(parity_mask(g, 1))
            if be.notna().all().all() and bo.notna().all().all() and len(be) == len(bo) == 96:
                m_e, m_o = hz.marginal_signal(g, f, be), hz.marginal_signal(g, f, bo)
                eo = fm.displaced_intensity(g, bo, f, "vre")
                ee = fm.displaced_intensity(g, be, f, "vre")
                tO, tE = fm.target_signal(g, bo, f, eo), fm.target_signal(g, be, f, ee)
                odd = (((g.index.normalize() - g.index[0].normalize()).days // 7) % 2 == 1)[: len(a) // 24 * 24]
                def sv(sig, dr):
                    x = np.asarray(sig)[: len(dr)] * (1 - dr)
                    return float(x[odd].mean())
                rob.append(dict(year=year, ba=ba, kind="split_half", e_bar=eo,
                                avg_target=sv(tO, hz.waterfill_draw(a, PHI, CAP)),
                                marg_target=sv(tO, hz.waterfill_draw(m_e, PHI, CAP)),
                                target_own=sv(tO, hz.waterfill_draw(tE, PHI, CAP)),
                                avg_short=sv(m_o, hz.waterfill_draw(a, PHI, CAP)),
                                marg_short=sv(m_o, hz.waterfill_draw(m_e, PHI, CAP))))
            # (C) second derivations
            direct = fm.target_signal_direct(g, f, eb)
            da = hz.waterfill_draw(a, PHI, CAP)
            checks.append(dict(year=year, ba=ba, mT_lin_vs_direct=float(np.nanmax(np.abs(mT - direct))),
                               cov_vs_direct=abs(hz.saving_cov(mT, da) - hz.saving(mT, da))))
        print(year, len(G), "BAs")

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "fossilmargin_bas.csv", index=False)
    rb = pd.DataFrame(rob)
    rb.to_csv(RESULTS / "fossilmargin_robustness.csv", index=False)
    ck = pd.DataFrame(checks)

    # structural check of the lemma on synthetic merit-order grids
    rng = np.random.default_rng(68)
    sc = []
    for i in range(200):
        T = 24 * 14
        h = np.arange(T) % 24
        load = 1 + 0.3 * np.sin(2 * np.pi * (h - rng.uniform(8, 18)) / 24) + 0.08 * rng.standard_normal(T)
        prof = np.clip(np.sin(np.pi * (h - 6) / 12), 0, None) * rng.uniform(0.6, 1.4, T // 24).repeat(24)
        dL = rng.standard_normal(T)
        dL -= dL.mean()
        out = fm.structural_check(load, prof, rng.uniform(0.10, 0.35), rng.uniform(0.3, 1.0), dL, eps=1e-6)
        if out["k"] < 49.0:  # feasible target (a daytime-only resource cannot reach every share)
            sc.append(out)
    sc = pd.DataFrame(sc)
    sc["abs_err_rel"] = (sc.exact - sc.lemma).abs() / sc.exact.abs().clip(lower=1e-9)
    sc.to_csv(RESULTS / "fossilmargin_structural.csv", index=False)
    ck.to_csv(RESULTS / "fossilmargin_checks.csv", index=False)

    # summary
    out = []
    for cap, s in res.groupby("cap"):
        for grp, ss in (("all", s), ("coal>=10%", s[s.coal >= 0.10]), ("coal<10%", s[s.coal < 0.10])):
            P = lambda c: ss[c].sum()
            out.append(dict(cap=cap, group=grp, n=len(ss),
                            avg_claimed_median=ss.avg_claimed.median(),
                            avg_short_median=ss.avg_short.median(), avg_target_median=ss.avg_target.median(),
                            avg_target_share_negative=(ss.avg_target < 0).mean(),
                            marg_short_median=ss.marg_short.median(), marg_target_median=ss.marg_target.median(),
                            marg_target_share_negative=(ss.marg_target < 0).mean(),
                            target_own_median=ss.target_target.median(),
                            marg_kept_under_target_pooled=P("marg_target") / P("marg_short"),
                            avg_kept_under_target_pooled=P("avg_target") / P("avg_short"),
                            target_own_over_marg_short_pooled=P("target_target") / P("marg_short"),
                            target_plan_short_over_marg_short_pooled=P("target_short") / P("marg_short"),
                            mT_over_m_within_std_median=(ss.mT_std_within / ss.m_std_within).median()))
    su = pd.DataFrame(out)
    su.to_csv(RESULTS / "fossilmargin_summary.csv", index=False)
    rbs = rb.groupby("kind").agg(n=("ba", "size"), avg_target_median=("avg_target", "median"),
                                 avg_target_share_negative=("avg_target", lambda x: (x < 0).mean()),
                                 marg_target_median=("marg_target", "median"),
                                 marg_target_share_negative=("marg_target", lambda x: (x < 0).mean()),
                                 target_own_median=("target_own", "median"))
    rbs.to_csv(RESULTS / "fossilmargin_robustness_summary.csv")
    print(su.to_string())
    print(rbs.to_string())
    sh = rb[rb.kind == "split_half"]
    if len(sh):
        print("split-half n", len(sh), "marg kept pooled", sh.marg_target.sum() / sh.marg_short.sum(),
              "avg negative", (sh.avg_target < 0).mean(), "target own / marg short", sh.target_own.sum() / sh.marg_short.sum())
    print("checks: max mT lin vs direct", ck.mT_lin_vs_direct.max(), "max cov err", ck.cov_vs_direct.max())
    print("structural: n", len(sc), "median rel err", sc.abs_err_rel.median(), "p95", sc.abs_err_rel.quantile(0.95), "max", sc.abs_err_rel.max(),
          "short-run sign wrong", float((np.sign(sc.short_run) != np.sign(sc.exact)).mean()))
    figure(res)


def figure(res: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = res[res.cap == "h0.2"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7))
    c = np.where(s.coal >= 0.10, "#b2182b", "#2166ac")
    ax[0].axhline(0, color="0.6", lw=0.6)
    ax[0].axline((0, 0), slope=1, color="0.6", lw=0.6, ls=":")
    ax[0].scatter(s.marg_short, s.marg_target, s=9, c=c, alpha=0.75, lw=0)
    ax[0].set_xlabel("saving, no target (g/kWh)")
    ax[0].set_ylabel("saving under target (g/kWh)")
    ax[0].set_title("marginal-signal schedule", fontsize=9)
    ax[1].axhline(0, color="0.6", lw=0.6)
    ax[1].scatter(s.coal, s.avg_target, s=9, c=c, alpha=0.75, lw=0, label="average-signal plan")
    ax[1].scatter(s.coal, s.target_target, s=9, marker="x", c="0.2", alpha=0.6, lw=0.7, label="fossil-margin plan")
    ax[1].set_xlabel("coal share of generation")
    ax[1].set_ylabel("saving under target (g/kWh)")
    ax[1].legend(fontsize=7, frameon=False)
    for a in ax:
        a.tick_params(labelsize=7)
    fig.tight_layout()
    out = ROOT / "paper" / "sigmetrics" / "fig_fossilmargin.pdf"
    fig.savefig(out)
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "fossilmargin.png", dpi=150)


if __name__ == "__main__":
    main()
