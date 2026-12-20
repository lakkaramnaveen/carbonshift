import numpy as np
import pandas as pd
import pytest

from carbonshift.congestion import curtailment_by_reason, place_vs_time, split_summary
from carbonshift.curtailment import absorbable_daily, coordinated_profile

DAYS = 10
L = 24 * DAYS
HOUR = np.arange(L) % 24
MID = (HOUR >= 10) & (HOUR < 15)
PHI, CAP = 0.5, 1 / 0.7


def test_local_only_curtailment_is_worth_nothing_outside_the_pocket():
    """Reachability lemma: with only local curtailment, the outside fleet saves nothing, flexible or not."""
    r = place_vs_time(np.zeros(L), np.where(MID, 80.0, 0.0), 100.0, PHI, CAP)
    assert r["time"] == pytest.approx(0.0, abs=1e-9)
    assert r["flat_outside"] == pytest.approx(0.0, abs=1e-9)
    assert r["herd_flag_realised"] == pytest.approx(0.0, abs=1e-9)
    assert r["naive_claim"] > 50  # the claim counts the trapped energy
    assert r["place"] > 50


def test_claims_bound_the_realised_saving_and_place_share_zero_is_outside():
    rng = np.random.default_rng(0)
    sys_ = np.where(MID, rng.uniform(0, 40, L), 0.0)
    loc = np.where(MID | (HOUR == 9), rng.uniform(0, 120, L), 0.0)
    r = place_vs_time(sys_, loc, 100.0, PHI, CAP, pocket_share=0.0)
    assert r["naive_claim"] >= r["time"] - 1e-9
    assert r["naive_realised"] <= r["time"] + 1e-6  # the coordinated LP on reachable energy is optimal
    assert r["herd_flag_claim"] >= r["herd_flag_realised"] - 1e-9
    assert r["place"] == pytest.approx(r["flat_outside"], rel=1e-12)
    assert r["place_flex"] == pytest.approx(r["time"], rel=1e-6)
    full = place_vs_time(sys_, loc, 100.0, PHI, CAP, pocket_share=1.0)
    assert full["place_flex"] == pytest.approx(full["naive_claim"], rel=1e-6)


def test_closed_form_bound_matches_lp_on_midday_curtailment():
    C = np.where(MID, 0.3, 0.0)
    m = np.full(L, 490.0)
    prof = coordinated_profile(C, m, PHI, CAP, 24)
    lp_share = np.minimum(prof, C).sum() / prof.sum()
    assert absorbable_daily(C, PHI, CAP) == pytest.approx(lp_share, rel=1e-6)


def test_split_summary_counts_hours_and_drops_unlabelled_months():
    dates = pd.to_datetime(["2023-01-01"] * 3 + ["2023-02-01"] * 3)
    df = pd.DataFrame({"date": dates, "hour": [1, 2, 3] * 2, "curtail": [5, 3, 0, 9, 9, 9],
                       "local": [5.0, 0.0, 0.0, 1.0, 1.0, 1.0], "system": [0.0, 3.0, 0.0, 0.0, 0.0, 0.0],
                       "unlabelled": [0.0, 0.0, 0.0, 6.0, 0.0, 0.0]})
    s = split_summary(df)
    assert s["months"] == 1
    assert s["local_share"] == pytest.approx(5 / 8)
    assert (s["hours_any"], s["hours_system"], s["hours_local_only"]) == (2, 1, 1)
    assert s["flag_precision"] == pytest.approx(0.5)


def test_2024_split_matches_caiso_published_report():
    """CAISO's year-to-date report of 14 Dec 2024: 3,141,923 MWh local, 269,832 MWh system (92.1% local)."""
    s = split_summary(curtailment_by_reason(2024))
    assert s["local_share"] == pytest.approx(3141923 / 3411755, abs=0.005)
    assert s["system_gwh"] == pytest.approx(269.8, rel=0.02)  # 2 weeks of December added
    assert s["check_vs_hourly_total"] == pytest.approx(1.0, abs=1e-9)
