import numpy as np
import pandas as pd
import pytest

from src.eda import eda_markdown, growth_ratio, strength, verdict, weekday_profile


def test_verdict_stationary():
    assert verdict(0.001, 0.10).startswith("stationary")


def test_verdict_non_stationary():
    assert verdict(0.60, 0.01).startswith("non-stationary")


def test_verdict_conflicting():
    assert verdict(0.001, 0.01).startswith("conflicting")
    assert verdict(0.60, 0.10).startswith("conflicting")


def test_strength_bounds():
    idx = pd.date_range("2017-01-01", periods=100)
    comp = pd.Series(np.sin(np.arange(100)), index=idx)
    assert strength(comp, comp * 0) == pytest.approx(1.0)
    assert 0.0 <= strength(comp * 0.01, comp) <= 1.0
    assert strength(comp * 0, comp * 0) == 0.0


def test_weekday_profile_recovers_pattern():
    mult = np.array([1.3, 1.1, 1.0, 1.0, 0.9, 0.9, 0.8])  # sums to 7, Monday first
    idx = pd.date_range("2017-01-02", periods=140, freq="D")  # starts on a Monday
    orders = pd.Series(100 * np.tile(mult, 20), index=idx)
    prof = weekday_profile(orders)
    assert np.allclose(prof.values, mult)


def test_weekday_profile_exclusion_removes_a_spike():
    mult = np.array([1.3, 1.1, 1.0, 1.0, 0.9, 0.9, 0.8])
    idx = pd.date_range("2017-01-02", periods=140, freq="D")
    orders = pd.Series(100 * np.tile(mult, 20), index=idx)
    orders.iloc[50] = 5000
    spike = idx[50]
    window = (spike - pd.Timedelta(days=3), spike + pd.Timedelta(days=3))
    assert np.allclose(weekday_profile(orders, exclude=window).values, mult)


def test_growth_ratio():
    idx = pd.date_range("2017-01-05", "2018-08-19", freq="D")
    s = pd.Series(100.0, index=idx)
    s.loc["2018-03-01":"2018-07-31"] = 150.0
    assert growth_ratio(s, ("2017-03-01", "2017-07-31"), ("2018-03-01", "2018-07-31")) == pytest.approx(1.5)


def test_growth_ratio_window_outside_series_raises():
    idx = pd.date_range("2017-01-05", "2017-06-01", freq="D")
    with pytest.raises(ValueError, match="inside the series"):
        growth_ratio(pd.Series(1.0, index=idx), ("2017-03-01", "2017-03-31"), ("2018-03-01", "2018-03-31"))

def test_eda_markdown_lists_every_test_run():
    result = {"adf_p": 0.5, "kpss_p_truncated_to_0.01_0.1": 0.01, "verdict": "non-stationary"}
    days = dict.fromkeys(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], 1.0)
    text = eda_markdown({
        "series": {"start": "a", "end": "b", "days": 3},
        "growth_mean_daily_orders_ratio_mar_jul_2018_vs_2017": 2.0,
        "stl": {"trend_strength": 0.5, "seasonal_strength_weekly": 0.4},
        "weekday_ratio_all_days": days, "weekday_ratio_excluding_black_friday_week": days,
        "stationarity": {"orders": {"n_obs": 3, "c": result, "ct": result}},
    })
    assert text.count("non-stationary") == 2 and "2.00 times" in text
