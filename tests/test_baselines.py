import numpy as np
import pandas as pd
import pytest

from src.backtest import summarize
from src.baselines import (
    black_friday_folds,
    make_baselines,
    moving_average,
    naive,
    run_baselines,
    seasonal_average,
    seasonal_naive,
)

ALL_FUNCS = [naive, seasonal_naive, moving_average, seasonal_average]


def weekday_series(days: int, start="2017-01-02") -> pd.Series:
    """Value = weekday number times 10 (Monday 0 ... Sunday 60). 2017-01-02 is a Monday."""
    idx = pd.date_range(start, periods=days, freq="D")
    return pd.Series(idx.day_of_week * 10.0, index=idx)


# ---- naive ----
def test_naive_repeats_last_value():
    assert list(naive(pd.Series([1.0, 2.0, 9.0]), 4)) == [9.0] * 4


# ---- seasonal_naive ----
def test_seasonal_naive_exact_values():
    s = pd.Series(np.arange(1.0, 15.0))  # last 7 days are 8..14
    assert list(seasonal_naive(s, 10)) == [8, 9, 10, 11, 12, 13, 14, 8, 9, 10]


def test_seasonal_naive_weekday_alignment_mid_week():
    s = weekday_series(17)  # ends on a Wednesday, next day is Thursday (weekday 3)
    assert s.index[-1].day_name() == "Wednesday"
    forecast = seasonal_naive(s, 9)
    expected = [(3 + h) % 7 * 10.0 for h in range(9)]
    assert list(forecast) == expected


def test_seasonal_naive_day_eight_repeats_day_one():
    s = pd.Series(np.arange(1.0, 30.0))
    f = seasonal_naive(s, 14)
    assert f[7] == f[0] and f[13] == f[6]


def test_seasonal_naive_falls_back_to_naive_when_short():
    s = pd.Series([4.0, 5.0, 6.0])
    assert list(seasonal_naive(s, 3)) == [6.0, 6.0, 6.0]


# ---- moving_average ----
def test_moving_average_uses_last_window():
    s = pd.Series(np.arange(1.0, 101.0))  # last 28 are 73..100, mean 86.5
    assert list(moving_average(s, 3)) == [86.5] * 3


def test_moving_average_short_series_uses_all_days():
    assert moving_average(pd.Series([2.0, 4.0]), 2).tolist() == [3.0, 3.0]


# ---- seasonal_average ----
def test_seasonal_average_exact_values():
    # four weeks, value = 10 * day_in_week + week_number, so the mean over weeks 0..3 is 10 * j + 1.5
    s = pd.Series([10.0 * j + w for w in range(4) for j in range(7)])
    expected = [10.0 * (h % 7) + 1.5 for h in range(10)]
    assert np.allclose(seasonal_average(s, 10), expected)


def test_seasonal_average_uses_available_full_weeks():
    s = pd.Series(np.arange(1.0, 11.0))  # 10 days, one full week: 4..10
    assert seasonal_average(s, 7).tolist() == [4, 5, 6, 7, 8, 9, 10]


def test_seasonal_average_falls_back_to_naive_under_one_week():
    assert seasonal_average(pd.Series([1.0, 2.0, 3.0]), 2).tolist() == [3.0, 3.0]


def test_seasonal_average_weekday_alignment():
    s = weekday_series(35)  # five full weeks, ends on a Sunday
    f = seasonal_average(s, 7)
    assert f.tolist() == [0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0]


# ---- validation and general properties, for every baseline ----
@pytest.mark.parametrize("func", ALL_FUNCS)
def test_rejects_empty_nan_and_bad_horizon(func):
    with pytest.raises(ValueError, match="non-empty"):
        func(pd.Series([], dtype=float), 3)
    with pytest.raises(ValueError, match="NaN"):
        func(pd.Series([1.0, np.nan, 3.0]), 3)
    with pytest.raises(ValueError, match="horizon"):
        func(pd.Series([1.0, 2.0]), 0)


@pytest.mark.parametrize("func", ALL_FUNCS)
def test_output_shape_finite_and_input_unchanged(func):
    s = weekday_series(60) + 5
    before = s.copy()
    f = func(s, 28)
    assert f.shape == (28,) and np.isfinite(f).all()
    assert s.equals(before)


@pytest.mark.parametrize("func", ALL_FUNCS)
def test_forecast_ignores_everything_after_the_training_data(func):
    s = weekday_series(60) + 5
    longer = pd.concat([s, pd.Series([999.0], index=[s.index[-1] + pd.Timedelta(days=1)])])
    assert func(s, 14).tolist() == func(longer.iloc[:-1], 14).tolist()


def test_make_baselines_names():
    assert list(make_baselines()) == ["naive", "seasonal_naive", "moving_average_28", "seasonal_avg_4w"]


# ---- integration with the backtest ----
def synthetic_orders() -> pd.Series:
    idx = pd.date_range("2017-01-30", "2018-08-19", freq="D", name="date")
    rng = np.random.default_rng(1)
    weekly = np.array([1.14, 1.13, 1.10, 1.04, 0.96, 0.77, 0.85])
    return pd.Series(200 * weekly[idx.day_of_week] * (1 + rng.normal(0, 0.03, len(idx))), index=idx)


def make_cfg() -> dict:
    return {
        "forecast": {"holdout_days": 90, "n_folds": 10, "horizon_days": 28, "step_days": 28,
                     "min_train_days": 180, "seasonal_period": 7},
        "events": {"black_friday": "2017-11-24"},
    }


def test_run_baselines_all_ok_and_seasonal_beats_naive_on_weekly_data():
    metrics, preds, _folds = run_baselines(synthetic_orders(), make_cfg())
    assert len(metrics) == 4 * 10 and (metrics["status"] == "ok").all()
    summary = summarize(metrics)
    assert summary.loc["seasonal_naive", "mase"] < summary.loc["naive", "mase"]
    assert summary.loc["seasonal_avg_4w", "mase"] < summary.loc["moving_average_28", "mase"]
    assert len(preds) == 4 * 10 * 28


def test_run_baselines_never_touches_the_holdout():
    series = synthetic_orders()
    _, preds, _ = run_baselines(series, make_cfg())
    holdout_start = series.index[-90]
    assert preds["date"].max() < holdout_start


def test_black_friday_folds_identifies_fold_four():
    _, _, folds = run_baselines(synthetic_orders(), make_cfg())
    assert black_friday_folds(folds, make_cfg()) == [4]