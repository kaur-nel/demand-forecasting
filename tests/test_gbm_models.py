import importlib.util
import types

import numpy as np
import pandas as pd
import pytest

from src.backtest import make_folds, run_backtest, split_holdout
from src.baselines import make_baselines
from src.gbm_models import (
    build_lgbm_models,
    build_matrix,
    check_same_plan,
    lgbm_forecaster,
    selection_table,
    training_set,
)
from tests.test_stat_models import WINDOW, make_cfg, patched_modules, weekly_series

BF = pd.Timestamp("2017-11-24")
PARAMS = {"objective": "regression_l1", "n_estimators": 10, "num_leaves": 7}
START = pd.Timestamp("2017-03-01")


def cfg_with_lgbm() -> dict:
    cfg = make_cfg()
    cfg["seed"] = 42
    cfg["models"]["lgbm"] = {"min_train_days": 84, "anchor_days": 28, "ratio_clip": 10.0, "params": dict(PARAMS)}
    return cfg


def fake_lightgbm(store: dict, value: float = 1.0):
    """A stand-in LGBMRegressor that records its arguments and predicts a constant."""

    class FakeRegressor:
        def __init__(self, **kwargs):
            store["init"] = kwargs

        def fit(self, x, y):
            store["fit"] = {"x": x.copy(), "y": np.asarray(y).copy()}
            return self

        def predict(self, x):
            store["predict_x"] = x.copy()
            return np.full(len(x), value)

    mod = types.ModuleType("lightgbm")
    mod.LGBMRegressor = FakeRegressor
    return mod


def matrix(y, origins, horizons, *, ratio=True, use_event=False, start=START):
    return build_matrix(y, start, origins, horizons, ratio=ratio, window=WINDOW, black_friday=BF, use_event=use_event)


# ---- features ----
def test_lags_and_anchor_use_the_origin_day_and_trailing_window():
    y = np.arange(1.0, 101.0)  # y[i] = i + 1
    x, scale, target = matrix(y, [60], [3], ratio=False)
    assert x.loc[0, "lag_1"] == y[60] and x.loc[0, "lag_7"] == y[54]
    assert x.loc[0, "lag_14"] == y[47] and x.loc[0, "lag_28"] == y[33]
    assert x.loc[0, "mean_28"] == y[33:61].mean() and scale[0] == 1.0
    assert target[0] == 63


def test_ratio_variant_divides_levels_by_the_anchor():
    y = np.arange(1.0, 101.0)
    x_raw, _, _ = matrix(y, [60], [3], ratio=False)
    x_ratio, scale, _ = matrix(y, [60], [3], ratio=True)
    assert scale[0] == y[33:61].mean()
    assert x_ratio.loc[0, "lag_1"] == pytest.approx(x_raw.loc[0, "lag_1"] / scale[0])
    assert "mean_28" not in x_ratio.columns and "mean_28" in x_raw.columns


@pytest.mark.parametrize("h", [1, 3, 7, 8, 14, 21, 22, 28])
def test_same_weekday_analogs_are_on_or_before_the_origin_and_share_the_weekday(h):
    y = np.arange(0.0, 200.0)  # y[i] = i, so a value is its own position
    o = 100
    x, _, _ = matrix(y, [o], [h], ratio=False)
    last = x.loc[0, "same_weekday_last"]
    assert last <= o and (o + h - last) % 7 == 0  # same weekday as the target day
    assert last > o - 7  # the most recent such day
    assert x.loc[0, "same_weekday_mean"] == pytest.approx(last - 10.5)  # mean of last, last-7, last-14, last-21


def test_features_do_not_change_when_the_future_changes():
    """Spec leakage test: altering any value after day t leaves every row with origin <= t unchanged."""
    rng = np.random.default_rng(0)
    y = 100 + rng.normal(0, 10, 200).cumsum() * 0.1 + 50
    t = 120
    changed = y.copy()
    changed[t + 1:] = changed[t + 1:] * 7 + 1000
    origins = list(range(27, t + 1))
    horizons = [1 + (i % 28) for i in range(len(origins))]
    for ratio in (True, False):
        a, sa, ta = matrix(y, origins, horizons, ratio=ratio)
        b, sb, tb = matrix(changed, origins, horizons, ratio=ratio)
        pd.testing.assert_frame_equal(a, b)
        assert np.array_equal(sa, sb) and np.array_equal(ta, tb)


def test_a_change_at_the_origin_does_change_the_features():
    y = np.arange(1.0, 101.0)
    changed = y.copy()
    changed[60] += 50
    a, _, _ = matrix(y, [60], [5])
    b, _, _ = matrix(changed, [60], [5])
    assert not a.equals(b)


def test_event_features_present_only_when_requested_and_have_the_right_values():
    y = np.full(120, 100.0)
    start = pd.Timestamp("2017-09-01")
    off, _, _ = matrix(y, [60], [1], use_event=False, start=start)
    assert not {"is_black_friday", "is_cyber_week", "days_to_black_friday"} & set(off.columns)
    origin = 84  # 2017-11-24 is day 84 from 2017-09-01
    x, _, _ = matrix(y, [origin - 1, origin - 1, origin - 1, origin - 1, origin - 1],
                     [1, 2, 3, 4, 5], use_event=True, start=start)
    assert x["is_black_friday"].tolist() == [1, 0, 0, 0, 0]
    assert x["is_cyber_week"].tolist() == [1, 1, 1, 1, 0]
    assert x["days_to_black_friday"].tolist() == [0, 1, 2, 3, 4]


def test_days_to_black_friday_is_one_constant_far_from_the_event_before_and_after():
    y = np.full(400, 100.0)
    start = pd.Timestamp("2017-03-01")
    day = (BF - start).days  # position of 2017-11-24
    far_before, _, _ = matrix(y, [day - 60], [1], use_event=True, start=start)
    far_after, _, _ = matrix(y, [day + 60], [1], use_event=True, start=start)
    near, _, _ = matrix(y, [day - 4, day - 4], [1, 11], use_event=True, start=start)
    assert far_before.loc[0, "days_to_black_friday"] == far_after.loc[0, "days_to_black_friday"] == 99.0
    assert near["days_to_black_friday"].tolist() == [-3, 7]


def test_no_feature_can_act_as_a_calendar_or_time_index():
    x, _, _ = matrix(np.full(200, 100.0), [100], [1], use_event=True)
    assert not {"day_of_month", "month", "time_index", "year"} & set(x.columns)


def test_build_matrix_rejects_bad_input():
    y = np.full(100, 100.0)
    with pytest.raises(ValueError, match="origins must lie"):
        matrix(y, [10], [1])
    with pytest.raises(ValueError, match="origins must lie"):
        matrix(y, [100], [1])
    with pytest.raises(ValueError, match="at least 1"):
        matrix(y, [50], [0])
    with pytest.raises(ValueError, match="non-empty"):
        matrix(y, [], [])
    bad = y.copy()
    bad[5] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        matrix(bad, [50], [1])
    zero = y.copy()
    zero[30:60] = 0.0
    with pytest.raises(ValueError, match="zero"):
        matrix(zero, [59], [1], ratio=True)
    assert matrix(zero, [59], [1], ratio=False)[0].shape[0] == 1  # the raw variant has no such restriction


# ---- median-anchor ablation ----
def test_median_anchor_is_robust_to_a_short_surge_but_the_mean_is_not():
    y = np.full(120, 100.0)
    y[80:84] = 500.0  # a four-day surge inside the 28-day window ending at origin 100
    _, scale_mean, _ = matrix(y, [100], [1], ratio=True)
    _, scale_median, _ = build_matrix(y, START, [100], [1], ratio=True, window=WINDOW, black_friday=BF,
                                      use_event=False, anchor_stat="median")
    assert scale_median[0] == 100.0 and scale_mean[0] == pytest.approx(100.0 + 4 * 400 / 28)


def test_raw_variant_ignores_the_anchor_statistic_and_bad_statistic_is_rejected():
    y = 100 + np.arange(120.0)
    kw = {"ratio": False, "window": WINDOW, "black_friday": BF, "use_event": False}
    a, sa, _ = build_matrix(y, START, [100], [3], anchor_stat="mean", **kw)
    b, sb, _ = build_matrix(y, START, [100], [3], anchor_stat="median", **kw)
    pd.testing.assert_frame_equal(a, b)
    assert sa[0] == sb[0] == 1.0
    with pytest.raises(ValueError, match="anchor_stat"):
        build_matrix(y, START, [100], [3], anchor_stat="mode", **kw)


def test_median_ratio_forecast_is_the_predicted_ratio_times_the_median_anchor():
    train = weekly_series("2017-03-01", "2017-07-31")
    store: dict = {}
    with patched_modules(lightgbm=fake_lightgbm(store, 1.0)):
        out = lgbm_forecaster(WINDOW, BF, ratio=True, params=PARAMS, anchor_stat="median")(train, 7)
    assert np.allclose(out, float(train.iloc[-28:].median()))


# ---- training rows ----
def common(ratio=True, use_event=False):
    return {"ratio": ratio, "window": WINDOW, "black_friday": BF, "use_event": use_event, "anchor_days": 28}


def test_training_rows_never_use_a_target_beyond_the_training_data():
    n = 100
    y = np.arange(1.0, n + 1)
    x, target = training_set(y, START, 28, **common(ratio=False))
    # with y[i] = i + 1: lag_1 = o + 1 and target = o + h + 1, so target - lag_1 must equal h
    assert np.allclose(target - x["lag_1"].to_numpy(), x["horizon"].to_numpy())
    assert target.max() == n  # the last training day, never beyond it
    assert x["horizon"].min() == 1 and x["horizon"].max() == 28
    expected = sum(min(28, n - 1 - o) for o in range(27, n - 1))  # origins 27..n-2
    assert len(x) == expected


def test_ratio_target_times_anchor_recovers_the_orders():
    y = 100 + np.arange(150.0)
    _, t_ratio = training_set(y, START, 14, **common(ratio=True))
    x_raw, t_raw = training_set(y, START, 14, **common(ratio=False))
    assert len(t_ratio) == len(t_raw)
    anchor = x_raw["mean_28"].to_numpy()
    assert np.allclose(t_ratio * anchor, t_raw)


def test_training_skips_origins_with_a_zero_anchor_for_the_ratio_variant():
    y = np.full(150, 100.0)
    y[30:60] = 0.0
    x_ratio, _ = training_set(y, START, 7, **common(ratio=True))
    x_raw, _ = training_set(y, START, 7, **common(ratio=False))
    assert len(x_ratio) < len(x_raw)


def test_training_set_with_too_little_data_raises():
    with pytest.raises(ValueError, match="no usable"):
        training_set(np.full(28, 100.0), START, 28, **common())


# ---- the forecaster (LightGBM replaced by a stand-in that records the calls) ----
def run_forecaster(train, horizon=14, *, ratio=True, value=1.0, ratio_clip=10.0, store=None):
    store = {} if store is None else store
    with patched_modules(lightgbm=fake_lightgbm(store, value)):
        out = lgbm_forecaster(WINDOW, BF, ratio=ratio, params=PARAMS, ratio_clip=ratio_clip, seed=7)(train, horizon)
    return out, store


def test_ratio_forecast_is_the_predicted_ratio_times_the_origin_anchor():
    train = weekly_series("2017-03-01", "2017-07-31")
    out, _ = run_forecaster(train, 14, ratio=True, value=1.2)
    anchor = float(train.iloc[-28:].mean())
    assert out.shape == (14,) and np.allclose(out, 1.2 * anchor)


def test_ratio_is_clipped_and_raw_forecast_is_not_scaled():
    train = weekly_series("2017-03-01", "2017-07-31")
    out, _ = run_forecaster(train, 5, ratio=True, value=50.0, ratio_clip=10.0)
    assert np.allclose(out, 10.0 * float(train.iloc[-28:].mean()))
    out_raw, _ = run_forecaster(train, 5, ratio=False, value=123.0)
    assert np.allclose(out_raw, 123.0)
    neg, _ = run_forecaster(train, 5, ratio=False, value=-5.0)
    assert (neg == 0).all()


def test_forecast_rows_start_the_day_after_training_and_cover_the_horizon():
    train = weekly_series("2017-03-01", "2017-07-31")
    _, store = run_forecaster(train, 10)
    x = store["predict_x"]
    assert x["horizon"].tolist() == list(range(1, 11))
    first_day = train.index[-1] + pd.Timedelta(days=1)
    assert x["weekday"].iloc[0] == first_day.day_of_week
    assert list(x.columns) == list(store["fit"]["x"].columns)


def test_forecaster_uses_event_features_only_when_training_contains_black_friday():
    early = weekly_series("2017-03-01", "2017-07-31")
    _, store = run_forecaster(early)
    assert "is_black_friday" not in store["fit"]["x"].columns
    late = weekly_series("2017-09-01", "2018-01-31", surge=True)
    _, store = run_forecaster(late)
    assert {"is_black_friday", "is_cyber_week", "days_to_black_friday"} <= set(store["fit"]["x"].columns)
    assert store["fit"]["x"]["is_black_friday"].sum() > 0


def test_forecaster_passes_seed_and_determinism_settings_and_leaves_input_unchanged():
    train = weekly_series("2017-03-01", "2017-07-31")
    before = train.copy()
    _, store = run_forecaster(train)
    init = store["init"]
    assert init["random_state"] == 7 and init["n_jobs"] == 1 and init["deterministic"] is True
    assert init["objective"] == "regression_l1" and init["num_leaves"] == 7
    assert train.equals(before)


def test_forecaster_rejects_bad_training_series():
    ok = weekly_series("2017-03-01", "2017-07-31")
    with patched_modules(lightgbm=fake_lightgbm({})):
        fn = lgbm_forecaster(WINDOW, BF, ratio=True, params=PARAMS)
        with pytest.raises(ValueError, match="negative"):
            fn(ok.where(ok.index != ok.index[10], -1.0), 7)
        with pytest.raises(ValueError, match="NaN"):
            fn(ok.where(ok.index != ok.index[10], np.nan), 7)
        with pytest.raises(ValueError, match="continuous"):
            fn(ok.drop(ok.index[50]), 7)
        with pytest.raises(ValueError, match="need at least"):
            fn(ok.iloc[:20], 7)
        with pytest.raises(ValueError, match="horizon"):
            fn(ok, 0)
        with pytest.raises(TypeError, match="DatetimeIndex"):
            fn(pd.Series(ok.to_numpy()), 7)
        zero_anchor = ok.copy()
        zero_anchor.iloc[-28:] = 0.0
        with pytest.raises(ValueError, match="zero"):
            fn(zero_anchor, 7)


# ---- built models, fallback and the backtest ----
def test_build_lgbm_models_names_and_fallback_on_failure():
    events: list[dict] = []
    models = build_lgbm_models(cfg_with_lgbm(), events)
    assert list(models) == ["lgbm_ratio", "lgbm_raw", "lgbm_ratio_median"]
    train = weekly_series("2017-03-01", "2017-07-31")
    boom = types.ModuleType("lightgbm")

    class Boom:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y):
            raise RuntimeError("lightgbm failed")

    boom.LGBMRegressor = Boom
    with patched_modules(lightgbm=boom):
        out = models["lgbm_ratio"](train, 7)
    assert out.shape == (7,) and len(events) == 1 and "lightgbm failed" in events[0]["reason"]
    # the fallback is seasonal_avg_4w
    assert np.allclose(out, make_baselines(7)["seasonal_avg_4w"](train, 7))


def test_short_training_uses_the_fallback_without_calling_lightgbm():
    events: list[dict] = []
    models = build_lgbm_models(cfg_with_lgbm(), events)
    out = models["lgbm_raw"](weekly_series("2017-03-01", "2017-04-15"), 7)
    assert out.shape == (7,) and "shorter than 84" in events[0]["reason"]


def test_lgbm_models_run_through_the_real_backtest_without_leakage():
    series = weekly_series("2017-01-30", "2018-08-19")
    dev, _ = split_holdout(series, 90)
    folds = make_folds(dev.index, 10, 28, 28, 180)
    events: list[dict] = []
    models = build_lgbm_models(cfg_with_lgbm(), events)
    store: dict = {}
    with patched_modules(lightgbm=fake_lightgbm(store, 1.0)):
        metrics, preds = run_backtest(dev, folds, models, 28, 7)
    assert (metrics["status"] == "ok").all() and len(metrics) == 30 and events == []
    assert set(preds["model"]) == {"lgbm_ratio", "lgbm_raw", "lgbm_ratio_median"}


# ---- comparison helpers ----
def test_check_same_plan_accepts_equal_and_rejects_different_folds():
    a = pd.DataFrame({"fold": [1, 2], "test_start": ["2017-08-15", "2017-09-12"]})
    b = pd.DataFrame({"fold": [1, 2], "test_start": pd.to_datetime(["2017-08-15", "2017-09-12"])})
    check_same_plan(a, b)
    c = pd.DataFrame({"fold": [1, 2], "test_start": ["2017-08-15", "2017-09-13"]})
    with pytest.raises(ValueError, match="different fold plan"):
        check_same_plan(a, c)


def test_selection_table_requires_beating_both_bars_and_skips_baselines_and_diagnostics():
    rows = []
    # (model, fold, mase): folds 1-3 are ordinary, 4-6 holiday-affected
    scores = {
        "seasonal_naive": [1.0] * 3 + [4.0] * 3,
        "seasonal_avg_4w": [0.8] * 3 + [5.0] * 3,
        "good": [0.7] * 3 + [3.0] * 3,           # beats both everywhere
        "holiday_only": [0.9] * 3 + [2.0] * 3,   # beats the bars overall, loses to seasonal_avg_4w on ordinary folds
        "prophet_raw": [0.1] * 6,                # diagnostic: must not appear
        "lgbm_ratio_median": [0.1] * 6,          # ablation: must not appear
    }
    for model, vals in scores.items():
        for i, v in enumerate(vals, start=1):
            rows.append({"model": model, "fold": i, "mase": v, "status": "ok"})
    table = selection_table(pd.DataFrame(rows), [4], [4, 5, 6], ["seasonal_naive", "seasonal_avg_4w"]).set_index("model")
    assert list(table.index) == ["holiday_only", "good"]  # sorted by mean MASE over all folds; no baselines, no diagnostics
    assert table.loc["good", "beats_both_bars_all"] and table.loc["good", "beats_both_bars_no_holiday_folds"]
    assert table.loc["holiday_only", "beats_both_bars_all"]
    assert not table.loc["holiday_only", "beats_both_bars_no_holiday_folds"]


# ---- smoke tests with the real library (skipped when LightGBM is not installed) ----
needs_lightgbm = pytest.mark.skipif(importlib.util.find_spec("lightgbm") is None, reason="lightgbm not installed")


@needs_lightgbm
@pytest.mark.parametrize("ratio", [True, False])
def test_real_lgbm_smoke_with_black_friday_in_training(ratio):
    train = weekly_series("2017-04-01", "2018-01-15", surge=True)
    fn = lgbm_forecaster(WINDOW, BF, ratio=ratio, params={**PARAMS, "min_child_samples": 20})
    out = fn(train, 28)
    assert out.shape == (28,) and np.isfinite(out).all() and (out >= 0).all()
    assert np.array_equal(out, fn(train, 28))  # same input, same output


@needs_lightgbm
def test_real_lgbm_smoke_without_black_friday_in_training():
    out = lgbm_forecaster(WINDOW, BF, ratio=True, params={**PARAMS, "min_child_samples": 20})(
        weekly_series("2017-03-01", "2017-08-31"), 28
    )
    assert out.shape == (28,) and np.isfinite(out).all()