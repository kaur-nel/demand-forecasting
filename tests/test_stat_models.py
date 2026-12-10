import contextlib
import importlib.util
import sys
import types

import numpy as np
import pandas as pd
import pytest

from src.backtest import make_folds, run_backtest, split_holdout
from src.baselines import make_baselines
from src.stat_models import (
    DIAGNOSTIC_MODELS,
    build_diagnostic_models,
    build_stat_models,
    event_dummy,
    forecast_problem,
    holiday_affected_folds,
    mark_fallbacks,
    parse_window,
    prophet_forecaster,
    sarima_forecaster,
    summarize_with_fallbacks,
    with_fallback,
)

WINDOW = (pd.Timestamp("2017-11-24"), pd.Timestamp("2017-11-27"))


def make_cfg() -> dict:
    return {
        "forecast": {"holdout_days": 90, "n_folds": 10, "horizon_days": 28, "step_days": 28,
                     "min_train_days": 180, "seasonal_period": 7},
        "events": {"black_friday": "2017-11-24", "black_friday_window": ["2017-11-24", "2017-11-27"]},
        "models": {"min_train_days": 21, "explosion_factor": 5.0, "fallback": "seasonal_avg_4w",
                   "sarima": {"max_p": 3, "max_q": 3, "max_sp": 1, "max_sq": 1},
                   "prophet": {"changepoint_prior_scale": 0.05, "changepoint_range": 0.8}},
    }


def weekly_series(start: str, end: str, level: float = 100.0, surge: bool = False) -> pd.Series:
    idx = pd.date_range(start, end, freq="D")
    weekly = np.array([1.14, 1.13, 1.10, 1.04, 0.96, 0.77, 0.85])
    rng = np.random.default_rng(3)
    values = level * weekly[idx.day_of_week] * (1 + rng.normal(0, 0.03, len(idx)))
    s = pd.Series(values, index=idx)
    if surge:
        s.loc[WINDOW[0]: WINDOW[1]] *= 4
    return s


@contextlib.contextmanager
def patched_modules(**mods):
    saved = {k: sys.modules.get(k) for k in mods}
    sys.modules.update(mods)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def fake_pmdarima(store: dict, prediction: float):
    class FakeModel:
        def predict(self, n_periods, X=None):
            store["predict"] = {"n_periods": n_periods, "X": X}
            return np.full(n_periods, prediction)

    def auto_arima(y, X=None, **kwargs):
        store["fit"] = {"y": np.asarray(y), "X": X, "kwargs": kwargs}
        return FakeModel()

    mod = types.ModuleType("pmdarima")
    mod.auto_arima = auto_arima
    return mod


def fake_prophet(store: dict, prediction: float):
    class FakeProphet:
        def __init__(self, **kwargs):
            store["init"] = kwargs

        def fit(self, df):
            store["df"] = df
            return self

        def make_future_dataframe(self, periods, freq="D", include_history=True):
            store["future"] = {"periods": periods, "freq": freq, "include_history": include_history}
            return pd.DataFrame({"ds": pd.date_range("2030-01-01", periods=periods, freq=freq)})

        def predict(self, future):
            return pd.DataFrame({"yhat": np.full(len(future), prediction)})

    mod = types.ModuleType("prophet")
    mod.Prophet = FakeProphet
    return mod


# ---- window and event helpers ----
def test_event_dummy_marks_only_window_days():
    idx = pd.date_range("2017-11-22", "2017-11-29")
    assert event_dummy(idx, WINDOW).tolist() == [0, 0, 1, 1, 1, 1, 0, 0]


def test_parse_window_ok_and_errors():
    assert parse_window(make_cfg()) == WINDOW
    bad = make_cfg()
    bad["events"]["black_friday_window"] = ["2017-11-24"]
    with pytest.raises(ValueError, match="exactly two"):
        parse_window(bad)
    outside = make_cfg()
    outside["events"]["black_friday"] = "2017-12-25"
    with pytest.raises(ValueError, match="inside"):
        parse_window(outside)


# ---- SARIMA adapter (library replaced by a stand-in that records the calls) ----
def test_sarima_log_without_black_friday_in_training_uses_no_regressor():
    store: dict = {}
    train = weekly_series("2017-03-01", "2017-06-30")
    with patched_modules(pmdarima=fake_pmdarima(store, prediction=4.0)):
        out = sarima_forecaster(WINDOW, log_scale=True)(train, 14)
    assert store["fit"]["X"] is None and store["predict"]["X"] is None
    assert np.allclose(store["fit"]["y"], np.log1p(train.to_numpy()))
    kw = store["fit"]["kwargs"]
    assert kw["d"] == 1 and kw["m"] == 7 and kw["seasonal"] is True
    assert store["predict"]["n_periods"] == 14
    assert np.allclose(out, np.expm1(4.0)) and out.shape == (14,)


def test_sarima_log_with_black_friday_in_training_uses_regressor():
    store: dict = {}
    train = weekly_series("2017-09-01", "2017-12-31", surge=True)
    with patched_modules(pmdarima=fake_pmdarima(store, prediction=4.0)):
        sarima_forecaster(WINDOW, log_scale=True)(train, 10)
    x = store["fit"]["X"]
    assert x.shape == (len(train), 1) and x.sum() == 4
    xf = store["predict"]["X"]
    assert xf.shape == (10, 1) and xf.sum() == 0  # January has no Black Friday


def test_sarima_raw_does_not_transform():
    store: dict = {}
    train = weekly_series("2017-03-01", "2017-06-30")
    with patched_modules(pmdarima=fake_pmdarima(store, prediction=123.0)):
        out = sarima_forecaster(WINDOW, log_scale=False)(train, 5)
    assert np.allclose(store["fit"]["y"], train.to_numpy())
    assert np.allclose(out, 123.0)


def test_sarima_passes_search_limits():
    store: dict = {}
    train = weekly_series("2017-03-01", "2017-06-30")
    with patched_modules(pmdarima=fake_pmdarima(store, prediction=4.0)):
        sarima_forecaster(WINDOW, max_p=2, max_q=1, max_sp=0, max_sq=1)(train, 3)
    kw = store["fit"]["kwargs"]
    assert (kw["max_p"], kw["max_q"], kw["max_P"], kw["max_Q"]) == (2, 1, 0, 1)


# ---- Prophet adapter ----
def test_prophet_without_black_friday_in_training_has_no_holidays():
    store: dict = {}
    train = weekly_series("2017-03-01", "2017-06-30")
    with patched_modules(prophet=fake_prophet(store, prediction=4.0)):
        out = prophet_forecaster(WINDOW)(train, 12)
    assert store["init"]["holidays"] is None
    assert store["init"]["weekly_seasonality"] is True and store["init"]["yearly_seasonality"] is False
    assert np.allclose(store["df"]["y"], np.log1p(train.to_numpy()))
    assert store["future"] == {"periods": 12, "freq": "D", "include_history": False}
    assert np.allclose(out, np.expm1(4.0)) and out.shape == (12,)


def test_prophet_with_black_friday_in_training_gets_a_four_day_holiday():
    store: dict = {}
    train = weekly_series("2017-09-01", "2017-12-31", surge=True)
    with patched_modules(prophet=fake_prophet(store, prediction=4.0)):
        prophet_forecaster(WINDOW)(train, 5)
    h = store["init"]["holidays"]
    assert len(h) == 1 and h.loc[0, "holiday"] == "black_friday"
    assert h.loc[0, "ds"] == pd.Timestamp("2017-11-24")
    assert h.loc[0, "lower_window"] == 0 and h.loc[0, "upper_window"] == 3


def test_prophet_passes_changepoint_settings():
    store: dict = {}
    train = weekly_series("2017-03-01", "2017-06-30")
    with patched_modules(prophet=fake_prophet(store, prediction=4.0)):
        prophet_forecaster(WINDOW, changepoint_prior_scale=0.2, changepoint_range=0.9)(train, 3)
    assert store["init"]["changepoint_prior_scale"] == 0.2 and store["init"]["changepoint_range"] == 0.9


# ---- forecast_problem ----
def test_forecast_problem_cases():
    train = pd.Series([10.0, 20.0, 30.0])
    assert forecast_problem(np.array([1.0, 2.0]), train, 2, 5.0) is None
    assert "shape" in forecast_problem(np.array([1.0]), train, 2, 5.0)
    assert "non-finite" in forecast_problem(np.array([1.0, np.nan]), train, 2, 5.0)
    assert "exploded" in forecast_problem(np.array([1.0, 151.0]), train, 2, 5.0)
    assert forecast_problem(np.array([1.0, 150.0]), train, 2, 5.0) is None


# ---- with_fallback ----
def fb(train, horizon):
    return np.full(horizon, -1.0 + 2.0)  # a recognisable fallback value: 1.0


def wrapped(primary, events, min_train_days=21):
    return with_fallback("m", primary, fb, min_train_days=min_train_days, explosion_factor=5.0, events=events)


def make_train(days=60):
    return pd.Series(np.arange(1.0, days + 1), index=pd.date_range("2017-03-01", periods=days))


def test_fallback_on_exception_records_reason_and_train_end():
    events: list[dict] = []

    def boom(train, horizon):
        raise RuntimeError("did not converge")

    train = make_train()
    out = wrapped(boom, events)(train, 7)
    assert out.tolist() == [1.0] * 7
    assert len(events) == 1 and events[0]["model"] == "m"
    assert events[0]["train_end"] == train.index[-1] and "did not converge" in events[0]["reason"]


@pytest.mark.parametrize("bad", [np.full(7, np.nan), np.ones(3), np.full(7, 1e9)])
def test_fallback_on_unusable_output(bad):
    events: list[dict] = []
    out = wrapped(lambda t, h: bad, events)(make_train(), 7)
    assert out.tolist() == [1.0] * 7 and len(events) == 1


def test_short_training_uses_fallback_without_calling_primary():
    events: list[dict] = []
    calls = []

    def primary(train, horizon):
        calls.append(1)
        return np.ones(horizon)

    out = wrapped(primary, events, min_train_days=21)(make_train(10), 7)
    assert calls == [] and out.tolist() == [1.0] * 7
    assert "shorter than 21" in events[0]["reason"]


def test_good_forecast_passes_through_and_negatives_are_clipped():
    events: list[dict] = []
    out = wrapped(lambda t, h: np.array([5.0, -3.0, 7.0, 0.0, 2.0, 2.0, 2.0]), events)(make_train(), 7)
    assert out.tolist() == [5.0, 0.0, 7.0, 0.0, 2.0, 2.0, 2.0]
    assert events == []


def test_fallback_wrapper_does_not_change_the_training_series():
    train = make_train()
    before = train.copy()
    wrapped(lambda t, h: np.ones(h), [])(train, 7)
    assert train.equals(before)


# ---- mark_fallbacks and summaries ----
def test_mark_fallbacks_flags_the_right_fold_and_summary_counts_them():
    series = weekly_series("2017-01-30", "2018-08-19")
    dev, _ = split_holdout(series, 90)
    folds = make_folds(dev.index, 10, 28, 28, 180)
    events: list[dict] = []

    def flaky(train, horizon):
        if len(train) == folds[2].train_days:
            raise RuntimeError("no fit")
        return np.full(horizon, float(train.iloc[-7:].mean()))

    models = {"flaky": with_fallback("flaky", flaky, make_baselines(7)["seasonal_avg_4w"],
                                     min_train_days=21, explosion_factor=5.0, events=events),
              "naive": make_baselines(7)["naive"]}
    metrics, _ = run_backtest(dev, folds, models, 28, 7)
    marked = mark_fallbacks(metrics, events)
    flagged = marked[marked["used_fallback"]]
    assert list(flagged["model"]) == ["flaky"] and list(flagged["fold"]) == [3]
    assert "no fit" in flagged.iloc[0]["fallback_reason"]
    summary = summarize_with_fallbacks(marked)
    assert summary.loc["flaky", "n_fallback"] == 1 and summary.loc["naive", "n_fallback"] == 0


def test_holiday_affected_folds_is_black_friday_fold_and_next_two():
    series = weekly_series("2017-01-30", "2018-08-19")
    dev, _ = split_holdout(series, 90)
    folds = make_folds(dev.index, 10, 28, 28, 180)
    assert holiday_affected_folds(folds, make_cfg()) == [4, 5, 6]


# ---- build_stat_models ----
def test_build_stat_models_names_and_bad_fallback_name():
    models = build_stat_models(make_cfg(), [])
    assert list(models) == ["sarima_log", "sarima_raw", "prophet_log"]
    bad = make_cfg()
    bad["models"]["fallback"] = "nope"
    with pytest.raises(ValueError, match="fallback"):
        build_stat_models(bad, [])


# ---- diagnostic Prophet variants ----
def test_prophet_without_event_has_no_holidays_even_when_training_contains_black_friday():
    store: dict = {}
    train = weekly_series("2017-09-01", "2017-12-31", surge=True)
    with patched_modules(prophet=fake_prophet(store, prediction=4.0)):
        prophet_forecaster(WINDOW, use_event=False)(train, 5)
    assert store["init"]["holidays"] is None


def test_prophet_raw_does_not_transform():
    store: dict = {}
    train = weekly_series("2017-03-01", "2017-06-30")
    with patched_modules(prophet=fake_prophet(store, prediction=123.0)):
        out = prophet_forecaster(WINDOW, log_scale=False)(train, 4)
    assert np.allclose(store["df"]["y"], train.to_numpy()) and np.allclose(out, 123.0)


def test_build_diagnostic_models_names_and_bad_fallback_name():
    models = build_diagnostic_models(make_cfg(), [])
    assert tuple(models) == DIAGNOSTIC_MODELS == ("prophet_log_no_event", "prophet_raw")
    bad = make_cfg()
    bad["models"]["fallback"] = "nope"
    with pytest.raises(ValueError, match="fallback"):
        build_diagnostic_models(bad, [])


# ---- smoke tests with the real libraries (skipped where a library is not installed) ----
needs_pmdarima = pytest.mark.skipif(importlib.util.find_spec("pmdarima") is None, reason="pmdarima not installed")
needs_prophet = pytest.mark.skipif(importlib.util.find_spec("prophet") is None, reason="prophet not installed")


@needs_pmdarima
def test_real_sarima_log_smoke():
    out = sarima_forecaster(WINDOW)(weekly_series("2017-03-01", "2017-07-31"), 14)
    assert out.shape == (14,) and np.isfinite(out).all() and (out > 0).all()


@needs_pmdarima
def test_real_sarima_log_with_black_friday_in_training_smoke():
    out = sarima_forecaster(WINDOW)(weekly_series("2017-09-01", "2018-01-15", surge=True), 14)
    assert out.shape == (14,) and np.isfinite(out).all()


@needs_prophet
def test_real_prophet_with_black_friday_in_training_smoke():
    out = prophet_forecaster(WINDOW)(weekly_series("2017-09-01", "2018-01-15", surge=True), 14)
    assert out.shape == (14,) and np.isfinite(out).all() and (out > 0).all()