import itertools

import numpy as np
import pandas as pd
import pytest

from src.backtest import fold_plan, make_folds, run_backtest, split_holdout, summarize

START, END = "2017-01-30", "2018-08-19"


def make_series(start=START, end=END, seed=0):
    idx = pd.date_range(start, end, freq="D", name="date")
    rng = np.random.default_rng(seed)
    return pd.Series(100 + rng.integers(-5, 6, size=len(idx)), index=idx, dtype="int64")


def dev_series():
    dev, _ = split_holdout(make_series(), 90)
    return dev


# ---- split_holdout ----
def test_split_holdout_sizes_and_dates():
    s = make_series()
    dev, hold = split_holdout(s, 90)
    assert len(hold) == 90 and len(dev) == len(s) - 90
    assert hold.index[0] == pd.Timestamp("2018-05-22")
    assert dev.index[-1] == pd.Timestamp("2018-05-21")


@pytest.mark.parametrize("bad", [0, -1, 567])
def test_split_holdout_invalid(bad):
    with pytest.raises(ValueError, match="holdout_days"):
        split_holdout(make_series(), bad)


# ---- make_folds ----
def test_ten_folds_dates_match_plan():
    folds = make_folds(dev_series().index, 10, 28, 28, 180)
    assert len(folds) == 10
    assert folds[0].test_start == pd.Timestamp("2017-08-15")
    assert folds[0].train_days == 197
    assert folds[3].test_start == pd.Timestamp("2017-11-07") and folds[3].test_end == pd.Timestamp("2017-12-04")
    assert folds[-1].test_end == pd.Timestamp("2018-05-21")


def test_five_folds_first_test_start():
    folds = make_folds(dev_series().index, 5, 28, 28, 180)
    assert folds[0].test_start == pd.Timestamp("2018-01-02")


def test_test_windows_are_contiguous_and_do_not_overlap():
    folds = make_folds(dev_series().index, 10, 28, 28, 180)
    for a, b in itertools.pairwise(folds):
        assert b.test_start == a.test_end + pd.Timedelta(days=1)
    assert all((f.test_end - f.test_start).days == 27 for f in folds)


def test_training_always_ends_before_test_and_expands():
    folds = make_folds(dev_series().index, 10, 28, 28, 180)
    for f in folds:
        assert f.train_end < f.test_start
    assert [f.train_days for f in folds] == sorted(f.train_days for f in folds)


def test_folds_never_reach_the_holdout():
    s = make_series()
    dev, hold = split_holdout(s, 90)
    folds = make_folds(dev.index, 10, 28, 28, 180)
    assert max(f.test_end for f in folds) < hold.index[0]


def test_too_many_folds_raises_with_hint():
    with pytest.raises(ValueError, match="min_train_days"):
        make_folds(dev_series().index, 12, 28, 28, 180)


def test_non_continuous_index_raises():
    s = dev_series().drop(pd.Timestamp("2017-06-01"))
    with pytest.raises(ValueError, match="continuous daily"):
        make_folds(s.index, 5, 28, 28, 180)


@pytest.mark.parametrize("kwargs", [{"n_folds": 0}, {"horizon": 0}, {"step": 0}, {"min_train_days": 0}])
def test_invalid_parameters_raise(kwargs):
    params = {"n_folds": 5, "horizon": 28, "step": 28, "min_train_days": 180, **kwargs}
    with pytest.raises(ValueError, match="at least 1"):
        make_folds(dev_series().index, **params)


# ---- run_backtest ----
def last_value(train, horizon):
    return np.full(horizon, float(train.iloc[-1]))


def test_run_backtest_no_leakage_and_expanding_train():
    dev = dev_series()
    folds = make_folds(dev.index, 10, 28, 28, 180)
    seen = []

    def spy(train, horizon):
        seen.append((train.index.min(), train.index.max(), len(train)))
        return np.full(horizon, 100.0)

    run_backtest(dev, folds, {"spy": spy}, 28)
    assert len(seen) == 10
    for (first, last, n), f in zip(seen, folds):
        assert first == dev.index[0]
        assert last == f.train_end < f.test_start
        assert n == f.train_days
    assert max(last for _, last, _ in seen) < pd.Timestamp("2018-05-21")


def test_holdout_dates_never_reach_a_model():
    s = make_series()
    dev, hold = split_holdout(s, 90)
    folds = make_folds(dev.index, 10, 28, 28, 180)
    latest = []

    def spy(train, horizon):
        latest.append(train.index.max())
        return np.full(horizon, 100.0)

    _, preds = run_backtest(dev, folds, {"spy": spy}, 28)
    assert max(latest) < hold.index[0]
    assert preds["date"].max() < hold.index[0]


def test_one_failing_fold_does_not_stop_the_run():
    dev = dev_series()
    folds = make_folds(dev.index, 5, 28, 28, 180)

    def flaky(train, horizon):
        if len(train) == folds[1].train_days:
            raise RuntimeError("did not converge")
        return np.full(horizon, 100.0)

    metrics, _ = run_backtest(dev, folds, {"flaky": flaky, "steady": last_value}, 28)
    flaky_rows = metrics[metrics["model"] == "flaky"].sort_values("fold")
    assert list(flaky_rows["status"]) == ["ok", "failed", "ok", "ok", "ok"]
    assert "did not converge" in flaky_rows.iloc[1]["error"]
    assert (metrics[metrics["model"] == "steady"]["status"] == "ok").all()


@pytest.mark.parametrize("bad_output", [np.ones(5), np.full(28, np.nan)])
def test_bad_model_output_is_recorded_as_failure(bad_output):
    dev = dev_series()
    folds = make_folds(dev.index, 3, 28, 28, 180)
    metrics, preds = run_backtest(dev, folds, {"bad": lambda t, h: bad_output}, 28)
    assert (metrics["status"] == "failed").all()
    assert preds.empty


def test_model_cannot_change_the_input_series():
    dev = dev_series()
    before = dev.copy()
    folds = make_folds(dev.index, 3, 28, 28, 180)

    def vandal(train, horizon):
        train.iloc[:] = 0
        return np.full(horizon, 100.0)

    run_backtest(dev, folds, {"vandal": vandal}, 28)
    assert dev.equals(before)


def test_predictions_frame_shape_and_columns():
    dev = dev_series()
    folds = make_folds(dev.index, 4, 28, 28, 180)
    metrics, preds = run_backtest(dev, folds, {"a": last_value, "b": last_value}, 28)
    assert len(preds) == 2 * 4 * 28
    assert set(preds.columns) == {"model", "fold", "date", "y_true", "y_pred"}
    assert len(metrics) == 8


def test_run_backtest_rejects_nan_series_and_empty_models():
    dev = dev_series()
    folds = make_folds(dev.index, 3, 28, 28, 180)
    bad = dev.astype(float)
    bad.iloc[10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        run_backtest(bad, folds, {"a": last_value}, 28)
    with pytest.raises(ValueError, match="No models"):
        run_backtest(dev, folds, {}, 28)


def test_folds_outside_series_raise():
    dev = dev_series()
    folds = make_folds(dev.index, 3, 28, 28, 180)
    with pytest.raises(ValueError, match="outside"):
        run_backtest(dev.iloc[:-30], folds, {"a": last_value}, 28)


# ---- summarize ----
def test_summarize_excludes_failed_folds_and_counts_them():
    dev = dev_series()
    folds = make_folds(dev.index, 5, 28, 28, 180)

    def flaky(train, horizon):
        if len(train) == folds[0].train_days:
            raise RuntimeError("boom")
        return np.full(horizon, float(train.iloc[-1]))

    metrics, _ = run_backtest(dev, folds, {"flaky": flaky, "steady": last_value}, 28)
    summary = summarize(metrics)
    assert summary.loc["flaky", "n_ok"] == 4 and summary.loc["flaky", "n_failed"] == 1
    assert summary.loc["steady", "n_ok"] == 5 and summary.loc["steady", "n_failed"] == 0
    steady_mean = metrics[metrics["model"] == "steady"]["mae"].mean()
    assert summary.loc["steady", "mae"] == pytest.approx(steady_mean)


def test_summarize_model_that_always_fails():
    dev = dev_series()
    folds = make_folds(dev.index, 3, 28, 28, 180)

    def broken(train, horizon):
        raise RuntimeError("always")

    metrics, _ = run_backtest(dev, folds, {"broken": broken, "steady": last_value}, 28)
    summary = summarize(metrics)
    assert summary.loc["broken", "n_ok"] == 0 and summary.loc["broken", "n_failed"] == 3


# ---- fold_plan ----
def test_fold_plan_flags_black_friday_fold():
    cfg = {
        "forecast": {"holdout_days": 90, "n_folds": 10, "horizon_days": 28, "step_days": 28, "min_train_days": 180},
        "events": {"black_friday": "2017-11-24"},
    }
    table, info = fold_plan(make_series(), cfg)
    assert list(table.loc[table["contains_black_friday"], "fold"]) == [4]
    assert info["holdout"].startswith("2018-05-22 to 2018-08-19")