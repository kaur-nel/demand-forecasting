import numpy as np
import pandas as pd
import pytest

from src.intervals import (
    add_horizon,
    add_intervals,
    coverage_by,
    holiday_folds_from_predictions,
    interval_score,
    load_predictions,
    summarize_level,
    validate_predictions,
)


def make_preds(n_folds=10, horizon=28, seed=0, sigma=0.15, models=("a", "b"), start="2017-08-15") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for m_i, model in enumerate(models):
        for k in range(1, n_folds + 1):
            dates = pd.date_range(pd.Timestamp(start) + pd.Timedelta(days=(k - 1) * horizon), periods=horizon)
            pred = 100.0 + 10 * m_i + 5 * np.sin(np.arange(horizon))
            actual = np.expm1(np.log1p(pred) + rng.normal(0, sigma, horizon))
            rows.append(pd.DataFrame({"model": model, "fold": k, "date": dates, "y_true": actual, "y_pred": pred}))
    return pd.concat(rows, ignore_index=True)


# ---- validation ----
def test_validate_predictions_errors():
    ok = make_preds(3)
    validate_predictions(ok)
    with pytest.raises(ValueError, match="Missing columns"):
        validate_predictions(ok.drop(columns="y_pred"))
    with pytest.raises(ValueError, match="No predictions"):
        validate_predictions(ok.iloc[0:0])
    bad = ok.copy()
    bad.loc[0, "y_true"] = np.nan
    with pytest.raises(ValueError, match="finite"):
        validate_predictions(bad)
    neg = ok.copy()
    neg.loc[0, "y_pred"] = -1.0
    with pytest.raises(ValueError, match="non-negative"):
        validate_predictions(neg)


def test_add_horizon_counts_from_one_per_model_and_fold():
    out = add_horizon(make_preds(2, horizon=5).sample(frac=1, random_state=1))
    assert out.groupby(["model", "fold"])["horizon"].apply(list).map(lambda x: x == [1, 2, 3, 4, 5]).all()


def test_bad_arguments_are_rejected():
    preds = make_preds(5)
    with pytest.raises(ValueError, match="levels"):
        add_intervals(preds, [1.2], 3)
    with pytest.raises(ValueError, match="levels"):
        add_intervals(preds, [], 3)
    with pytest.raises(ValueError, match="min_calibration_folds"):
        add_intervals(preds, [0.8], 0)
    with pytest.raises(ValueError, match="No fold has"):
        add_intervals(make_preds(3), [0.8], 3)


# ---- the interval method ----
def test_only_folds_with_enough_history_get_intervals():
    iv = add_intervals(make_preds(10), [0.8, 0.95], 3)
    assert sorted(iv["fold"].unique()) == [4, 5, 6, 7, 8, 9, 10]
    assert {"lo_80", "hi_80", "lo_95", "hi_95", "n_calibration"} <= set(iv.columns)
    assert iv.groupby("fold")["n_calibration"].first().tolist() == [84, 112, 140, 168, 196, 224, 252]


def test_intervals_are_ordered_nested_and_non_negative():
    iv = add_intervals(make_preds(10), [0.8, 0.95], 3)
    assert (iv["lo_80"] >= 0).all() and (iv["lo_95"] >= 0).all()
    assert (iv["lo_95"] <= iv["lo_80"]).all() and (iv["lo_80"] <= iv["hi_80"]).all() and (iv["hi_80"] <= iv["hi_95"]).all()


def test_offsets_are_the_quantiles_of_earlier_fold_residuals():
    preds = make_preds(5, seed=3, models=("a",))
    iv = add_intervals(preds, [0.8], 3)
    earlier = preds[preds["fold"] <= 3]
    resid = np.log1p(earlier["y_true"]) - np.log1p(earlier["y_pred"])
    q_lo, q_hi = np.quantile(resid, [0.1, 0.9])
    fold4 = iv[iv["fold"] == 4].sort_values("date")
    expected_hi = np.expm1(np.log1p(fold4["y_pred"]) + q_hi)
    expected_lo = np.clip(np.expm1(np.log1p(fold4["y_pred"]) + q_lo), 0, None)
    assert np.allclose(fold4["hi_80"], expected_hi) and np.allclose(fold4["lo_80"], expected_lo)


def test_a_folds_interval_ignores_its_own_and_later_errors_but_uses_earlier_ones():
    preds = make_preds(8, seed=5)
    base = add_intervals(preds, [0.8], 3)

    later = preds.copy()
    later.loc[later["fold"] >= 5, "y_true"] *= 9.0  # change fold 5 and everything after it
    changed = add_intervals(later, [0.8], 3)
    for fold in (4, 5):  # folds 4 and 5 only calibrate on folds before the change
        a = base[base["fold"] == fold].reset_index(drop=True)[["lo_80", "hi_80"]]
        b = changed[changed["fold"] == fold].reset_index(drop=True)[["lo_80", "hi_80"]]
        pd.testing.assert_frame_equal(a, b)
    a6 = base[base["fold"] == 6]["hi_80"].to_numpy()
    b6 = changed[changed["fold"] == 6]["hi_80"].to_numpy()
    assert not np.allclose(a6, b6)  # fold 6 does use fold 5's errors


def test_each_model_is_calibrated_on_its_own_errors():
    preds = make_preds(6, models=("steady", "noisy"))
    noisy = preds["model"] == "noisy"
    preds.loc[noisy, "y_true"] = preds.loc[noisy, "y_pred"] * np.where(preds.loc[noisy, "fold"] % 2 == 0, 3.0, 0.3)
    iv = add_intervals(preds, [0.8], 3)
    width = iv.assign(w=iv["hi_80"] - iv["lo_80"]).groupby("model")["w"].mean()
    assert width["noisy"] > 5 * width["steady"]


def test_zero_forecasts_and_zero_actuals_are_handled():
    preds = make_preds(5, models=("z",))
    preds.loc[preds["fold"] == 4, "y_pred"] = 0.0
    preds.loc[preds["fold"] == 2, "y_true"] = 0.0
    iv = add_intervals(preds, [0.8], 3)
    assert np.isfinite(iv[["lo_80", "hi_80"]].to_numpy()).all() and (iv["lo_80"] >= 0).all()


# ---- coverage ----
def test_coverage_is_close_to_nominal_when_errors_are_stationary():
    preds = make_preds(10, seed=11, sigma=0.2, models=("a", "b", "c"))
    iv = add_intervals(preds, [0.8, 0.95], 3)
    for level, low, high in ((0.8, 0.70, 0.90), (0.95, 0.88, 1.0)):
        cov = summarize_level(iv, level)["coverage"]
        assert ((cov >= low) & (cov <= high)).all(), cov


def test_coverage_collapses_when_the_error_scale_jumps():
    preds = make_preds(8, seed=2, sigma=0.05, models=("a",))
    last = preds["fold"] == 8
    preds.loc[last, "y_true"] = preds.loc[last, "y_pred"] * 4.0  # a surge no earlier fold had
    iv = add_intervals(preds, [0.8], 3)
    assert summarize_level(iv[iv["fold"] == 8], 0.8).loc["a", "coverage"] == 0.0


def test_interval_score_known_values():
    y = np.array([5.0, 12.0, 0.0])
    lo, hi = np.array([4.0, 4.0, 4.0]), np.array([10.0, 10.0, 10.0])
    # width 6; no miss; miss above by 2 -> + 2/0.2 * 2 = 20; miss below by 4 -> + 2/0.2 * 4 = 40
    assert np.allclose(interval_score(y, lo, hi, 0.8), [6.0, 26.0, 46.0])


def test_summarize_and_breakdowns_have_the_expected_shape():
    iv = add_intervals(make_preds(10), [0.8], 3)
    table = summarize_level(iv, 0.8)
    assert set(table.columns) == {"n", "coverage", "width", "rel_width", "score"}
    assert (table["n"] == 7 * 28).all() and table["coverage"].between(0, 1).all()
    by_fold = coverage_by(iv, 0.8, "fold")
    by_week = coverage_by(iv, 0.8, "week")
    assert list(by_fold.index) == [4, 5, 6, 7, 8, 9, 10] and list(by_week.index) == [1, 2, 3, 4]
    assert set(by_fold.columns) == {"a", "b"}


def test_holiday_folds_from_predictions():
    preds = make_preds(10)  # fold 4 covers 2017-11-07 .. 2017-12-04
    assert holiday_folds_from_predictions(preds, pd.Timestamp("2017-11-24")) == [4, 5, 6]
    assert holiday_folds_from_predictions(preds, pd.Timestamp("2030-01-01")) == []


# ---- reading the predictions file ----
def test_load_predictions_parses_a_file_with_mixed_date_formats(tmp_path):
    preds = make_preds(2, horizon=3, models=("a",))
    text = preds.assign(date=preds["date"].dt.strftime("%Y-%m-%d"))
    text.loc[text.index[3:], "date"] = preds["date"].iloc[3:].dt.strftime("%Y-%m-%d 00:00:00")  # second format
    path = tmp_path / "mixed.csv"
    text.to_csv(path, index=False)
    out = load_predictions(path)
    assert pd.api.types.is_datetime64_any_dtype(out["date"])
    assert out["date"].tolist() == preds["date"].tolist()


def test_load_predictions_rejects_bad_files(tmp_path):
    bad_dates = make_preds(1, horizon=2, models=("a",)).assign(date=["2017-08-15", "not a date"])
    path = tmp_path / "bad.csv"
    bad_dates.to_csv(path, index=False)
    with pytest.raises(ValueError, match="unparseable"):
        load_predictions(path)
    make_preds(1, horizon=2, models=("a",)).drop(columns="fold").to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing columns"):
        load_predictions(path)