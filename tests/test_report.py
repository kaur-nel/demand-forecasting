import pandas as pd
import pytest

from src.report import (
    add_coverage,
    build_comparison,
    check_inputs,
    fold_scales,
    role,
    to_markdown,
)

WINDOW = (pd.Timestamp("2017-01-02"), pd.Timestamp("2017-01-02"))
SCALES = {1: 2.0, 2: 4.0}
ERRORS = {"seasonal_naive": 4.0, "seasonal_avg_4w": 3.0, "prophet_log": 2.0}


def make_data():
    preds, metrics = [], []
    for model, err in ERRORS.items():
        for fold, first in ((1, "2017-01-01"), (2, "2017-01-03")):
            for i, date in enumerate(pd.date_range(first, periods=2)):
                # the second day of fold 1 is the "Black Friday" day, with a much larger error
                e = 10 * err if (fold, i) == (1, 1) else err
                preds.append({"model": model, "fold": fold, "date": date, "y_true": 100.0, "y_pred": 100.0 + e})
            mae = (err + (10 * err if fold == 1 else err)) / 2
            metrics.append({"model": model, "fold": fold, "status": "ok", "mae": mae,
                            "mase": mae / SCALES[fold], "used_fallback": False})
    return pd.DataFrame(metrics), pd.DataFrame(preds)


def test_roles():
    assert role("naive") == "baseline"
    assert role("prophet_log") == "candidate"
    assert role("prophet_raw") == "diagnostic"
    assert role("lgbm_ratio_median") == "ablation"


def test_scales_recovered():
    metrics, _ = make_data()
    assert fold_scales(metrics).to_dict() == pytest.approx(SCALES)


def test_views_drop_the_right_rows():
    table = build_comparison(*make_data(), WINDOW, holiday_folds=[1])
    row = table.loc["prophet_log"]
    assert row["mae_all"] == pytest.approx(6.5)
    assert row["mae_no_bf_days"] == pytest.approx(2.0)
    assert row["mase_no_bf_days"] == pytest.approx((2 / 2 + 2 / 4) / 2)
    assert row["mase_no_holiday_folds"] == pytest.approx(0.5)
    assert table.index[0] == "prophet_log"
    assert row["beats_bars_all"] == "yes"
    assert table.loc["seasonal_naive", "beats_bars_all"] == "-"


@pytest.mark.parametrize(("change", "message"), [
    (lambda m, p: (m.drop(columns="mase"), p), "Missing columns"),
    (lambda m, p: (m.iloc[0:0], p), "No metrics"),
    (lambda m, p: (m, p.iloc[0:0]), "No predictions"),
    (lambda m, p: (m.assign(status="failed"), p), "Failed"),
    (lambda m, p: (pd.concat([m, m.head(1)]), p), "Duplicate model/fold rows"),
    (lambda m, p: (m, pd.concat([p, p.head(1)])), "Duplicate model/fold/date"),
    (lambda m, p: (m.iloc[1:], p), "differ in model/fold"),
    (lambda m, p: (m, p.iloc[1:]), "same fold dates"),
    (lambda m, p: (m, p.assign(y_true=range(len(p)))), "disagree"),
])
def test_bad_inputs(change, message):
    with pytest.raises(ValueError, match=message):
        check_inputs(*change(*make_data()))


def test_mixed_runs_are_rejected():
    metrics, preds = make_data()
    metrics.loc[0, "mase"] *= 2
    with pytest.raises(ValueError, match="different MASE scales"):
        build_comparison(metrics, preds, WINDOW, [1])


def test_stale_predictions_are_rejected():
    metrics, preds = make_data()
    preds.loc[0, "y_pred"] += 5
    with pytest.raises(ValueError, match="reproduce"):
        build_comparison(metrics, preds, WINDOW, [1])


def test_zero_scale_is_rejected():
    metrics, _ = make_data()
    metrics.loc[metrics["fold"] == 1, "mase"] = 0.0
    with pytest.raises(ValueError, match="Cannot recover"):
        fold_scales(metrics)


def test_coverage_and_markdown():
    metrics, preds = make_data()
    table = build_comparison(metrics, preds, WINDOW, [1])
    intervals = preds.assign(lo_80=preds["y_pred"] - 5, hi_80=preds["y_pred"] + 5)
    out = add_coverage(table, intervals, 0.80, [1])
    assert out.loc["prophet_log", "cov80_calibrated"] == pytest.approx(0.75)
    assert out.loc["prophet_log", "cov80_ordinary"] == pytest.approx(1.0)
    text = to_markdown(out, 0.80, WINDOW, [1])
    assert "| prophet_log | candidate |" in text
    assert "| yes / yes / yes |" in text
    with pytest.raises(ValueError, match="No intervals"):
        add_coverage(table, intervals[intervals["model"] != "prophet_log"], 0.80, [1])