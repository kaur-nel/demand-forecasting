import pandas as pd
import pytest

from src.readme import (
    BLOCKS,
    adjustment_block,
    backtest_block,
    facts_block,
    fill,
    holdout_block,
    recommendation_block,
    sequence_block,
)


def make_metrics(chosen_mae=60.0, other_mae=50.0):
    return pd.DataFrame(
        {"mae": [chosen_mae, other_mae, 70.0], "mase": [2.0, 1.8, 2.1], "cov80": [0.5, 0.6, 0.6], "cov95": [0.8, 0.9, 0.9]},
        index=pd.Index(["prophet_log", "seasonal_avg_4w", "seasonal_naive"], name="model"))


def make_holdout():
    return pd.DataFrame({"model": "prophet_log", "date": pd.date_range("2018-05-22", periods=4),
                         "y_true": [100.0, 200.0, 300.0, 200.0]})


def make_comparison():
    return pd.DataFrame(
        {"role": ["candidate", "baseline", "diagnostic"], "mase_all": [1.6, 1.8, 1.7], "mase_no_bf_days": [1.3, 1.5, 1.4],
         "mase_no_holiday_folds": [0.9, 0.85, 0.9], "cov80_ordinary": [0.9, 0.95, 0.9]},
        index=pd.Index(["prophet_log", "seasonal_avg_4w", "prophet_raw"], name="model"))


def test_recommendation_when_the_chosen_model_is_not_best():
    text = recommendation_block(make_metrics(), make_holdout(), 28)
    assert "`seasonal_avg_4w` had the lowest holdout error (50.0 vs 60.0" in text
    assert "not a tested selection" in text
    assert "next 28 days" in text
    assert "`prophet_log` 60.0 (30%); `seasonal_avg_4w` 50.0 (25%); `seasonal_naive` 70.0 (35%)" in text
    assert "**yes**" in text


def test_recommendation_when_the_chosen_model_is_best():
    text = recommendation_block(make_metrics(chosen_mae=40.0), make_holdout(), 28)
    assert "also had the lowest holdout error" in text
    assert "not a tested selection" not in text


def test_recommendation_bad_inputs():
    with pytest.raises(ValueError, match="missing"):
        recommendation_block(make_metrics().drop("seasonal_naive"), make_holdout(), 28)
    with pytest.raises(ValueError, match="positive"):
        recommendation_block(make_metrics(), make_holdout().assign(y_true=0.0), 28)


def test_tables_and_facts():
    assert backtest_block(make_comparison()).count("|") > 10
    assert "prophet_raw" not in backtest_block(make_comparison())
    assert "| `seasonal_avg_4w` | 50.0 | 1.800 | 0.60 | 0.90 |" in holdout_block(make_metrics())
    series = pd.Series(1.0, index=pd.date_range("2017-01-30", periods=10))
    text = facts_block(series, 10, pd.Series(pd.date_range("2017-08-15", periods=3)), make_holdout(), make_comparison(), 28)
    assert "10 days of orders, 2017-01-30 to 2017-02-08" in text
    assert "10 rolling-origin folds of 28 days" in text
    assert "1 candidates, 1 baselines, 1 diagnostics or ablations" in text


def test_fill_is_idempotent_and_strict():
    template = "\n".join(f"<!-- BEGIN:{n} -->\nold\n<!-- END:{n} -->" for n in BLOCKS) + "\nkeep me"
    blocks = {n: f"new {n}" for n in BLOCKS}
    once = fill(template, blocks)
    assert "\nold\n" not in once
    assert "new facts" in once
    assert once.endswith("keep me")
    assert fill(once, blocks) == once
    with pytest.raises(ValueError, match="exactly one"):
        fill("no markers here", blocks)
    with pytest.raises(ValueError, match="exactly one"):
        fill(template + template, blocks)

def test_adjustment_and_sequence_blocks():
    table = pd.DataFrame({"mase_all": [2.1, 1.7, 1.6, 1.65, 2.0, 1.8, 1.83, 1.81],
                          "mase_no_holiday_folds": [0.8, 0.9, 0.9, 0.9, 0.9, 0.9, 1.1, 0.8]},
                         index=["lgbm_ratio", "lgbm_raw", "prophet_log", "prophet_raw", "sarima_log", "sarima_raw",
                                "nbeats_mlp", "seasonal_avg_4w"])
    text = adjustment_block(table)
    assert "2.100 vs 1.700 (hurt) | 0.800 vs 0.900 (helped)" in text
    assert "(no change)" in text
    seq = sequence_block(table, pd.DataFrame({"mase": [1.7, 1.9]}))
    assert "1.830" in seq and "worse" in seq and "1.700 to 1.900" in seq
