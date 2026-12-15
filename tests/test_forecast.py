import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.forecast import load_calibration, make_forecast, parse_args


def make_series(days=60):
    index = pd.date_range("2018-01-01", periods=days, freq="D")
    return pd.Series(100 + 10 * (index.day_of_dweek.to_numpy() < 5), index=index, dtype=float)


def make_calibration():
    return pd.DataFrame({"model": "seasonal_avg_4w", "y_true": [90.0, 110.0], "y_pred": [100.0, 100.0]})


def test_forecast_with_intervals():
    series = make_series()
    out = make_forecast(series, load_config(), "seasonal_avg_4w", 14, make_calibration())
    assert len(out) == 14
    assert out["date"].iloc[0] == series.index[-1] + pd.Timedelta(days=1)
    assert (out["lo_80"] <= out["y_pred"]).all()
    assert (out["hi_80"] >= out["y_pred"]).all()


def test_without_residuals_there_are_no_intervals():
    out = make_forecast(make_series(), load_config(), "seasonal_avg_4w", 7, None)
    assert "lo_80" not in out.columns


def test_short_history_falls_back_to_naive():
    series = make_series(5)
    out = make_forecast(series, load_config(), "prophet_log", 3, make_calibration())
    assert np.allclose(out["y_pred"], series.iloc[-1])
    assert "shorter" in out["fallback_reason"].iloc[0]
    assert "lo_80" not in out.columns


@pytest.mark.parametrize(("model", "horizon", "message"), [
    ("prophet_log", 0, "horizon"),
    ("prophet_log", 29, "horizon"),
    ("lgbm_raw", 7, "model"),
])
def test_bad_requests(model, horizon, message):
    with pytest.raises(ValueError, match=message):
        make_forecast(make_series(), load_config(), model, horizon, None)


def test_arguments():
    cfg = load_config()
    args = parse_args([], cfg)
    assert (args.series, args.horizon, args.model) == ("orders", 28, "prophet_log")
    with pytest.raises(SystemExit):
        parse_args(["--series", "revenue"], cfg)


def test_calibration_files(tmp_path):
    assert load_calibration(tmp_path, "seasonal_avg_4w") is None
    rows = make_calibration().assign(fold=1, date="2018-01-01")
    rows.to_csv(tmp_path / "combined_predictions.csv", index=False)
    rows.rename(columns={"fold": "block"}).to_csv(tmp_path / "holdout_predictions.csv", index=False)
    assert len(load_calibration(tmp_path, "seasonal_avg_4w")) == 4
    assert load_calibration(tmp_path, "prophet_log") is None