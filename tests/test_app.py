import pandas as pd
import pytest

pytest.importorskip("streamlit")

from src.app import chart_frame, find_forecasts, holdout_row


def test_forecast_files_and_holdout(tmp_path):
    assert find_forecasts(tmp_path) == {}
    assert holdout_row(tmp_path, "prophet_log") is None
    (tmp_path / "forecast_28d.csv").write_text("x\n")
    (tmp_path / "other.csv").write_text("x\n")
    assert list(find_forecasts(tmp_path)) == ["forecast_28d"]
    (tmp_path / "holdout_metrics.csv").write_text("model,mae,cov80\nprophet_log,67.2,0.5\n")
    assert holdout_row(tmp_path, "prophet_log")["cov80"] == 0.5
    assert holdout_row(tmp_path, "naive") is None


def test_chart_frame():
    history = pd.Series(1.0, index=pd.date_range("2018-01-01", periods=200))
    forecast = pd.DataFrame({"date": pd.date_range("2018-07-20", periods=3), "y_pred": 2.0})
    frame = chart_frame(history, forecast)
    assert list(frame.columns) == ["actual", "forecast"]
    assert len(frame) == 123