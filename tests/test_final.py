import numpy as np
import pandas as pd
import pytest

from src.final import (
    CHOSEN,
    add_bounds,
    check_backtest,
    check_series,
    future_forecast,
    plot_final,
    run_holdout,
    score,
    to_markdown,
)
from src.stat_models import prophet_forecaster


def make_series(days=70):
    index = pd.date_range("2018-01-01", periods=days, freq="D")
    return pd.Series(np.arange(days, dtype=float) + 100, index=index)


def last_value(train, horizon):
    return np.full(horizon, train.iloc[-1])


MODELS = {CHOSEN: last_value, "seasonal_naive": last_value}


def make_calibration():
    return pd.DataFrame({"model": [CHOSEN, "seasonal_naive"] * 5, "y_true": 100.0, "y_pred": 100.0})


def test_blocks_see_only_the_past():
    series = make_series()
    out = run_holdout(series, MODELS, holdout_days=20, horizon=8, explosion_factor=5)
    one = out[out["model"] == CHOSEN]
    assert one.groupby("block").size().to_list() == [8, 8, 4]
    assert one["date"].to_list() == series.index[-20:].to_list()
    for _, block in one.groupby("block"):
        before = series.loc[: block["date"].iloc[0] - pd.Timedelta(days=1)]
        assert (block["y_pred"] == before.iloc[-1]).all()


@pytest.mark.parametrize("bad", [np.nan, 1e9])
def test_bad_forecast_stops_the_run(bad):
    models = {CHOSEN: lambda train, horizon: np.full(horizon, bad)}
    with pytest.raises(RuntimeError, match=CHOSEN):
        run_holdout(make_series(), models, 20, 8, 5)


def test_bounds_and_scores():
    series = make_series()
    holdout = run_holdout(series, MODELS, 20, 8, 5)
    bounded = add_bounds(holdout, make_calibration(), [0.8])
    assert np.allclose(bounded["lo_80"], bounded["y_pred"])
    scores = score(bounded, series.iloc[:-20], 7, [0.8])
    assert scores.loc[CHOSEN, "days"] == 20
    assert scores.loc[CHOSEN, "cov80"] == 0.0
    text = to_markdown(scores, bounded, [0.8])
    assert "**no**" in text
    assert "20 days in 3 blocks" in text
    with pytest.raises(ValueError, match="No calibration"):
        add_bounds(holdout, make_calibration().query("model == 'seasonal_naive'"), [0.8])


def test_future_forecast_and_plot(tmp_path):
    series = make_series()
    future = future_forecast(series, CHOSEN, last_value, make_calibration(), 28, [0.8], 5)
    assert len(future) == 28
    assert future["date"].iloc[0] == series.index[-1] + pd.Timedelta(days=1)
    holdout = add_bounds(run_holdout(series, MODELS, 20, 8, 5), make_calibration(), [0.8])
    path = tmp_path / "final.png"
    plot_final(holdout, future, 0.8, path)
    assert path.stat().st_size > 0


def test_series_checks():
    series = make_series()
    check_series(series)
    for bad in (series.drop(series.index[3]), series.where(series > 105), series - 200, series.iloc[0:0]):
        with pytest.raises(ValueError, match="series"):
            check_series(bad)


def test_backtest_must_match_the_series():
    dev = make_series(40)
    good = pd.DataFrame({"model": CHOSEN, "date": dev.index[-10:], "y_true": dev.iloc[-10:].to_numpy()})
    check_backtest(good, dev, [CHOSEN])
    with pytest.raises(ValueError, match="No backtest"):
        check_backtest(good, dev, ["lgbm_raw"])
    with pytest.raises(ValueError, match="ends"):
        check_backtest(good.iloc[:-1], dev, [CHOSEN])
    with pytest.raises(ValueError, match="differ"):
        check_backtest(good.assign(y_true=0.0), dev, [CHOSEN])


def test_real_prophet_model_can_be_saved_and_reloaded_smoke():
    pytest.importorskip("prophet")
    from prophet.serialize import model_from_json, model_to_json

    window = (pd.Timestamp("2017-11-24"), pd.Timestamp("2017-11-27"))
    fitted = []
    pred = prophet_forecaster(window, on_fit=fitted.append)(make_series(), 7)
    reloaded = model_from_json(model_to_json(fitted[-1]))
    future = reloaded.make_future_dataframe(periods=7, freq="D", include_history=False)
    assert np.allclose(np.expm1(reloaded.predict(future)["yhat"]), pred)