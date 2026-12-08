import numpy as np
import pandas as pd
import pytest

from src.metrics import all_metrics, bias, mae, mase, rmse, smape


def test_mae_and_rmse_known_values():
    y, p = [10, 20, 30], [12, 18, 33]
    assert mae(y, p) == pytest.approx((2 + 2 + 3) / 3)
    assert rmse(y, p) == pytest.approx(np.sqrt((4 + 4 + 9) / 3))


def test_bias_sign():
    assert bias([10, 10], [12, 14]) == pytest.approx(3.0)
    assert bias([10, 10], [8, 6]) == pytest.approx(-3.0)


def test_smape_known_value():
    # |100-50| / (100+50) = 1/3, times 200
    assert smape([100], [50]) == pytest.approx(200 / 3)


def test_smape_zero_actual_and_zero_forecast_is_zero_error():
    assert smape([0, 10], [0, 10]) == 0.0


def test_smape_zero_actual_nonzero_forecast_is_maximum():
    assert smape([0], [10]) == pytest.approx(200.0)


def test_mase_known_values():
    train = np.arange(1, 21, dtype=float)  # lag-1 diffs are 1, lag-7 diffs are 7
    assert mase([10, 11], [11, 13], train, m=1) == pytest.approx(1.5)
    assert mase([10, 11], [11, 13], train, m=7) == pytest.approx(1.5 / 7)


def test_mase_constant_training_data_raises():
    with pytest.raises(ValueError, match="scale is zero"):
        mase([1], [1], [5.0] * 20, m=7)


def test_mase_training_too_short_raises():
    with pytest.raises(ValueError, match="more than m"):
        mase([1], [1], [1.0, 2.0, 3.0], m=7)


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="Length mismatch"):
        mae([1, 2, 3], [1, 2])


def test_nan_raises():
    with pytest.raises(ValueError, match="finite"):
        rmse([1, 2], [1, np.nan])


def test_empty_raises():
    with pytest.raises(ValueError, match="Empty"):
        mae([], [])


def test_accepts_pandas_series():
    s = pd.Series([1.0, 2.0, 3.0])
    assert mae(s, s) == 0.0


def test_all_metrics_keys():
    out = all_metrics([10, 12], [11, 13], np.arange(1, 30, dtype=float), m=7)
    assert set(out) == {"mae", "rmse", "smape", "mase", "bias"}