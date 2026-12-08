"""Forecast accuracy metrics. All inputs are on the original (orders) scale."""
import numpy as np


def _prepare(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(y_true, dtype=float)
    b = np.asarray(y_pred, dtype=float)
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("y_true and y_pred must be 1-D")
    if a.shape != b.shape:
        raise ValueError(f"Length mismatch: y_true has {a.size} values, y_pred has {b.size}")
    if a.size == 0:
        raise ValueError("Empty input")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("y_true and y_pred must be finite (no NaN or inf)")
    return a, b


def mae(y_true, y_pred) -> float:
    a, b = _prepare(y_true, y_pred)
    return float(np.mean(np.abs(a - b)))


def rmse(y_true, y_pred) -> float:
    a, b = _prepare(y_true, y_pred)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def bias(y_true, y_pred) -> float:
    """Mean error, prediction minus actual. Positive means over-forecasting."""
    a, b = _prepare(y_true, y_pred)
    return float(np.mean(b - a))


def smape(y_true, y_pred) -> float:
    """Symmetric MAPE in percent, range 0 to 200. A day with actual and forecast both 0 counts as 0 error."""
    a, b = _prepare(y_true, y_pred)
    denom = np.abs(a) + np.abs(b)
    terms = np.divide(np.abs(a - b), denom, out=np.zeros_like(denom), where=denom != 0)
    return float(200.0 * np.mean(terms))


def mase(y_true, y_pred, y_train, m: int = 7) -> float:
    """MAE divided by the in-sample MAE of a lag-m naive forecast on the training data.
    Below 1 means better than that naive forecast measured in-sample."""
    a, b = _prepare(y_true, y_pred)
    if m < 1:
        raise ValueError("m must be at least 1")
    t = np.asarray(y_train, dtype=float)
    if t.ndim != 1 or t.size <= m:
        raise ValueError(f"y_train needs more than m={m} values")
    if not np.isfinite(t).all():
        raise ValueError("y_train must be finite")
    scale = float(np.mean(np.abs(t[m:] - t[:-m])))
    if scale == 0:
        raise ValueError("MASE scale is zero (training data is constant at lag m)")
    return float(np.mean(np.abs(a - b)) / scale)


def all_metrics(y_true, y_pred, y_train, m: int = 7) -> dict:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "smape": smape(y_true, y_pred),
        "mase": mase(y_true, y_pred, y_train, m),
        "bias": bias(y_true, y_pred),
    }