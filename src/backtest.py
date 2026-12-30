"""Rolling-origin backtest: fold builder, runner and summary. Never a random split.

Expanding training window. Each fold trains on every day before its test window and
forecasts the next `horizon` days. The final holdout is cut off before any fold is built.
"""
import logging
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.metrics import all_metrics

log = logging.getLogger(__name__)

ForecastFn = Callable[[pd.Series, int], np.ndarray]
METRIC_COLS = ["mae", "rmse", "smape", "mase", "bias"]


@dataclass(frozen=True)
class Fold:
    number: int
    train_end: pd.Timestamp  # last training day, inclusive
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    train_days: int


def _check_daily(index: pd.Index) -> None:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Series must have a DatetimeIndex")
    if len(index) < 2:
        raise ValueError("Series is too short")
    if not (index.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Series index must be continuous daily (no gaps, no duplicates, sorted)")


def split_holdout(series: pd.Series, holdout_days: int) -> tuple[pd.Series, pd.Series]:
    """Cut the last `holdout_days` off. Returns (development, holdout)."""
    if holdout_days < 1 or holdout_days >= len(series):
        raise ValueError(f"holdout_days={holdout_days} must be between 1 and {len(series) - 1}")
    return series.iloc[:-holdout_days], series.iloc[-holdout_days:]


def make_folds(index: pd.DatetimeIndex, n_folds: int, horizon: int, step: int, min_train_days: int) -> list[Fold]:
    """The last fold's test window ends on the last day of `index`; earlier folds step back by `step` days."""
    for name, value in (("n_folds", n_folds), ("horizon", horizon), ("step", step), ("min_train_days", min_train_days)):
        if value < 1:
            raise ValueError(f"{name} must be at least 1, got {value}")
    _check_daily(index)
    first, last = index[0], index[-1]
    folds = []
    for i in range(n_folds):
        test_end = last - pd.Timedelta(days=(n_folds - 1 - i) * step)
        test_start = test_end - pd.Timedelta(days=horizon - 1)
        train_days = (test_start - first).days
        if train_days < min_train_days:
            raise ValueError(
                f"Fold {i + 1} would have only {train_days} training days (min_train_days={min_train_days}). "
                "Reduce n_folds, horizon_days or step_days, or lower min_train_days."
            )
        folds.append(Fold(i + 1, test_start - pd.Timedelta(days=1), test_start, test_end, train_days))
    return folds


def run_backtest(
    series: pd.Series,
    folds: list[Fold],
    models: dict[str, ForecastFn],
    horizon: int,
    seasonal_period: int = 7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every model on every fold. A failing model is recorded and does not stop the others.

    Returns (metrics per model and fold, daily predictions)."""
    _check_daily(series.index)
    if series.isna().any():
        raise ValueError("Series contains NaN")
    if not models:
        raise ValueError("No models given")
    if not folds:
        raise ValueError("No folds given")
    if folds[0].test_start <= series.index[0] or folds[-1].test_end > series.index[-1]:
        raise ValueError("Folds fall outside the series")

    metric_rows, pred_frames = [], []
    for fold in folds:
        train = series.loc[: fold.train_end]
        test = series.loc[fold.test_start: fold.test_end]
        if len(test) != horizon:
            raise ValueError(f"Fold {fold.number}: test window has {len(test)} days, expected {horizon}")
        if train.index.max() >= test.index.min():
            raise ValueError(f"Fold {fold.number}: training data reaches the test window (leakage)")
        for name, fn in models.items():
            row = {
                "model": name, "fold": fold.number, "test_start": fold.test_start, "test_end": fold.test_end,
                "train_days": fold.train_days, "status": "ok", "error": "", **dict.fromkeys(METRIC_COLS, np.nan),
            }
            try:
                pred = np.asarray(fn(train.copy(), horizon), dtype=float)
                if pred.shape != (horizon,) or not np.isfinite(pred).all():
                    raise ValueError(f"model returned shape {pred.shape} or non-finite values, expected ({horizon},) finite")
                row.update(all_metrics(test.to_numpy(), pred, train.to_numpy(), seasonal_period))
                pred_frames.append(pd.DataFrame({
                    "model": name, "fold": fold.number, "date": test.index,
                    "y_true": test.to_numpy(), "y_pred": pred,
                }))
            # A broad catch is deliberate: one bad model or fold must not stop the whole backtest.
            except Exception as exc:  # noqa: BLE001
                log.warning("Model %s failed on fold %d: %s", name, fold.number, exc)
                row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    predictions = (
        pd.concat(pred_frames, ignore_index=True)
        if pred_frames
        else pd.DataFrame(columns=["model", "fold", "date", "y_true", "y_pred"])
    )
    return metrics, predictions


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """Mean of each metric over the successful folds, plus how many folds worked and failed per model."""
    ok = metrics[metrics["status"] == "ok"]
    out = pd.DataFrame(index=sorted(metrics["model"].unique()))
    out[METRIC_COLS] = ok.groupby("model")[METRIC_COLS].mean()
    out["n_ok"] = ok.groupby("model").size()
    out["n_failed"] = metrics[metrics["status"] == "failed"].groupby("model").size()
    out[["n_ok", "n_failed"]] = out[["n_ok", "n_failed"]].fillna(0).astype(int)
    return out.sort_values("mase")


def fold_plan(series: pd.Series, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Describe the holdout and the folds for a series, for the README and for checking."""
    f = cfg["forecast"]
    dev, hold = split_holdout(series, f["holdout_days"])
    folds = make_folds(dev.index, f["n_folds"], f["horizon_days"], f["step_days"], f["min_train_days"])
    bf = pd.Timestamp(cfg["events"]["black_friday"])
    table = pd.DataFrame([{
        "fold": x.number, "train_days": x.train_days,
        "test_start": x.test_start.date(), "test_end": x.test_end.date(),
        "contains_black_friday": bool(x.test_start <= bf <= x.test_end),
    } for x in folds])
    info = {
        "series": f"{series.index[0].date()} to {series.index[-1].date()} ({len(series)} days)",
        "development": f"{dev.index[0].date()} to {dev.index[-1].date()} ({len(dev)} days)",
        "holdout": f"{hold.index[0].date()} to {hold.index[-1].date()} ({len(hold)} days)",
    }
    return table, info


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    path = ROOT / cfg["paths"]["processed_data"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data")
    series = pd.read_parquet(path)["orders"]
    table, info = fold_plan(series, cfg)
    for k, v in info.items():
        log.info(f"{k:12s}{v}")
    log.info(table.to_string(index=False))


if __name__ == "__main__":
    main()