"""Baseline forecasters and a command that runs them through the rolling backtest.

Every forecaster has the signature (train: pd.Series, horizon: int) -> np.ndarray,
and uses nothing but the training series it is given.
"""
import logging
from functools import partial

import numpy as np
import pandas as pd

from src.backtest import (
    Fold,
    ForecastFn,
    make_folds,
    run_backtest,
    split_holdout,
    summarize,
)
from src.config import ROOT, load_config

log = logging.getLogger(__name__)


def _validate(train: pd.Series, horizon: int) -> np.ndarray:
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    values = np.asarray(train, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("train must be a non-empty 1-D series")
    if not np.isfinite(values).all():
        raise ValueError("train contains NaN or inf")
    return values


def naive(train: pd.Series, horizon: int) -> np.ndarray:
    """Repeat the last observed day."""
    values = _validate(train, horizon)
    return np.full(horizon, values[-1])


def seasonal_naive(train: pd.Series, horizon: int, m: int = 7) -> np.ndarray:
    """Repeat the last m days, so each forecast day copies the same weekday of the last week.
    With fewer than m training days it falls back to the naive forecast."""
    values = _validate(train, horizon)
    if values.size < m:
        return naive(train, horizon)
    last_cycle = values[-m:]
    return last_cycle[np.arange(horizon) % m]


def moving_average(train: pd.Series, horizon: int, window: int = 28) -> np.ndarray:
    """Flat forecast: the mean of the last `window` days (or all days if fewer)."""
    values = _validate(train, horizon)
    return np.full(horizon, values[-window:].mean())


def seasonal_average(train: pd.Series, horizon: int, m: int = 7, weeks: int = 4) -> np.ndarray:
    """Each forecast day gets the mean of the same weekday over the last `weeks` weeks.
    With fewer full weeks it uses the weeks it has; with less than one week it falls back to naive."""
    values = _validate(train, horizon)
    k = min(weeks, values.size // m)
    if k == 0:
        return naive(train, horizon)
    cycles = values[-k * m:].reshape(k, m)
    return cycles.mean(axis=0)[np.arange(horizon) % m]


def make_baselines(seasonal_period: int = 7, ma_window: int = 28, seasonal_weeks: int = 4) -> dict[str, ForecastFn]:
    return {
        "naive": naive,
        "seasonal_naive": partial(seasonal_naive, m=seasonal_period),
        f"moving_average_{ma_window}": partial(moving_average, window=ma_window),
        f"seasonal_avg_{seasonal_weeks}w": partial(seasonal_average, m=seasonal_period, weeks=seasonal_weeks),
    }


def run_baselines(series: pd.Series, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[Fold]]:
    """Run all baselines through the rolling backtest on the development part of the series."""
    f = cfg["forecast"]
    dev, _ = split_holdout(series, f["holdout_days"])
    folds = make_folds(dev.index, f["n_folds"], f["horizon_days"], f["step_days"], f["min_train_days"])
    models = make_baselines(f["seasonal_period"])
    metrics, preds = run_backtest(dev, folds, models, f["horizon_days"], f["seasonal_period"])
    return metrics, preds, folds


def black_friday_folds(folds: list[Fold], cfg: dict) -> list[int]:
    bf = pd.Timestamp(cfg["events"]["black_friday"])
    return [x.number for x in folds if x.test_start <= bf <= x.test_end]


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    path = ROOT / cfg["paths"]["processed_data"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data")
    series = pd.read_parquet(path)["orders"]

    metrics, preds, folds = run_baselines(series, cfg)
    bf_folds = black_friday_folds(folds, cfg)

    out_dir = ROOT / cfg["paths"]["outputs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "baseline_metrics.csv", index=False)
    preds.to_csv(out_dir / "baseline_predictions.csv", index=False)

    pd.set_option("display.width", 160)
    log.info(f"Failed model-fold runs: {int((metrics['status'] == 'failed').sum())} of {len(metrics)}\n")
    log.info("Mean over all folds (sorted by MASE):")
    log.info(summarize(metrics).round(3).to_string())
    log.info(f"\nMean excluding the fold(s) that contain Black Friday {bf_folds} (fold-level exclusion only):")
    log.info(summarize(metrics[~metrics["fold"].isin(bf_folds)]).round(3).to_string())
    for col in ("mae", "bias"):
        log.info(f"\n{col.upper()} per fold:")
        log.info(metrics.pivot(index="fold", columns="model", values=col).round(1).to_string())
    log.info(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()