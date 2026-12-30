"""Command-line forecast: python -m src.forecast --series orders --horizon 28

Fits the model on the whole processed series and writes outputs/forecast_<model>_<horizon>d.csv.
If the model cannot be used (short history, an error, an unusable result), seasonal_avg_4w is used
instead (naive when there is less than a week of data) and the file says so. Intervals come from the
saved backtest and holdout residuals; without them, or after a fallback, none are written.
"""
import argparse
import logging

import pandas as pd

from src.baselines import make_baselines
from src.config import ROOT, load_config
from src.final import add_bounds, check_series
from src.stat_models import parse_window, prophet_forecaster, with_fallback

log = logging.getLogger(__name__)

MODELS = ("prophet_log", "seasonal_avg_4w")
RESIDUAL_FILES = ("combined_predictions.csv", "holdout_predictions.csv")


def load_calibration(out_dir, model: str) -> pd.DataFrame | None:
    """Past actuals and forecasts of `model`, from whichever saved files exist."""
    # The two files differ (folds vs blocks); only the columns both have are needed.
    frames = [pd.read_csv(out_dir / name, usecols=["model", "y_true", "y_pred"])
              for name in RESIDUAL_FILES if (out_dir / name).exists()]
    if not frames:
        return None
    past = pd.concat(frames, ignore_index=True)
    past = past[past["model"] == model]
    return None if past.empty else past


def make_forecast(series: pd.Series, cfg: dict, model: str, horizon: int,
                  calibration: pd.DataFrame | None) -> pd.DataFrame:
    check_series(series)
    longest = cfg["forecast"]["horizon_days"]
    if not 1 <= horizon <= longest:
        raise ValueError(f"horizon must be between 1 and {longest} (the longest reach that was backtested)")
    if model not in MODELS:
        raise ValueError(f"model must be one of {list(MODELS)}, got {model!r}")

    baselines = make_baselines(cfg["forecast"]["seasonal_period"])
    pro = cfg["models"]["prophet"]
    events: list[dict] = []
    if model == "prophet_log":
        primary = prophet_forecaster(
            parse_window(cfg), changepoint_prior_scale=pro["changepoint_prior_scale"],
            changepoint_range=pro["changepoint_range"],
        )
    else:
        primary = baselines[model]
    run = with_fallback(
        model, primary, baselines["seasonal_avg_4w"], min_train_days=cfg["models"]["min_train_days"],
        explosion_factor=cfg["models"]["explosion_factor"], events=events,
    )
    pred = run(series, horizon)

    out = pd.DataFrame({
        "model": model,
        "date": pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D"),
        "y_pred": pred,
    })
    if events:
        out["fallback_reason"] = events[0]["reason"]
    elif calibration is None:
        log.warning("No saved residuals for %s: writing the forecast without intervals", model)
    else:
        out = add_bounds(out, calibration, [float(x) for x in cfg["intervals"]["levels"]])
    return out


def parse_args(argv: list[str] | None, cfg: dict) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m src.forecast", description="Forecast daily orders.")
    target = cfg["data"]["target_col"]
    parser.add_argument("--series", default=target, choices=[target])
    parser.add_argument("--horizon", type=int, default=cfg["forecast"]["horizon_days"])
    parser.add_argument("--model", default="prophet_log", choices=MODELS)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    args = parse_args(argv, cfg)
    path = ROOT / cfg["paths"]["processed_data"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.extract, then python -m src.data")
    series = pd.read_parquet(path)[args.series]
    out_dir = ROOT / cfg["paths"]["outputs"]
    out = make_forecast(series, cfg, args.model, args.horizon, load_calibration(out_dir, args.model))
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"forecast_{args.model}_{args.horizon}d.csv"
    out.to_csv(target, index=False)
    log.info(out.drop(columns="model").to_string(index=False, float_format="{:.0f}".format))
    log.info("Saved %s", target)


if __name__ == "__main__":
    main()