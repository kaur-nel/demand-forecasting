"""Step 10: evaluate the chosen model once on the untouched holdout, then forecast the next 28 days.

Fixed before the holdout was looked at:
- model: prophet_log (first under the selection rule), compared with seasonal_naive and seasonal_avg_4w;
- the holdout is forecast in consecutive blocks of `horizon_days` (the last one shorter), each model
  refitted on all days before the block, so every forecast has the same reach as in the backtest;
- metrics are pooled over all holdout days; the MASE scale comes from the development data;
- holdout intervals use the log1p residuals of all backtest folds; the future forecast also uses the
  holdout residuals, because they are then past data.

The run refuses to start if holdout results already exist; `--reproduce` skips that check so a fresh
clone can regenerate the same numbers (it is not for trying other models). There is no fallback model here:
if the chosen model fails, the run stops.
"""
import argparse
import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest import ForecastFn, split_holdout
from src.baselines import make_baselines
from src.config import ROOT, load_config
from src.intervals import load_predictions
from src.metrics import all_metrics
from src.stat_models import forecast_problem, parse_window, prophet_forecaster

log = logging.getLogger(__name__)

CHOSEN = "prophet_log"
COMPARED = ("seasonal_naive", "seasonal_avg_4w")


def check_series(series: pd.Series) -> None:
    if not isinstance(series.index, pd.DatetimeIndex) or series.empty:
        raise ValueError("The series needs a DatetimeIndex and at least one value")
    if not (series.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("The series must be continuous daily (no gaps, no duplicates, sorted)")
    values = series.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("The series must be finite and non-negative")


def check_backtest(backtest: pd.DataFrame, dev: pd.Series, models: list[str]) -> None:
    """The saved backtest must belong to this series, or its residuals cannot calibrate the intervals."""
    absent = sorted(set(models) - set(backtest["model"]))
    if absent:
        raise ValueError(f"No backtest predictions for {absent}")
    if backtest["date"].max() != dev.index[-1]:
        raise ValueError(f"Backtest ends {backtest['date'].max().date()}, development data ends {dev.index[-1].date()}")
    actual = dev.reindex(backtest["date"]).to_numpy(dtype=float)
    if not np.allclose(actual, backtest["y_true"].to_numpy(dtype=float)):
        raise ValueError("Backtest actuals differ from the series; rerun the backtest")


def predict(name: str, fn: ForecastFn, train: pd.Series, horizon: int, explosion_factor: float) -> np.ndarray:
    pred = np.asarray(fn(train.copy(), horizon), dtype=float)
    problem = forecast_problem(pred, train, horizon, explosion_factor)
    if problem:
        raise RuntimeError(f"{name} trained to {train.index[-1].date()}: {problem}")
    return np.clip(pred, 0.0, None)


def run_holdout(series: pd.Series, models: dict[str, ForecastFn], holdout_days: int, horizon: int,
                explosion_factor: float) -> pd.DataFrame:
    """Forecast the holdout block by block. A block sees only the days before it."""
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    dev, holdout = split_holdout(series, holdout_days)
    parts = []
    for block, start in enumerate(range(0, len(holdout), horizon), start=1):
        test = holdout.iloc[start:start + horizon]
        train = series.iloc[:len(dev) + start]
        for name, fn in models.items():
            parts.append(pd.DataFrame({
                "model": name, "block": block, "date": test.index, "y_true": test.to_numpy(),
                "y_pred": predict(name, fn, train, len(test), explosion_factor),
            }))
        log.info("Holdout block %d: %s to %s", block, test.index[0].date(), test.index[-1].date())
    return pd.concat(parts, ignore_index=True)


def add_bounds(forecasts: pd.DataFrame, calibration: pd.DataFrame, levels: list[float]) -> pd.DataFrame:
    """Add lo_<pct> and hi_<pct> from each model's own log1p residuals in `calibration`."""
    parts = []
    for model, group in forecasts.groupby("model", sort=False):
        past = calibration[calibration["model"] == model]
        if past.empty:
            raise ValueError(f"No calibration residuals for {model}")
        resid = np.log1p(past["y_true"].to_numpy(dtype=float)) - np.log1p(past["y_pred"].to_numpy(dtype=float))
        out = group.copy()
        base = np.log1p(out["y_pred"].to_numpy(dtype=float))
        for level in levels:
            low, high = np.quantile(resid, [(1 - level) / 2, 1 - (1 - level) / 2])
            out[f"lo_{round(level * 100)}"] = np.clip(np.expm1(base + low), 0.0, None)
            out[f"hi_{round(level * 100)}"] = np.expm1(base + high)
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def score(holdout: pd.DataFrame, dev: pd.Series, m: int, levels: list[float]) -> pd.DataFrame:
    """Per model, pooled over all holdout days: accuracy and observed interval coverage."""
    rows = []
    for model, g in holdout.groupby("model", sort=False):
        row = {"model": model, "days": len(g), **all_metrics(g["y_true"], g["y_pred"], dev.to_numpy(), m)}
        for level in levels:
            lab = round(level * 100)
            row[f"cov{lab}"] = float(g["y_true"].between(g[f"lo_{lab}"], g[f"hi_{lab}"]).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("model").sort_values("mase")


def future_forecast(series: pd.Series, name: str, fn: ForecastFn, calibration: pd.DataFrame, horizon: int,
                    levels: list[float], explosion_factor: float) -> pd.DataFrame:
    """Refit on the whole series and forecast the `horizon` days after it."""
    dates = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    pred = predict(name, fn, series, horizon, explosion_factor)
    out = add_bounds(pd.DataFrame({"model": name, "date": dates, "y_pred": pred}), calibration, levels)
    return out


def to_markdown(scores: pd.DataFrame, holdout: pd.DataFrame, levels: list[float]) -> str:
    labs = [round(level * 100) for level in levels]
    header = ["Model", "MAE", "RMSE", "sMAPE", "MASE", "Bias", *[f"{lab}% cov." for lab in labs]]
    beats = scores.loc[CHOSEN, "mase"] < scores.loc["seasonal_naive", "mase"]
    lines = [
        "# Final holdout",
        "",
        "Generated once by `python -m src.final`. Do not edit by hand.",
        (f"Holdout: {holdout['date'].min().date()} to {holdout['date'].max().date()}, "
         f"{holdout['date'].nunique()} days in {holdout['block'].nunique()} blocks."),
        "Chosen before this run: `prophet_log`. Metrics are pooled over all days, so they are not directly",
        "comparable with the backtest values (means over folds).",
        "",
        f"`{CHOSEN}` beats `seasonal_naive` on MASE: **{'yes' if beats else 'no'}**.",
        "",
        "| " + " | ".join(header) + " |",
        "|---" * len(header) + "|",
    ]
    for model, row in scores.iterrows():
        cells = [f"{row['mae']:.1f}", f"{row['rmse']:.1f}", f"{row['smape']:.1f}", f"{row['mase']:.3f}",
                 f"{row['bias']:+.1f}", *[f"{row[f'cov{lab}']:.2f}" for lab in labs]]
        lines.append("| " + " | ".join([model, *cells]) + " |")
    return "\n".join(lines) + "\n"


def plot_final(holdout: pd.DataFrame, future: pd.DataFrame, level: float, path: Path) -> None:
    lab = round(level * 100)
    chosen = holdout[holdout["model"] == CHOSEN]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(chosen["date"], chosen["y_true"], color="black", label="actual (holdout)")
    for frame, colour, label in ((chosen, "#0072B2", "holdout forecast"), (future, "#D55E00", "future forecast")):
        ax.plot(frame["date"], frame["y_pred"], color=colour, label=label)
        ax.fill_between(frame["date"], frame[f"lo_{lab}"], frame[f"hi_{lab}"], color=colour, alpha=0.18,
                        label=f"{label}, nominal {lab}% interval")
    ax.set_title(f"{CHOSEN}: holdout and next {len(future)} days")
    ax.set_ylabel("orders per day")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9, ncol=3, loc="upper left")
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.final")
    parser.add_argument("--reproduce", action="store_true", help="rerun the recorded evaluation")
    args = parser.parse_args(argv)
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    out_dir = ROOT / cfg["paths"]["outputs"]
    docs = ROOT / "docs"
    done = [p for p in (docs / "holdout.md", out_dir / "holdout_metrics.csv") if p.exists()]
    if done and not args.reproduce:
        raise FileExistsError(f"The holdout was already evaluated ({done[0]}). It is run only once.")
    data_path = ROOT / cfg["paths"]["processed_data"]
    backtest_path = out_dir / "combined_predictions.csv"
    for path, command in ((data_path, "python -m src.data"), (backtest_path, "python -m src.gbm_models")):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: {command}")

    # Imported before any work, so a broken install fails before the run.
    from prophet.serialize import model_to_json

    series = pd.read_parquet(data_path)["orders"]
    check_series(series)
    f = cfg["forecast"]
    levels = [float(x) for x in cfg["intervals"]["levels"]]
    factor = cfg["models"]["explosion_factor"]
    dev, _ = split_holdout(series, f["holdout_days"])
    backtest = load_predictions(backtest_path)
    check_backtest(backtest, dev, [CHOSEN, *COMPARED])

    fitted: list = []
    pro = cfg["models"]["prophet"]
    chosen = prophet_forecaster(
        parse_window(cfg), log_scale=True, changepoint_prior_scale=pro["changepoint_prior_scale"],
        changepoint_range=pro["changepoint_range"], on_fit=fitted.append,
    )
    baselines = make_baselines(f["seasonal_period"])
    models = {CHOSEN: chosen, **{name: baselines[name] for name in COMPARED}}

    holdout = run_holdout(series, models, f["holdout_days"], f["horizon_days"], factor)
    holdout = add_bounds(holdout, backtest, levels)
    scores = score(holdout, dev, f["seasonal_period"], levels)
    past = pd.concat([backtest, holdout[backtest.columns.intersection(holdout.columns)]], ignore_index=True)
    future = future_forecast(series, CHOSEN, chosen, past, f["horizon_days"], levels, factor)

    out_dir.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    holdout.to_csv(out_dir / "holdout_predictions.csv", index=False)
    future.to_csv(out_dir / f"forecast_{f['horizon_days']}d.csv", index=False)
    (out_dir / "model_prophet_log.json").write_text(model_to_json(fitted[-1]), encoding="utf-8")
    info = {"model": CHOSEN, "target_transform": "log1p (apply expm1 to the model output)",
            "train_start": str(series.index[0].date()), "train_end": str(series.index[-1].date())}
    (out_dir / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    plot_final(holdout, future, levels[0], docs / "figures" / "08_holdout_and_forecast.png")
    # These two files block a second run, so they are written last.
    scores.to_csv(out_dir / "holdout_metrics.csv")
    (docs / "holdout.md").write_text(to_markdown(scores, holdout, levels), encoding="utf-8")

    pd.set_option("display.width", 200)
    log.info("\nHoldout, pooled over all days:")
    log.info(scores.round(3).to_string())
    log.info("\nMAE by block:")
    errors = holdout.assign(ae=(holdout["y_pred"] - holdout["y_true"]).abs())
    log.info(errors.pivot_table(index="block", columns="model", values="ae").round(1).to_string())
    log.info("\nNext days:")
    log.info(future.drop(columns="model").to_string(index=False, float_format="{:.0f}".format))
    log.info("Saved the forecast and model in %s, the report in %s", out_dir, docs / "holdout.md")


if __name__ == "__main__":
    main()