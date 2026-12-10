"""Step 9a: one comparison table for all models, built from the saved outputs (nothing is refitted).

Three views: all folds; all folds without the Black Friday window days (dropped day by day);
and without the holiday-affected folds. The MASE scale of a fold is recovered as MAE / MASE from the
saved metrics, which also checks that the metrics and prediction files come from the same run.
"""
import logging

import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.gbm_models import ABLATION_MODELS, DIAGNOSTIC_MODELS, SELECTION_BARS
from src.intervals import (
    holiday_folds_from_predictions,
    load_predictions,
    summarize_level,
    validate_predictions,
)

log = logging.getLogger(__name__)

BASELINES = ["naive", "seasonal_naive", "moving_average_28", "seasonal_avg_4w"]
METRIC_COLUMNS = ["model", "fold", "status", "mae", "mase", "used_fallback"]
VIEWS = ["all", "no_bf_days", "no_holiday_folds"]
TOLERANCE = 1e-6


def role(model: str) -> str:
    if model in BASELINES:
        return "baseline"
    if model in DIAGNOSTIC_MODELS:
        return "diagnostic"
    if model in ABLATION_MODELS:
        return "ablation"
    return "candidate"


def check_inputs(metrics: pd.DataFrame, preds: pd.DataFrame) -> None:
    """Fail early if the two files are incomplete or do not describe the same run."""
    missing = [c for c in METRIC_COLUMNS if c not in metrics.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in the metrics. Found: {list(metrics.columns)}")
    if metrics.empty:
        raise ValueError("No metrics given")
    validate_predictions(preds)
    failed = metrics.loc[metrics["status"] != "ok", ["model", "fold"]]
    if not failed.empty:
        raise ValueError(f"Failed model-fold runs in the metrics:\n{failed.to_string(index=False)}")
    if not np.isfinite(metrics[["mae", "mase"]].to_numpy(dtype=float)).all():
        raise ValueError("mae and mase must be finite")
    if metrics.duplicated(["model", "fold"]).any():
        raise ValueError("Duplicate model/fold rows in the metrics")
    if preds.duplicated(["model", "fold", "date"]).any():
        raise ValueError("Duplicate model/fold/date rows in the predictions")
    metric_keys = set(zip(metrics["model"], metrics["fold"], strict=True))
    pred_keys = set(zip(preds["model"], preds["fold"], strict=True))
    if metric_keys != pred_keys:
        raise ValueError(f"Metrics and predictions differ in model/fold pairs: {sorted(metric_keys ^ pred_keys)[:5]}")
    actuals = preds.pivot(index=["fold", "date"], columns="model", values="y_true")
    if actuals.isna().any().any():
        raise ValueError("Models do not cover the same fold dates")
    if actuals.nunique(axis=1).gt(1).any():
        raise ValueError("Models disagree on the actual values")


def fold_scales(metrics: pd.DataFrame) -> pd.Series:
    """The MASE scale of every fold (the same for all models), recovered as MAE / MASE."""
    usable = metrics[(metrics["mae"] > 0) & (metrics["mase"] > 0)]
    ratio = (usable["mae"] / usable["mase"]).groupby(usable["fold"])
    lo, hi = ratio.min(), ratio.max()
    no_scale = sorted(set(metrics["fold"]) - set(lo.index))
    if no_scale:
        raise ValueError(f"Cannot recover the MASE scale for folds {no_scale}: MAE or MASE is zero")
    if ((hi - lo) > TOLERANCE * hi).any():
        raise ValueError("Models imply different MASE scales for a fold; the metrics mix different runs")
    return ratio.median()


def view_scores(preds: pd.DataFrame, scales: pd.Series) -> pd.DataFrame:
    """Per model: mean over folds of MAE and MASE for the rows given."""
    errors = preds.assign(ae=(preds["y_pred"] - preds["y_true"]).abs())
    per_fold = errors.groupby(["model", "fold"], as_index=False)["ae"].mean()
    per_fold["mase"] = per_fold["ae"] / per_fold["fold"].map(scales)
    return per_fold.groupby("model")[["ae", "mase"]].mean().rename(columns={"ae": "mae"})


def check_reproduces(metrics: pd.DataFrame, preds: pd.DataFrame, scales: pd.Series) -> None:
    """With nothing dropped, the predictions must give back the saved MAE and MASE."""
    saved = metrics.groupby("model")[["mae", "mase"]].mean()
    again = view_scores(preds, scales).loc[saved.index]
    if not np.allclose(again.to_numpy(), saved.to_numpy(), rtol=TOLERANCE, atol=TOLERANCE):
        raise ValueError("Predictions do not reproduce the saved metrics; rerun python -m src.gbm_models")


def build_comparison(metrics: pd.DataFrame, preds: pd.DataFrame, window: tuple[pd.Timestamp, pd.Timestamp],
                     holiday_folds: list[int]) -> pd.DataFrame:
    check_inputs(metrics, preds)
    scales = fold_scales(metrics)
    check_reproduces(metrics, preds, scales)
    subsets = {
        "all": preds,
        "no_bf_days": preds[~preds["date"].between(*window)],
        "no_holiday_folds": preds[~preds["fold"].isin(holiday_folds)],
    }
    parts = []
    for name in VIEWS:
        if subsets[name].empty:
            raise ValueError(f"No rows left in view {name}")
        parts.append(view_scores(subsets[name], scales).add_suffix(f"_{name}"))
    table = pd.concat(parts, axis=1)
    table.insert(0, "role", [role(m) for m in table.index])
    table["fallbacks"] = metrics.groupby("model")["used_fallback"].sum().astype(int)
    absent = [b for b in SELECTION_BARS if b not in table.index]
    if absent:
        raise ValueError(f"Selection baselines missing from the results: {absent}")
    for name in VIEWS:
        bar = table.loc[list(SELECTION_BARS), f"mase_{name}"].min()
        beats = table[f"mase_{name}"] < bar
        table[f"beats_bars_{name}"] = np.where(table["role"] == "candidate", np.where(beats, "yes", "no"), "-")
    return table.sort_values("mase_all")


def add_coverage(table: pd.DataFrame, intervals: pd.DataFrame, level: float, holiday_folds: list[int]) -> pd.DataFrame:
    """Observed coverage of the main interval level: all calibrated folds, and the ordinary ones only."""
    lab = round(level * 100)
    needed = ["model", "fold", "y_true", "y_pred", f"lo_{lab}", f"hi_{lab}"]
    missing = [c for c in needed if c not in intervals.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in the interval predictions")
    absent = sorted(set(table.index) - set(intervals["model"]))
    if absent:
        raise ValueError(f"No intervals for {absent}. Run: python -m src.intervals")
    ordinary = intervals[~intervals["fold"].isin(holiday_folds)]
    if ordinary.empty:
        raise ValueError("No ordinary folds with intervals")
    out = table.copy()
    out[f"cov{lab}_calibrated"] = summarize_level(intervals, level)["coverage"]
    out[f"cov{lab}_ordinary"] = summarize_level(ordinary, level)["coverage"]
    return out


def to_markdown(table: pd.DataFrame, level: float, window: tuple[pd.Timestamp, pd.Timestamp],
                holiday_folds: list[int]) -> str:
    lab = round(level * 100)
    columns = {
        "role": "Role", "mase_all": "MASE all", "mase_no_bf_days": "MASE no BF days",
        "mase_no_holiday_folds": "MASE no holiday folds", "mae_all": "MAE all",
        f"cov{lab}_calibrated": f"{lab}% cov. calibrated", f"cov{lab}_ordinary": f"{lab}% cov. ordinary",
        "fallbacks": "Fallbacks",
    }
    formats = {"mase": "{:.3f}", "mae_": "{:.1f}", "cov": "{:.2f}"}
    header = ["Model", *columns.values(), "Beats bars (all / no BF days / no holiday folds)"]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for model, row in table.iterrows():
        cells = []
        for col in columns:
            fmt = next((f for prefix, f in formats.items() if col.startswith(prefix)), "{}")
            cells.append(fmt.format(row[col]))
        if row["role"] == "candidate":
            cells.append(" / ".join(row[f"beats_bars_{name}"] for name in VIEWS))
        else:
            cells.append("-")
        lines.append("| " + " | ".join([model, *cells]) + " |")
    notes = [
        "# Model comparison",
        "",
        "Generated by `python -m src.report` from the saved backtest outputs. Do not edit by hand.",
        "Sorted by MASE over all folds; each value is a mean over folds.",
        "",
        f"- **No BF days:** {window[0].date()} to {window[1].date()} dropped day by day.",
        f"- **No holiday folds:** folds {holiday_folds} dropped.",
        f"- **{lab}% cov.:** observed share of actuals inside the nominal {lab}% interval.",
        "- **Calibrated / ordinary:** every fold that has an interval / those without the holiday folds.",
        "- Only `candidate` models can be selected.",
        f"- **Beats bars:** lower MASE than both {' and '.join(SELECTION_BARS)} in that view.",
        "",
    ]
    return "\n".join(notes + lines) + "\n"


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    out_dir = ROOT / cfg["paths"]["outputs"]
    needed = {
        "combined_metrics.csv": "python -m src.gbm_models",
        "combined_predictions.csv": "python -m src.gbm_models",
        "interval_predictions.csv": "python -m src.intervals",
    }
    for name, command in needed.items():
        if not (out_dir / name).exists():
            raise FileNotFoundError(f"{out_dir / name} not found. Run: {command}")
    metrics = pd.read_csv(out_dir / "combined_metrics.csv")
    preds = load_predictions(out_dir / "combined_predictions.csv")
    intervals = pd.read_csv(out_dir / "interval_predictions.csv")

    start, end = (pd.Timestamp(d) for d in cfg["events"]["black_friday_window"])
    holiday = holiday_folds_from_predictions(preds, pd.Timestamp(cfg["events"]["black_friday"]))
    level = float(cfg["intervals"]["levels"][0])
    table = add_coverage(build_comparison(metrics, preds, (start, end), holiday), intervals, level, holiday)

    docs = ROOT / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "report_comparison.csv")
    (docs / "comparison.md").write_text(to_markdown(table, level, (start, end), holiday), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(table.round(3).to_string())
    log.info("Wrote %s and %s", out_dir / "report_comparison.csv", docs / "comparison.md")


if __name__ == "__main__":
    main()