"""Step 9: comparison table, overlay plots and failure analysis, built from the saved outputs (nothing is refitted).

Three views: all folds; all folds without the Black Friday window days (dropped day by day);
and without the holiday-affected folds. The MASE scale of a fold is recovered as MAE / MASE from the
saved metrics, which also checks that the metrics and prediction files come from the same run.
"""
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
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
EXTENSIONS = ["nbeats_mlp"]  # added after the holdout: shown, never selectable
VIEWS = ["all", "no_bf_days", "no_holiday_folds"]
TOLERANCE = 1e-6
N_WORST = 10
WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
PLOT_STYLES = {  # model: (colour, line style)
    "seasonal_naive": ("#999999", ":"),
    "seasonal_avg_4w": ("#E69F00", "--"),
    "prophet_log": ("#0072B2", "-"),
    "lgbm_raw": ("#009E73", "-"),
}


def role(model: str) -> str:
    if model in BASELINES:
        return "baseline"
    if model in DIAGNOSTIC_MODELS:
        return "diagnostic"
    if model in ABLATION_MODELS:
        return "ablation"
    if model in EXTENSIONS:
        return "extension"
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
        "- Only `candidate` models can be selected. `extension` models were added after the holdout.",
        f"- **Beats bars:** lower MASE than both {' and '.join(SELECTION_BARS)} in that view.",
        "",
    ]
    return "\n".join(notes + lines) + "\n"


def plot_overlay(preds: pd.DataFrame, path: Path, title: str, folds: list[int] | None = None) -> None:
    """Actual orders against the forecasts of the plotted models. Each fold is drawn as its own segment,
    because every fold is a new forecast from a new origin; dotted vertical lines mark the fold starts."""
    data = preds if folds is None else preds[preds["fold"].isin(folds)]
    if data.empty:
        raise ValueError(f"No predictions to plot for folds {folds}")
    absent = sorted(set(PLOT_STYLES) - set(data["model"]))
    if absent:
        raise ValueError(f"Models to plot are missing from the predictions: {absent}")
    data = data.sort_values("date")
    fig, ax = plt.subplots(figsize=(14, 5))
    actual = data[data["model"] == next(iter(PLOT_STYLES))]
    ax.plot(actual["date"], actual["y_true"], color="black", linewidth=1.6, label="actual")
    for model, (colour, style) in PLOT_STYLES.items():
        for i, (_, segment) in enumerate(data[data["model"] == model].groupby("fold")):
            ax.plot(segment["date"], segment["y_pred"], color=colour, linestyle=style, linewidth=1.2,
                    label=model if i == 0 else None)
    for fold, start in data.groupby("fold")["date"].min().items():
        ax.axvline(start, color="#cccccc", linestyle=":", linewidth=0.8, zorder=0)
        ax.annotate(f"fold {fold}", (start, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -12),
                    textcoords="offset points", fontsize=8, color="#666666")
    ax.set_title(title)
    ax.set_ylabel("orders per day")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.93), fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def add_errors(preds: pd.DataFrame, window: tuple[pd.Timestamp, pd.Timestamp], holiday_folds: list[int]) -> pd.DataFrame:
    """Add the signed and absolute error, the weekday and the period of every forecast day."""
    out = preds.assign(error=preds["y_pred"] - preds["y_true"])
    out["abs_error"] = out["error"].abs()
    out["weekday"] = pd.Categorical.from_codes(out["date"].dt.day_of_week, categories=WEEKDAYS, ordered=True)
    out["period"] = "ordinary"
    out.loc[out["fold"].isin(holiday_folds), "period"] = "holiday fold"
    out.loc[out["date"].between(*window), "period"] = "Black Friday window"
    return out


def worst_days(errors: pd.DataFrame, n: int = N_WORST) -> pd.DataFrame:
    """The n days with the largest absolute error of every model (earlier date first on a tie)."""
    ranked = errors.sort_values(["model", "abs_error", "date"], ascending=[True, False, True])
    return ranked.groupby("model").head(n)[["model", "date", "fold", "period", "y_true", "y_pred", "error"]]


def error_shares(errors: pd.DataFrame, holiday_folds: list[int]) -> pd.DataFrame:
    """Per model: share of the total absolute error from the Black Friday window and from the holiday folds."""
    total = errors.groupby("model")["abs_error"].sum()
    if (total == 0).any():
        raise ValueError(f"No error to share out for {sorted(total[total == 0].index)}")
    in_window = errors["abs_error"].where(errors["period"] == "Black Friday window", 0.0)
    in_holiday = errors["abs_error"].where(errors["fold"].isin(holiday_folds), 0.0)
    return pd.DataFrame({
        "bf_window": in_window.groupby(errors["model"]).sum() / total,
        "holiday_folds": in_holiday.groupby(errors["model"]).sum() / total,
    })


def weekday_mae(errors: pd.DataFrame) -> pd.DataFrame:
    """MAE of every model by weekday (rows: models, columns: Mon to Sun)."""
    table = errors.groupby(["model", "weekday"], observed=True)["abs_error"].mean().unstack()
    table.columns = table.columns.astype(str)
    return table.reindex(columns=WEEKDAYS)


def md_table(frame: pd.DataFrame, header: list[str], formats: list[str]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for row in frame.itertuples(index=False):
        lines.append("| " + " | ".join(f.format(v) for f, v in zip(formats, row, strict=True)) + " |")
    return lines


def failure_markdown(errors: pd.DataFrame, order: list[str], holiday_folds: list[int]) -> str:
    worst = worst_days(errors)
    shares = error_shares(errors, holiday_folds).loc[order].reset_index()
    ordinary = errors[~errors["fold"].isin(holiday_folds)]
    if ordinary.empty:
        raise ValueError("No ordinary folds to analyse")
    lines = [
        "# Failure analysis",
        "",
        "Generated by `python -m src.report` from the saved backtest outputs. Do not edit by hand.",
        "Error = forecast minus actual (negative means under-forecast). Every model's worst days are in",
        "`outputs/report_worst_days.csv`.",
        "",
        "## Likely causes [inferred]",
        "",
        "These are readings of the results, not tested explanations.",
        "",
        "- **Black Friday window:** the history holds one Black Friday, so no fold can learn its size beforehand.",
        "- **The folds after it:** the surge enters recent-history features and averages, and the holiday dip follows.",
        "- **Tree model:** `lgbm_raw` cannot forecast above the levels it was trained on.",
        "",
        "## Where the absolute error comes from",
        "",
        *md_table(shares, ["Model", "Black Friday window days", f"Folds {holiday_folds}"], ["{}", "{:.1%}", "{:.1%}"]),
    ]
    for title, data in (("all folds", errors), ("ordinary folds only", ordinary)):
        table = weekday_mae(data).loc[order].reset_index()
        lines += ["", f"## MAE by weekday, {title}", "",
                  *md_table(table, ["Model", *WEEKDAYS], ["{}", *["{:.1f}"] * 7])]
    lines += ["", f"## {N_WORST} worst days of the plotted models"]
    for model in PLOT_STYLES:
        rows = worst[worst["model"] == model].drop(columns="model")
        rows = rows.assign(date=rows["date"].dt.date)
        lines += ["", f"### {model}", "",
                  *md_table(rows, ["Date", "Fold", "Period", "Actual", "Forecast", "Error"],
                            ["{}", "{}", "{}", "{:.0f}", "{:.0f}", "{:+.0f}"])]
    return "\n".join(lines) + "\n"


def per_fold_markdown(metrics: pd.DataFrame, order: list[str]) -> str:
    """MASE and MAE of every model on every fold."""
    lines = ["# Results per fold", "", "Generated by `python -m src.report`. Do not edit by hand."]
    for column, title, fmt in (("mase", "MASE", "{:.3f}"), ("mae", "MAE (orders per day)", "{:.1f}")):
        table = metrics.pivot(index="model", columns="fold", values=column).loc[order]
        header = ["Model", *[f"Fold {f}" for f in table.columns], "Mean"]
        lines += ["", f"## {title}", "", "| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
        for model, row in table.iterrows():
            cells = [fmt.format(v) for v in [*row.to_numpy(), row.mean()]]
            lines.append("| " + " | ".join([model, *cells]) + " |")
    return "\n".join(lines) + "\n"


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
    figures = docs / "figures"
    (docs / "per_fold.md").write_text(per_fold_markdown(metrics, list(table.index)), encoding="utf-8")
    plot_overlay(preds, figures / "06_overlay_all_folds.png", "Backtest forecasts, all folds")
    plot_overlay(preds, figures / "07_overlay_holiday_folds.png", f"Backtest forecasts, holiday folds {holiday}",
                 folds=holiday)
    errors = add_errors(preds, (start, end), holiday)
    worst_days(errors).to_csv(out_dir / "report_worst_days.csv", index=False)
    (docs / "failure_analysis.md").write_text(failure_markdown(errors, list(table.index), holiday), encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    log.info(table.round(3).to_string())
    log.info("Wrote comparison.md and failure_analysis.md in %s, two figures in %s, CSVs in %s", docs, figures, out_dir)


if __name__ == "__main__":
    main()