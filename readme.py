"""Fill the generated blocks of README.md from the saved outputs: python -m src.readme

Every number in the README sits between <!-- BEGIN:name --> and <!-- END:name --> markers and is written
here from the files the pipeline produced, so no result is copied by hand. Text outside the markers
has no results in it.
"""
import logging
import platform
import re

import pandas as pd

from src.config import ROOT, load_config

log = logging.getLogger(__name__)

BLOCKS = ("recommendation", "facts", "backtest", "adjustment", "sequence", "holdout")
EXTENSION = "nbeats_mlp"
ADJUSTMENTS = (  # family, with trend adjustment, without
    ("LightGBM (ratio to the trailing 28-day mean)", "lgbm_ratio", "lgbm_raw"),
    ("Prophet (log target)", "prophet_log", "prophet_raw"),
    ("SARIMA (log target)", "sarima_log", "sarima_raw"),
)
CHOSEN = "prophet_log"
BASELINE = "seasonal_naive"


def date_range(dates: pd.Series) -> str:
    return f"{dates.min().date()} to {dates.max().date()}"


def md_table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def facts_block(series: pd.Series, n_folds: int, backtest_days: pd.Series, holdout: pd.DataFrame,
                comparison: pd.DataFrame, horizon: int) -> str:
    roles = comparison["role"].value_counts()
    candidates, baselines, extensions = (int(roles.get(r, 0)) for r in ("candidate", "baseline", "extension"))
    others = len(comparison) - candidates - baselines - extensions
    return "\n".join([
        f"- **Series:** {len(series)} days of orders, {date_range(series.index.to_series())}.",
        f"- **Backtest:** {n_folds} rolling-origin folds of {horizon} days, test days {date_range(backtest_days)}.",
        f"- **Holdout:** {holdout['date'].nunique()} days, {date_range(holdout['date'])}, evaluated once.",
        (f"- **Models:** {len(comparison)} compared in the backtest ({candidates} candidates, {baselines} baselines, "
         f"{others} diagnostics or ablations, {extensions} added afterwards)."),
        (f"- **Numbers produced on:** {platform.system()}, Python {platform.python_version()}. SARIMA, Prophet and "
         "the neural network can give slightly different values on other systems."),
    ])


def adjustment_block(comparison: pd.DataFrame) -> str:
    """With versus without the trend adjustment: all folds, and without the holiday folds."""
    rows = []
    for family, adjusted, plain in ADJUSTMENTS:
        row = [family]
        for column in ("mase_all", "mase_no_holiday_folds"):
            a, b = comparison.loc[adjusted, column], comparison.loc[plain, column]
            effect = "helped" if a < b else "hurt" if a > b else "no change"
            row.append(f"{a:.3f} vs {b:.3f} ({effect})")
        rows.append(row)
    return md_table(["Model family (with vs without)", "All folds", "Without holiday folds"], rows)


def sequence_block(comparison: pd.DataFrame, seeds: pd.DataFrame) -> str:
    score = comparison.loc[EXTENSION, "mase_all"]
    others = {m: comparison.loc[m, "mase_all"] for m in ("lgbm_raw", "seasonal_avg_4w", CHOSEN)}
    verdicts = "; ".join(
        f"`{m}` {v:.3f} (the network is {abs(score - v) / v:.1%} {'worse' if score > v else 'better'})"
        for m, v in others.items())
    return "\n".join([
        f"- **`{EXTENSION}` mean MASE:** {score:.3f}. Compare: {verdicts}.",
        (f"- **Seed dependence:** {seeds['mase'].min():.3f} to {seeds['mase'].max():.3f} "
         f"over {len(seeds)} seeds; differences smaller than this range mean little."),
    ])


def backtest_block(comparison: pd.DataFrame) -> str:
    shown = comparison[comparison["role"].isin(["candidate", "baseline", "extension"])].sort_values("mase_all")
    rows = [[f"`{model}`", row["role"], f"{row['mase_all']:.3f}", f"{row['mase_no_bf_days']:.3f}",
             f"{row['mase_no_holiday_folds']:.3f}", f"{row['cov80_ordinary']:.2f}"]
            for model, row in shown.iterrows()]
    header = ["Model", "Role", "MASE, all folds", "MASE, no Black Friday days", "MASE, no holiday folds",
              "80% interval coverage, ordinary folds"]
    return md_table(header, rows) + "\n\nMean MASE over folds, lower is better. Diagnostics and ablations: `docs/comparison.md`."


def holdout_block(metrics: pd.DataFrame) -> str:
    rows = [[f"`{model}`", f"{row['mae']:.1f}", f"{row['mase']:.3f}", f"{row['cov80']:.2f}", f"{row['cov95']:.2f}"]
            for model, row in metrics.sort_values("mase").iterrows()]
    header = ["Model", "MAE (orders/day)", "MASE", "Observed 80% coverage", "Observed 95% coverage"]
    return md_table(header, rows) + "\n\nPooled over all holdout days. Chosen before this run: `" + CHOSEN + "`."


def recommendation_block(metrics: pd.DataFrame, holdout: pd.DataFrame, horizon: int) -> str:
    for model in (CHOSEN, BASELINE):
        if model not in metrics.index:
            raise ValueError(f"{model} is missing from the holdout metrics")
    best = metrics["mae"].idxmin()
    mean_orders = holdout.loc[holdout["model"] == CHOSEN, "y_true"].mean()
    if mean_orders <= 0:
        raise ValueError("Mean holdout orders must be positive")
    wape = metrics["mae"] / mean_orders
    beats = metrics.loc[CHOSEN, "mase"] < metrics.loc[BASELINE, "mase"]
    if best == CHOSEN:
        verdict = f"`{CHOSEN}`, chosen before the holdout, also had the lowest holdout error."
    else:
        verdict = (f"`{CHOSEN}` was chosen before the holdout, but `{best}` had the lowest holdout error "
                   f"({metrics.loc[best, 'mae']:.1f} vs {metrics.loc[CHOSEN, 'mae']:.1f} orders per day). "
                   f"Preferring `{best}` is a judgment made after seeing the holdout, not a tested selection.")
    shown = list(dict.fromkeys([CHOSEN, best, BASELINE]))
    misses = "; ".join(f"`{m}` {metrics.loc[m, 'mae']:.1f} ({wape[m]:.0%})" for m in shown)
    return "\n".join([
        "- **Audience:** a demand or capacity planner at an online marketplace.",
        (f"- **Decision:** how many orders to prepare for on each of the next {horizon} days "
         "(packing and support staffing, carrier pickups)."),
        (f"- **Key numbers (untouched holdout, {mean_orders:.0f} orders per day on average):** average miss per day, "
         f"in orders and as a share of that average: {misses}. "
         f"`{CHOSEN}` beats `{BASELINE}` on MASE: **{'yes' if beats else 'no'}**."),
        f"- **Recommendation:** {verdict} Use the forecast as a planning range, not a promise.",
        (f"- **Caveats:** the nominal 80% interval held {metrics.loc[CHOSEN, 'cov80']:.0%} of holdout days for "
         f"`{CHOSEN}`; the history holds one Black Friday; the latest dates of the data extract are incomplete, "
         "so a forecast past its end cannot be checked against actuals."),
    ])


def fill(text: str, blocks: dict[str, str]) -> str:
    """Replace the content between the markers of each block. A missing or repeated marker is an error."""
    for name, content in blocks.items():
        begin, end = f"<!-- BEGIN:{name} -->", f"<!-- END:{name} -->"
        if text.count(begin) != 1 or text.count(end) != 1:
            raise ValueError(f"README.md needs exactly one {begin} and one {end}")
        pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)
        text = pattern.sub(lambda _m, b=begin, c=content, e=end: f"{b}\n{c}\n{e}", text)
    return text


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    out_dir = ROOT / cfg["paths"]["outputs"]
    needed = {
        ROOT / cfg["paths"]["processed_data"]: "python -m src.data",
        out_dir / "report_comparison.csv": "python -m src.report",
        out_dir / "combined_predictions.csv": "python -m src.gbm_models",
        out_dir / "holdout_metrics.csv": "python -m src.final",
        out_dir / "sequence_seeds.csv": "python -m src.seq_model",
        out_dir / "holdout_predictions.csv": "python -m src.final",
        ROOT / "README.md": "restore README.md from git",
    }
    for path, command in needed.items():
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: {command}")
    series = pd.read_parquet(ROOT / cfg["paths"]["processed_data"])[cfg["data"]["target_col"]]
    comparison = pd.read_csv(out_dir / "report_comparison.csv", index_col="model")
    backtest = pd.read_csv(out_dir / "combined_predictions.csv", parse_dates=["date"], date_format="mixed")
    metrics = pd.read_csv(out_dir / "holdout_metrics.csv", index_col="model")
    holdout = pd.read_csv(out_dir / "holdout_predictions.csv", parse_dates=["date"])
    horizon = cfg["forecast"]["horizon_days"]
    blocks = {
        "recommendation": recommendation_block(metrics, holdout, horizon),
        "facts": facts_block(series, backtest["fold"].nunique(), backtest["date"], holdout, comparison, horizon),
        "backtest": backtest_block(comparison),
        "holdout": holdout_block(metrics),
        "adjustment": adjustment_block(comparison),
        "sequence": sequence_block(comparison, pd.read_csv(out_dir / "sequence_seeds.csv")),
    }
    path = ROOT / "README.md"
    path.write_text(fill(path.read_text(encoding="utf-8"), blocks), encoding="utf-8")
    log.info("Filled %s in %s", ", ".join(blocks), path)


if __name__ == "__main__":
    main()