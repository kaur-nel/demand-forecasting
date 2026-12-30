"""Prediction intervals and a coverage check, built from the saved backtest predictions (no refitting).

Method: empirical residual intervals on the log1p scale. For fold k, the residuals
log1p(actual) - log1p(forecast) of folds 1..k-1 give the interval offsets: the (1-level)/2 and
1-(1-level)/2 quantiles. Those offsets are applied to fold k's forecasts and mapped back with expm1;
lower bounds are clipped at 0. Relative residuals are used because the level of orders grew from
about 60 to about 230 a day, so absolute errors from early folds would not transfer.

No leakage: the residuals of fold k-1 are known when fold k is forecast, because fold k-1's test window
ends the day before fold k's test window starts. Fold k's own errors and later folds are never used.

Limits: the series shifts over time (level steps, one Black Friday), so the residuals of earlier folds
need not describe later ones and coverage is not guaranteed. The coverage check shows how far off it is.
"""
import logging

import numpy as np
import pandas as pd

from src.config import ROOT, load_config

log = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["model", "fold", "date", "y_true", "y_pred"]


def _label(level: float) -> str:
    return str(round(level * 100))


def load_predictions(path) -> pd.DataFrame:
    """Read a predictions CSV. Dates may be written as `2017-08-15` or `2017-08-15 00:00:00` (an older
    combined file has both); each is parsed on its own so a mix does not leave the column as text."""
    preds = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in preds.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}. Found: {list(preds.columns)}")
    preds["date"] = pd.to_datetime(preds["date"], format="mixed", errors="coerce")
    if preds["date"].isna().any():
        raise ValueError(f"{int(preds['date'].isna().sum())} rows in {path} have unparseable dates")
    return preds


def validate_predictions(preds: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in preds.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Found: {list(preds.columns)}")
    if preds.empty:
        raise ValueError("No predictions given")
    values = preds[["y_true", "y_pred"]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("y_true and y_pred must be finite")
    if (values < 0).any():
        raise ValueError("y_true and y_pred must be non-negative (log1p scale)")


def add_horizon(preds: pd.DataFrame) -> pd.DataFrame:
    """Sort and add `horizon` (1 = first day after the training end) within each model and fold."""
    out = preds.sort_values(["model", "fold", "date"]).reset_index(drop=True)
    out["horizon"] = out.groupby(["model", "fold"]).cumcount() + 1
    return out


def add_intervals(preds: pd.DataFrame, levels: list[float], min_calibration_folds: int) -> pd.DataFrame:
    """Add lo_<pct> and hi_<pct> columns. Folds with fewer than `min_calibration_folds` earlier folds get no interval
    and are dropped. Every model is calibrated only on its own earlier errors."""
    validate_predictions(preds)
    if not levels or any(not 0 < lv < 1 for lv in levels):
        raise ValueError(f"levels must be between 0 and 1, got {levels}")
    if min_calibration_folds < 1:
        raise ValueError("min_calibration_folds must be at least 1")
    data = add_horizon(preds)
    data["resid"] = np.log1p(data["y_true"].to_numpy(dtype=float)) - np.log1p(data["y_pred"].to_numpy(dtype=float))
    parts = []
    for model, g in data.groupby("model"):
        folds = sorted(g["fold"].unique())
        for i, k in enumerate(folds):
            if i < min_calibration_folds:
                continue
            calibration = g.loc[g["fold"].isin(folds[:i]), "resid"].to_numpy()
            cur = g[g["fold"] == k].copy()
            base = np.log1p(cur["y_pred"].to_numpy(dtype=float))
            for lv in levels:
                tail = (1 - lv) / 2
                q_lo, q_hi = np.quantile(calibration, [tail, 1 - tail])
                cur[f"lo_{_label(lv)}"] = np.clip(np.expm1(base + q_lo), 0.0, None)
                cur[f"hi_{_label(lv)}"] = np.expm1(base + q_hi)
            cur["n_calibration"] = len(calibration)
            parts.append(cur)
            log.debug("%s fold %s: %d calibration residuals", model, k, len(calibration))
    if not parts:
        raise ValueError(
            f"No fold has {min_calibration_folds} earlier folds to calibrate on; "
            "check the predictions file or lower intervals.min_calibration_folds"
        )
    return pd.concat(parts, ignore_index=True).drop(columns="resid")


def interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, level: float) -> np.ndarray:
    """Winkler interval score: width plus a penalty of 2/alpha times the miss distance. Lower is better."""
    alpha = 1 - level
    return (hi - lo) + (2 / alpha) * np.clip(lo - y, 0, None) + (2 / alpha) * np.clip(y - hi, 0, None)


def summarize_level(iv: pd.DataFrame, level: float) -> pd.DataFrame:
    """Per model: share of actuals inside the interval, mean width (orders and relative to the forecast), interval score."""
    lab = _label(level)
    lo, hi = iv[f"lo_{lab}"], iv[f"hi_{lab}"]
    df = pd.DataFrame({
        "model": iv["model"],
        "inside": (iv["y_true"] >= lo) & (iv["y_true"] <= hi),
        "width": hi - lo,
        "rel_width": (hi - lo) / (iv["y_pred"] + 1.0),
        "score": interval_score(iv["y_true"].to_numpy(dtype=float), lo.to_numpy(dtype=float),
                                hi.to_numpy(dtype=float), level),
    })
    out = df.groupby("model").agg(n=("inside", "size"), coverage=("inside", "mean"), width=("width", "mean"),
                                  rel_width=("rel_width", "mean"), score=("score", "mean"))
    return out.sort_values("score")


def coverage_by(iv: pd.DataFrame, level: float, by: str) -> pd.DataFrame:
    """Coverage of every model split by a column (`fold`, or `week` = week of the horizon)."""
    lab = _label(level)
    df = iv.assign(
        inside=(iv["y_true"] >= iv[f"lo_{lab}"]) & (iv["y_true"] <= iv[f"hi_{lab}"]),
        week=(iv["horizon"] - 1) // 7 + 1,
    )
    return df.pivot_table(index=by, columns="model", values="inside", aggfunc="mean")


def holiday_folds_from_predictions(preds: pd.DataFrame, black_friday: pd.Timestamp) -> list[int]:
    """The fold whose test window contains Black Friday and the two after it (same rule as the other modules)."""
    spans = preds.groupby("fold")["date"].agg(["min", "max"])
    hit = spans[(spans["min"] <= black_friday) & (black_friday <= spans["max"])]
    if hit.empty:
        return []
    first = int(hit.index[0])
    return [first, first + 1, first + 2]


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    ic = cfg["intervals"]
    levels = [float(x) for x in ic["levels"]]
    out_dir = ROOT / cfg["paths"]["outputs"]
    path = out_dir / "combined_predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.stat_models, then python -m src.gbm_models")
    preds = load_predictions(path)
    iv = add_intervals(preds, levels, ic["min_calibration_folds"])
    iv.to_csv(out_dir / "interval_predictions.csv", index=False)

    bf = pd.Timestamp(cfg["events"]["black_friday"])
    holiday = holiday_folds_from_predictions(preds, bf)
    eval_folds = [int(f) for f in sorted(iv["fold"].unique())]
    ordinary = [f for f in eval_folds if f not in holiday]
    views = {f"folds {eval_folds[0]}-{eval_folds[-1]}": iv, f"ordinary folds {ordinary}": iv[iv["fold"].isin(ordinary)]}
    pd.set_option("display.width", 200)
    log.info(f"Intervals from the residuals of earlier folds only; evaluated on folds {eval_folds} "
          f"({int(iv.groupby('model').size().iloc[0])} days per model).")
    log.info("coverage = share of actuals inside the interval (nominal = the level); width in orders; "
          "rel_width = width / (forecast + 1); score = interval score, lower is better.\n")
    rows = []
    for lv in levels:
        for name, view in views.items():
            table = summarize_level(view, lv)
            log.info(f"{_label(lv)}% interval, {name}:")
            log.info(table.round(3).to_string())
            log.info("")
            rows.append(table.reset_index().assign(level=lv, view=name))
    pd.concat(rows, ignore_index=True).to_csv(out_dir / "interval_coverage.csv", index=False)

    main_level = levels[0]
    for by in ("fold", "week"):
        log.info(f"{_label(main_level)}% coverage by {by}:")
        log.info(coverage_by(iv, main_level, by).round(2).to_string())
        log.info("")
    window = cfg["events"]["black_friday_window"]
    in_window = iv[(iv["date"] >= pd.Timestamp(window[0])) & (iv["date"] <= pd.Timestamp(window[1]))]
    if not in_window.empty:
        lab = _label(main_level)
        hit = (in_window["y_true"] >= in_window[f"lo_{lab}"]) & (in_window["y_true"] <= in_window[f"hi_{lab}"])
        log.info(f"{lab}% coverage on the Black Friday window days ({window[0]} to {window[1]}, "
              f"{len(in_window) // in_window['model'].nunique()} days per model):")
        log.info(hit.groupby(in_window["model"]).mean().round(2).to_string())
    log.info(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()