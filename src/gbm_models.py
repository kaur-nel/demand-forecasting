"""Direct, origin-anchored LightGBM forecasters and the command that compares them with the saved results.

One model is trained per fold on stacked rows (origin o, horizon h): "standing at day o, predict day o+h".
Every feature is computed from data up to and including the origin, so nothing needs to be fed back
and errors cannot compound across the 28 days.

Two variants, as the spec asks:
  lgbm_ratio  target = orders[o+h] / A_o, where A_o is the mean of the last 28 days up to o;
              features that are levels are divided by A_o too. The forecast is multiplied back by A_o.
  lgbm_raw    no adjustment: raw orders as target and raw levels as features.
  lgbm_ratio_median  ablation of lgbm_ratio: the anchor is the MEDIAN of the last 28 days, which a
              4-day surge or a short holiday dip barely moves. It targets the one-sided errors the
              mean anchor produced in the Black Friday and Christmas folds. It is an ablation, not a
              candidate: it is shown in every table but excluded from the selection rule.

Lag naming: `lag_k` is the value k-1 days before the origin, so `lag_1` is the origin day itself, the
latest value known when the forecast is made. This differs from a recursive model, where lag 1 is the
day before the day being predicted.

The Black Friday features are used only when the training data contains the window, as for the other
models: in earlier folds the model cannot know a surge is coming.

Deliberately NOT features: day of month, month, or a time index. With one yearly cycle in the data they
would let the model memorise single dates (the December dip, the Black Friday surge) and act as a yearly
seasonality that cannot be validated. For the same reason `days_to_black_friday` is set to one constant
for every date more than 7 days from Black Friday, instead of a clipped count that would work as a
"before / after the surge" time index.
"""
import logging

import numpy as np
import pandas as pd

from src.backtest import ForecastFn, make_folds, run_backtest, split_holdout
from src.baselines import black_friday_folds, make_baselines
from src.config import ROOT, load_config
from src.stat_models import (
    DIAGNOSTIC_MODELS,
    build_diagnostic_models,
    event_dummy,
    fallback_setup,
    holiday_affected_folds,
    mark_fallbacks,
    parse_window,
    summarize_with_fallbacks,
    with_fallback,
)

log = logging.getLogger(__name__)

LAGS = (1, 7, 14, 28)
N_ANALOGS = 4  # same weekday as the target day, over the last 4 weeks up to the origin
SELECTION_BARS = ("seasonal_naive", "seasonal_avg_4w")
ABLATION_MODELS = ("lgbm_ratio_median",)
ANCHOR_STATS = ("mean", "median")
EVENT_NEAR_DAYS = 7  # days_to_black_friday is informative only within this many days of the event
EVENT_FAR = 99.0     # one value for every date farther away, before or after, so it cannot act as a time index


# ---------- features ----------
def _trailing(y: np.ndarray, window: int, how: str) -> np.ndarray:
    """Mean, median or std of the `window` values ending at each position (inclusive). NaN until the window is full."""
    s = pd.Series(y).rolling(window)
    if how == "mean":
        return s.mean().to_numpy()
    if how == "median":
        return s.median().to_numpy()
    return s.std(ddof=0).to_numpy()


def build_matrix(
    y: np.ndarray,
    start: pd.Timestamp,
    origins,
    horizons,
    *,
    ratio: bool,
    window: tuple[pd.Timestamp, pd.Timestamp],
    black_friday: pd.Timestamp,
    use_event: bool,
    anchor_days: int = 28,
    anchor_stat: str = "mean",
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Features for rows (origin position, horizon). `y` is indexed by position, day 0 is `start`.

    Returns (features, scale, target_positions). `scale` is the anchor A_o for the ratio variant and 1 for
    the raw variant. Features use y[:o + 1] only; the target position o + h is returned for the caller and
    never read here."""
    y = np.asarray(y, dtype=float)
    o = np.asarray(origins, dtype=int)
    h = np.asarray(horizons, dtype=int)
    if o.shape != h.shape or o.ndim != 1 or o.size == 0:
        raise ValueError("origins and horizons must be non-empty 1-D arrays of the same length")
    if not np.isfinite(y).all():
        raise ValueError("series contains NaN or inf")
    if (h < 1).any():
        raise ValueError("horizons must be at least 1")
    if (o < anchor_days - 1).any() or (o > len(y) - 1).any():
        raise ValueError(f"origins must lie between {anchor_days - 1} and {len(y) - 1}")

    if anchor_stat not in ANCHOR_STATS:
        raise ValueError(f"anchor_stat must be one of {ANCHOR_STATS}, got {anchor_stat!r}")
    level = _trailing(y, anchor_days, "mean")[o]
    anchor = _trailing(y, anchor_days, anchor_stat)[o]
    if ratio and not (anchor > 0).all():
        raise ValueError(f"trailing {anchor_stat} is zero for at least one origin; the ratio target is undefined")
    scale = anchor if ratio else np.ones(o.size)

    feats: dict[str, np.ndarray] = {}
    for k in LAGS:
        feats[f"lag_{k}"] = y[o - (k - 1)] / scale
    k0 = -(-h // 7)  # first week count whose same-weekday day is on or before the origin
    analogs = np.stack([y[o + h - 7 * (k0 + j)] for j in range(N_ANALOGS)])
    feats["same_weekday_last"] = analogs[0] / scale
    feats["same_weekday_mean"] = analogs.mean(axis=0) / scale
    feats["mean_7"] = _trailing(y, 7, "mean")[o] / scale
    feats["std_7"] = _trailing(y, 7, "std")[o] / scale
    feats["std_28"] = _trailing(y, 28, "std")[o] / scale
    if not ratio:
        feats["mean_28"] = level

    dates = pd.DatetimeIndex(start + pd.to_timedelta(o + h, unit="D"))
    feats["horizon"] = h.astype(float)
    feats["weekday"] = dates.day_of_week.to_numpy().astype(float)
    if use_event:
        feats["is_black_friday"] = (dates == black_friday).astype(float)
        feats["is_cyber_week"] = event_dummy(dates, window)
        days_to = np.asarray((dates - black_friday).days, dtype=float)
        feats["days_to_black_friday"] = np.where(np.abs(days_to) <= EVENT_NEAR_DAYS, days_to, EVENT_FAR)
    return pd.DataFrame(feats), scale, o + h


def _validate_train(train: pd.Series, horizon: int, anchor_days: int) -> None:
    if horizon < 1:
        raise ValueError(f"horizon must be at least 1, got {horizon}")
    if not isinstance(train.index, pd.DatetimeIndex):
        raise TypeError("train must have a DatetimeIndex")
    if len(train) < anchor_days + 2:
        raise ValueError(f"train has {len(train)} days, need at least {anchor_days + 2}")
    if not (train.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("train index must be continuous daily")
    values = train.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("train contains NaN or inf")
    if (values < 0).any():
        raise ValueError("train contains negative orders")


def training_set(
    y: np.ndarray,
    start: pd.Timestamp,
    horizon: int,
    *,
    ratio: bool,
    window: tuple[pd.Timestamp, pd.Timestamp],
    black_friday: pd.Timestamp,
    use_event: bool,
    anchor_days: int,
    anchor_stat: str = "mean",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Every (origin, h) pair whose target day is inside the training data. Origins with a zero anchor are skipped."""
    n = len(y)
    anchor = _trailing(y, anchor_days, anchor_stat if anchor_stat in ANCHOR_STATS else "mean")
    origins: list[int] = []
    horizons: list[int] = []
    for o in range(anchor_days - 1, n - 1):
        if ratio and not anchor[o] > 0:
            continue
        top = min(horizon, n - 1 - o)
        origins.extend([o] * top)
        horizons.extend(range(1, top + 1))
    if not origins:
        raise ValueError("no usable training rows")
    x, scale, target_pos = build_matrix(
        y, start, origins, horizons, ratio=ratio, window=window, black_friday=black_friday,
        use_event=use_event, anchor_days=anchor_days, anchor_stat=anchor_stat,
    )
    return x, y[target_pos] / scale


# ---------- forecaster ----------
def lgbm_forecaster(
    window: tuple[pd.Timestamp, pd.Timestamp],
    black_friday: pd.Timestamp,
    *,
    ratio: bool,
    params: dict,
    anchor_days: int = 28,
    ratio_clip: float = 10.0,
    seed: int = 42,
    anchor_stat: str = "mean",
) -> ForecastFn:
    """Direct multi-step LightGBM with fixed, untuned parameters. Forecasts are clipped at 0
    (and the predicted ratio at `ratio_clip`)."""

    def forecast(train: pd.Series, horizon: int) -> np.ndarray:
        import lightgbm as lgb

        _validate_train(train, horizon, anchor_days)
        y = train.to_numpy(dtype=float)
        start = train.index[0]
        use_event = bool(event_dummy(train.index, window).any())
        common = {"ratio": ratio, "window": window, "black_friday": black_friday,
                  "use_event": use_event, "anchor_days": anchor_days, "anchor_stat": anchor_stat}
        x_train, target = training_set(y, start, horizon, **common)
        model = lgb.LGBMRegressor(**params, random_state=seed, n_jobs=1, deterministic=True,
                                  force_row_wise=True, verbose=-1)
        model.fit(x_train, target)
        origin = len(y) - 1
        x_new, scale, _ = build_matrix(y, start, [origin] * horizon, range(1, horizon + 1), **common)
        pred = np.asarray(model.predict(x_new), dtype=float)
        if ratio:
            pred = np.clip(pred, 0.0, ratio_clip) * scale
        return np.clip(pred, 0.0, None)

    return forecast


def build_lgbm_models(cfg: dict, events: list[dict]) -> dict[str, ForecastFn]:
    lc = cfg["models"]["lgbm"]
    window = parse_window(cfg)
    black_friday = pd.Timestamp(cfg["events"]["black_friday"])
    fallback, wrap = fallback_setup(cfg, events)
    wrap = {**wrap, "min_train_days": lc["min_train_days"]}
    common = {"params": lc["params"], "anchor_days": lc["anchor_days"], "ratio_clip": lc["ratio_clip"], "seed": cfg["seed"]}
    return {
        "lgbm_ratio": with_fallback(
            "lgbm_ratio", lgbm_forecaster(window, black_friday, ratio=True, **common), fallback, **wrap
        ),
        "lgbm_raw": with_fallback(
            "lgbm_raw", lgbm_forecaster(window, black_friday, ratio=False, **common), fallback, **wrap
        ),
        "lgbm_ratio_median": with_fallback(
            "lgbm_ratio_median",
            lgbm_forecaster(window, black_friday, ratio=True, anchor_stat="median", **common),
            fallback,
            **wrap,
        ),
    }


# ---------- comparison with the saved results ----------
def check_same_plan(saved: pd.DataFrame, new: pd.DataFrame) -> None:
    """The saved comparison and the new run must use the same folds, or their numbers cannot be compared."""
    def plan(df: pd.DataFrame) -> list[tuple[int, str]]:
        pairs = df[["fold", "test_start"]].drop_duplicates()
        return sorted((int(f), str(pd.Timestamp(t).date())) for f, t in zip(pairs["fold"], pairs["test_start"], strict=True))

    if plan(saved) != plan(new):
        raise ValueError(
            "outputs/comparison_metrics.csv was made with a different fold plan than this run. "
            "Rerun: python -m src.stat_models"
        )


def selection_table(metrics: pd.DataFrame, bf_folds: list[int], holiday_folds: list[int], baselines: list[str]) -> pd.DataFrame:
    """The rule fixed before the results: rank by mean MASE over all folds, also show the view without folds 4 to 6.
    A model counts as an improvement only if it beats both seasonal_naive and seasonal_avg_4w in that view.
    Baselines, diagnostic variants and ablations are not candidates."""
    ok = metrics[metrics["status"] == "ok"]
    views = {
        "all": ok,
        "no_bf_fold": ok[~ok["fold"].isin(bf_folds)],
        "no_holiday_folds": ok[~ok["fold"].isin(holiday_folds)],
    }
    mase = pd.DataFrame({k: v.groupby("model")["mase"].mean() for k, v in views.items()})
    rows = []
    for model in mase.index:
        if model in baselines or model in DIAGNOSTIC_MODELS or model in ABLATION_MODELS:
            continue
        row: dict = {"model": model, **{f"mase_{k}": mase.loc[model, k] for k in views}}
        for k in views:
            row[f"beats_both_bars_{k}"] = bool(all(mase.loc[model, k] < mase.loc[b, k] for b in SELECTION_BARS))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("mase_all").reset_index(drop=True)


def run_new_models(series: pd.Series, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, list, list[dict]]:
    f = cfg["forecast"]
    dev, _ = split_holdout(series, f["holdout_days"])
    folds = make_folds(dev.index, f["n_folds"], f["horizon_days"], f["step_days"], f["min_train_days"])
    events: list[dict] = []
    models = {**build_lgbm_models(cfg, events), **build_diagnostic_models(cfg, events)}
    metrics, preds = run_backtest(dev, folds, models, f["horizon_days"], f["seasonal_period"])
    return mark_fallbacks(metrics, events), preds, folds, events


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    path = ROOT / cfg["paths"]["processed_data"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data")
    out_dir = ROOT / cfg["paths"]["outputs"]
    saved_path = out_dir / "comparison_metrics.csv"
    saved_pred_path = out_dir / "comparison_predictions.csv"
    if not saved_path.exists() or not saved_pred_path.exists():
        raise FileNotFoundError("Saved comparison not found. Run: python -m src.stat_models")
    series = pd.read_parquet(path)["orders"]

    metrics, preds, folds, events = run_new_models(series, cfg)
    saved = pd.read_csv(saved_path)
    check_same_plan(saved, metrics)
    clash = set(saved["model"]) & set(metrics["model"])
    if clash:
        raise ValueError(f"Models already in the saved comparison: {sorted(clash)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "lgbm_metrics.csv", index=False)
    preds.to_csv(out_dir / "lgbm_predictions.csv", index=False)
    combined = pd.concat([saved, metrics], ignore_index=True)
    combined.to_csv(out_dir / "combined_metrics.csv", index=False)
    pd.concat([pd.read_csv(saved_pred_path, parse_dates=["date"]), preds], ignore_index=True).to_csv(
        out_dir / "combined_predictions.csv", index=False
    )

    bf_folds = black_friday_folds(folds, cfg)
    holiday_folds = holiday_affected_folds(folds, cfg)
    pd.set_option("display.width", 200)
    log.info(f"\nNew model-fold runs: {len(metrics)}, failed: {int((metrics['status'] == 'failed').sum())}, fallbacks: {len(events)}")
    log.info("Diagnostic variants and ablations (not candidates): " + ", ".join(DIAGNOSTIC_MODELS + ABLATION_MODELS) + "\n")
    views = [
        ("All folds", combined),
        (f"Excluding the Black Friday fold {bf_folds}", combined[~combined["fold"].isin(bf_folds)]),
        (f"Excluding the holiday-affected folds {holiday_folds}", combined[~combined["fold"].isin(holiday_folds)]),
    ]
    for title, view in views:
        log.info(f"{title} (mean over folds, sorted by MASE):")
        log.info(summarize_with_fallbacks(view).round(3).to_string())
        log.info("")
    log.info("Selection rule (candidates only; 'beats_both_bars' = beats seasonal_naive and seasonal_avg_4w in that view):")
    log.info(selection_table(combined, bf_folds, holiday_folds, list(make_baselines(cfg["forecast"]["seasonal_period"]))).round(3).to_string(index=False))
    for col in ("mae", "bias"):
        log.info(f"\n{col.upper()} per fold:")
        log.info(combined.pivot(index="fold", columns="model", values=col).round(1).to_string())
    if events:
        log.info("\nFallback reasons:")
        log.info(metrics[metrics["used_fallback"]][["model", "fold", "fallback_reason"]].to_string(index=False))
    log.info(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()