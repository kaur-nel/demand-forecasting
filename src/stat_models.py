"""Statistical forecasters (SARIMA via auto_arima, Prophet), the fallback wrapper, and the comparison command.

Every forecaster has the signature (train: pd.Series, horizon: int) -> np.ndarray and uses only
the training series it is given. Statistical models are fitted on log1p(orders) unless noted.

The Black Friday window is used as an event only when the training data contains it. In earlier
folds the model has never seen a Black Friday, so it cannot know a surge is coming.
"""
import logging
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.backtest import ForecastFn, make_folds, run_backtest, split_holdout, summarize
from src.baselines import black_friday_folds, make_baselines
from src.config import ROOT, load_config

log = logging.getLogger(__name__)


# ---------- event helpers ----------
def parse_window(cfg: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    raw = cfg["events"]["black_friday_window"]
    if len(raw) != 2:
        raise ValueError("events.black_friday_window must have exactly two dates")
    start, end = pd.Timestamp(raw[0]), pd.Timestamp(raw[1])
    bf = pd.Timestamp(cfg["events"]["black_friday"])
    if not start <= bf <= end:
        raise ValueError("events.black_friday must lie inside events.black_friday_window")
    return start, end


def event_dummy(index: pd.DatetimeIndex, window: tuple[pd.Timestamp, pd.Timestamp]) -> np.ndarray:
    """1.0 on days inside the window, else 0.0."""
    return ((index >= window[0]) & (index <= window[1])).astype(float)


# ---------- forecasters ----------
def sarima_forecaster(
    window: tuple[pd.Timestamp, pd.Timestamp],
    *,
    log_scale: bool = True,
    m: int = 7,
    max_p: int = 3,
    max_q: int = 3,
    max_sp: int = 1,
    max_sq: int = 1,
) -> ForecastFn:
    """auto_arima with d=1 (from the stationarity tests) and weekly seasonality.
    The seasonal difference D is chosen by auto_arima's own test."""

    def forecast(train: pd.Series, horizon: int) -> np.ndarray:
        import pmdarima as pm

        values = train.to_numpy(dtype=float)
        y = np.log1p(values) if log_scale else values
        x_train = event_dummy(train.index, window)
        use_event = bool(x_train.any())
        exog = x_train.reshape(-1, 1) if use_event else None
        model = pm.auto_arima(
            y, X=exog, d=1, seasonal=True, m=m,
            max_p=max_p, max_q=max_q, max_P=max_sp, max_Q=max_sq,
            stepwise=True, suppress_warnings=True, error_action="ignore",
        )
        exog_future = None
        if use_event:
            future_index = pd.date_range(train.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
            exog_future = event_dummy(future_index, window).reshape(-1, 1)
        pred = np.asarray(model.predict(n_periods=horizon, X=exog_future), dtype=float)
        return np.expm1(pred) if log_scale else pred

    return forecast


def prophet_forecaster(
    window: tuple[pd.Timestamp, pd.Timestamp],
    *,
    log_scale: bool = True,
    changepoint_prior_scale: float = 0.05,
    changepoint_range: float = 0.8,
    use_event: bool = True,
    on_fit: Callable | None = None,
) -> ForecastFn:
    """Prophet with weekly seasonality, yearly seasonality OFF (one yearly cycle cannot be validated),
    and the Black Friday window as a holiday with one effect per day of the window.
    `use_event=False` drops the holiday (a diagnostic variant).
    `on_fit` receives the fitted model, so the final run can save exactly the model it forecasts with."""

    def forecast(train: pd.Series, horizon: int) -> np.ndarray:
        from prophet import Prophet

        logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
        logging.getLogger("prophet").setLevel(logging.WARNING)
        values = train.to_numpy(dtype=float)
        df = pd.DataFrame({"ds": train.index, "y": np.log1p(values) if log_scale else values})
        holidays = None
        if use_event and event_dummy(train.index, window).any():
            holidays = pd.DataFrame({
                "holiday": ["black_friday"],
                "ds": [window[0]],
                "lower_window": [0],
                "upper_window": [(window[1] - window[0]).days],
            })
        model = Prophet(
            weekly_seasonality=True,
            yearly_seasonality=False,
            daily_seasonality=False,
            holidays=holidays,
            changepoint_prior_scale=changepoint_prior_scale,
            changepoint_range=changepoint_range,
        )
        model.fit(df)
        if on_fit is not None:
            on_fit(model)
        future = model.make_future_dataframe(periods=horizon, freq="D", include_history=False)
        pred = np.asarray(model.predict(future)["yhat"], dtype=float)
        return np.expm1(pred) if log_scale else pred

    return forecast


# ---------- fallback wrapper ----------
def forecast_problem(pred: np.ndarray, train: pd.Series, horizon: int, explosion_factor: float) -> str | None:
    """Return why a forecast is unusable, or None if it is fine."""
    if pred.shape != (horizon,):
        return f"wrong shape {pred.shape}, expected ({horizon},)"
    if not np.isfinite(pred).all():
        return "non-finite values"
    limit = explosion_factor * float(train.max())
    if float(pred.max()) > limit:
        return f"exploded: forecast {float(pred.max()):.0f} is above {explosion_factor:g} x the largest training value"
    return None


def with_fallback(
    name: str,
    primary: ForecastFn,
    fallback: ForecastFn,
    *,
    min_train_days: int,
    explosion_factor: float,
    events: list[dict],
) -> ForecastFn:
    """Use `fallback` when the primary model raises, returns unusable values, or has too little data.
    Every fallback is appended to `events` with its reason, so it never passes as a normal result.
    Usable forecasts are clipped at zero."""

    def forecast(train: pd.Series, horizon: int) -> np.ndarray:
        reason = None
        if len(train) < min_train_days:
            reason = f"training shorter than {min_train_days} days"
        else:
            started = time.perf_counter()
            try:
                pred = np.asarray(primary(train, horizon), dtype=float)
                reason = forecast_problem(pred, train, horizon, explosion_factor)
                if reason is None:
                    log.info("%s fold ending %s: %.1fs", name, train.index[-1].date(), time.perf_counter() - started)
                    return np.clip(pred, 0.0, None)
            # A broad catch is deliberate: any model failure must fall back, not stop the backtest.
            except Exception as exc:  # noqa: BLE001
                reason = f"{type(exc).__name__}: {exc}"
        log.warning("%s fell back for fold ending %s: %s", name, train.index[-1].date(), reason)
        events.append({"model": name, "train_end": train.index[-1], "reason": reason})
        return fallback(train, horizon)

    return forecast


def fallback_setup(cfg: dict, events: list[dict]) -> tuple[ForecastFn, dict]:
    """The fallback forecaster and the keyword arguments `with_fallback` needs."""
    mc = cfg["models"]
    baselines = make_baselines(cfg["forecast"]["seasonal_period"])
    if mc["fallback"] not in baselines:
        raise ValueError(f"models.fallback {mc['fallback']!r} is not one of {list(baselines)}")
    wrap = {"min_train_days": mc["min_train_days"], "explosion_factor": mc["explosion_factor"], "events": events}
    return baselines[mc["fallback"]], wrap


def build_stat_models(cfg: dict, events: list[dict]) -> dict[str, ForecastFn]:
    window = parse_window(cfg)
    mc = cfg["models"]
    m = cfg["forecast"]["seasonal_period"]
    fallback, wrap = fallback_setup(cfg, events)
    sar = mc["sarima"]
    sarima_args = {"m": m, "max_p": sar["max_p"], "max_q": sar["max_q"], "max_sp": sar["max_sp"], "max_sq": sar["max_sq"]}
    pro = mc["prophet"]
    return {
        "sarima_log": with_fallback("sarima_log", sarima_forecaster(window, log_scale=True, **sarima_args), fallback, **wrap),
        "sarima_raw": with_fallback("sarima_raw", sarima_forecaster(window, log_scale=False, **sarima_args), fallback, **wrap),
        "prophet_log": with_fallback(
            "prophet_log",
            prophet_forecaster(
                window,
                log_scale=True,
                changepoint_prior_scale=pro["changepoint_prior_scale"],
                changepoint_range=pro["changepoint_range"],
            ),
            fallback,
            **wrap,
        ),
    }


DIAGNOSTIC_MODELS = ("prophet_log_no_event", "prophet_raw")


def build_diagnostic_models(cfg: dict, events: list[dict]) -> dict[str, ForecastFn]:
    """Two Prophet variants that test explanations, not candidates: they are excluded from model selection.
    `prophet_log_no_event` drops the Black Friday term; `prophet_raw` drops the log transform."""
    window = parse_window(cfg)
    fallback, wrap = fallback_setup(cfg, events)
    pro = cfg["models"]["prophet"]
    args = {"changepoint_prior_scale": pro["changepoint_prior_scale"], "changepoint_range": pro["changepoint_range"]}
    return {
        "prophet_log_no_event": with_fallback(
            "prophet_log_no_event", prophet_forecaster(window, log_scale=True, use_event=False, **args), fallback, **wrap
        ),
        "prophet_raw": with_fallback(
            "prophet_raw", prophet_forecaster(window, log_scale=False, **args), fallback, **wrap
        ),
    }


# ---------- comparison ----------
def mark_fallbacks(metrics: pd.DataFrame, events: list[dict]) -> pd.DataFrame:
    """Add used_fallback and fallback_reason columns by matching each event to its fold."""
    out = metrics.copy()
    out["used_fallback"] = False
    out["fallback_reason"] = ""
    for e in events:
        mask = (out["model"] == e["model"]) & (out["test_start"] - pd.Timedelta(days=1) == e["train_end"])
        out.loc[mask, "used_fallback"] = True
        out.loc[mask, "fallback_reason"] = e["reason"]
    return out


def summarize_with_fallbacks(metrics: pd.DataFrame) -> pd.DataFrame:
    out = summarize(metrics)
    out["n_fallback"] = metrics.groupby("model")["used_fallback"].sum().reindex(out.index).fillna(0).astype(int)
    return out


def holiday_affected_folds(folds, cfg: dict) -> list[int]:
    """The fold containing Black Friday and the two after it (Christmas, and training that ends in the holiday dip)."""
    first = black_friday_folds(folds, cfg)
    return list(range(first[0], first[0] + 3)) if first else []


def run_comparison(series: pd.Series, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, list, list[dict]]:
    f = cfg["forecast"]
    dev, _ = split_holdout(series, f["holdout_days"])
    folds = make_folds(dev.index, f["n_folds"], f["horizon_days"], f["step_days"], f["min_train_days"])
    events: list[dict] = []
    models = {**make_baselines(f["seasonal_period"]), **build_stat_models(cfg, events)}
    metrics, preds = run_backtest(dev, folds, models, f["horizon_days"], f["seasonal_period"])
    return mark_fallbacks(metrics, events), preds, folds, events


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    path = ROOT / cfg["paths"]["processed_data"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data")
    series = pd.read_parquet(path)["orders"]

    metrics, preds, folds, events = run_comparison(series, cfg)
    bf_folds = black_friday_folds(folds, cfg)
    holiday_folds = holiday_affected_folds(folds, cfg)

    out_dir = ROOT / cfg["paths"]["outputs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(out_dir / "comparison_metrics.csv", index=False)
    preds.to_csv(out_dir / "comparison_predictions.csv", index=False)

    pd.set_option("display.width", 180)
    log.info(f"\nFailed model-fold runs: {int((metrics['status'] == 'failed').sum())} of {len(metrics)}")
    log.info(f"Fallbacks used: {len(events)} (n_fallback column below; a fallback fold scores as the fallback model)\n")
    views = [
        ("All folds", metrics),
        (f"Excluding the Black Friday fold {bf_folds}", metrics[~metrics["fold"].isin(bf_folds)]),
        (f"Excluding the holiday-affected folds {holiday_folds}", metrics[~metrics["fold"].isin(holiday_folds)]),
    ]
    for title, view in views:
        log.info(f"{title} (mean over folds, sorted by MASE):")
        log.info(summarize_with_fallbacks(view).round(3).to_string())
        log.info("")
    if events:
        log.info("Fallback reasons:")
        log.info(metrics[metrics["used_fallback"]][["model", "fold", "fallback_reason"]].to_string(index=False))
    log.info(f"\nSaved results to {out_dir}")


if __name__ == "__main__":
    main()