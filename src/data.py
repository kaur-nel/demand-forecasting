"""Build the clean daily-orders series from the extract, using the cutoffs in config.yaml."""
import json
import logging

import numpy as np
import pandas as pd

from src.config import ROOT, load_config

log = logging.getLogger(__name__)


def load_raw(cfg: dict) -> pd.Series:
    """Read the extract and validate it. Returns orders per date, sorted by date."""
    path = ROOT / cfg["paths"]["raw_data"]
    if not path.exists():
        raise FileNotFoundError(f"Raw extract not found at {path}. Run: python -m src.extract")
    date_col, y_col = cfg["data"]["date_col"], cfg["data"]["target_col"]

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path} is empty.")
    missing = [c for c in (date_col, y_col) if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing}. Found: {list(df.columns)}")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[y_col] = pd.to_numeric(df[y_col], errors="coerce")
    if df[date_col].isna().any():
        raise ValueError(f"{int(df[date_col].isna().sum())} rows have unparseable dates.")
    if df[y_col].isna().any():
        raise ValueError(f"{int(df[y_col].isna().sum())} rows have missing or non-numeric orders.")
    if (df[y_col] < 0).any():
        raise ValueError(f"{int((df[y_col] < 0).sum())} rows have negative orders.")
    if df[date_col].duplicated().any():
        raise ValueError(f"{int(df[date_col].duplicated().sum())} duplicate dates in the extract.")

    return df.set_index(date_col)[y_col].sort_index().astype("int64")


def flag_outliers(s: pd.Series, window_weeks: int = 5, thresh: float = 4.0) -> pd.Series:
    """Flag days far from the same weekday in nearby weeks (log scale, robust z-score).
    The spread is estimated once over the whole series, so quiet stretches don't
    produce false alarms. Flag only; values are never changed."""
    x = np.log1p(s.astype(float))
    ref = pd.Series(np.nan, index=x.index)
    for _, g in x.groupby(x.index.day_of_week):
        ref.loc[g.index] = g.rolling(window_weeks, center=True, min_periods=3).median()
    r = x - ref
    mad = (r - r.median()).abs().median()
    if np.isnan(mad) or mad == 0:
        return pd.Series(False, index=s.index)
    z = (r - r.median()) / (1.4826 * mad)
    return (z.abs() > thresh).fillna(False).astype(bool)


def build_series(raw: pd.Series, cfg: dict) -> pd.DataFrame:
    """Apply cutoffs, reindex to every calendar day, flag filled days and outliers.
    A calendar day missing from the extract means no orders that day, so it is
    filled with 0 and flagged in `is_filled`."""
    start_cfg, end_cfg = cfg["series"]["start_date"], cfg["series"]["end_date"]
    if start_cfg is None or end_cfg is None:
        raise ValueError("series.start_date and series.end_date must be set in configs/config.yaml")
    start, end = pd.Timestamp(start_cfg), pd.Timestamp(end_cfg)
    if start >= end:
        raise ValueError(f"start_date {start.date()} must be before end_date {end.date()}")
    if start < raw.index.min() or end > raw.index.max():
        raise ValueError(
            f"Cutoffs {start.date()} to {end.date()} fall outside the extract "
            f"({raw.index.min().date()} to {raw.index.max().date()})"
        )

    idx = pd.date_range(start, end, freq="D", name="date")
    out = raw.reindex(idx).to_frame("orders")
    out["is_filled"] = out["orders"].isna()
    out["orders"] = out["orders"].fillna(0).astype("int64")
    out["is_outlier"] = flag_outliers(out["orders"])
    return out


def quality_report(raw: pd.Series, out: pd.DataFrame, cfg: dict) -> dict:
    start, end = out.index.min(), out.index.max()
    report = {
        "extract_days": len(raw),
        "extract_first_date": str(raw.index.min().date()),
        "extract_last_date": str(raw.index.max().date()),
        "series_start": str(start.date()),
        "series_end": str(end.date()),
        "series_days": len(out),
        "series_months_approx": round(len(out) / 30.44, 1),
        "extract_days_dropped_before_start": int((raw.index < start).sum()),
        "extract_days_dropped_after_end": int((raw.index > end).sum()),
        "orders_in_series": int(out["orders"].sum()),
        "filled_days_in_series": int(out["is_filled"].sum()),
        "zero_order_days": int((out["orders"] == 0).sum()),
        "min_daily_orders": int(out["orders"].min()),
        "max_daily_orders": int(out["orders"].max()),
        "outlier_days_flagged": int(out["is_outlier"].sum()),
        "outlier_dates": [str(d.date()) for d in out.index[out["is_outlier"]]],
    }
    bf = pd.Timestamp(cfg["events"]["black_friday"])
    if start <= bf <= end:
        win = out.loc[bf - pd.Timedelta(days=4): bf + pd.Timedelta(days=3), "orders"]
        report["black_friday_window_orders"] = {str(k.date()): int(v) for k, v in win.items()}
        report["black_friday_flagged_as_outlier"] = bool(out.loc[bf, "is_outlier"])
    return report


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    raw = load_raw(cfg)
    out = build_series(raw, cfg)
    report = quality_report(raw, out, cfg)

    out_dir = ROOT / cfg["paths"]["outputs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    proc = ROOT / cfg["paths"]["processed_data"]
    proc.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(proc)
    log.info(json.dumps(report, indent=2))
    log.info("Saved %s", proc)


if __name__ == "__main__":
    main()