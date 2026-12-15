"""Streamlit forecast page. Run from the project root: python -m streamlit run src/app.py

It only reads saved files (nothing is fitted here): the processed series, the forecast CSVs in the
outputs folder and, when present, the holdout metrics.
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import ROOT, load_config

HISTORY_DAYS = 120


def find_forecasts(out_dir: Path) -> dict[str, Path]:
    return {p.stem: p for p in sorted(out_dir.glob("forecast_*.csv"))}


def holdout_row(out_dir: Path, model: str) -> pd.Series | None:
    path = out_dir / "holdout_metrics.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path, index_col="model")
    return table.loc[model] if model in table.index else None


def chart_frame(history: pd.Series, forecast: pd.DataFrame) -> pd.DataFrame:
    """Actual history and forecast (with interval bounds if the file has them) on one date index."""
    actual = history.iloc[-HISTORY_DAYS:].rename("actual")
    columns = [c for c in ("y_pred", "lo_80", "hi_80") if c in forecast.columns]
    ahead = forecast.set_index("date")[columns].rename(
        columns={"y_pred": "forecast", "lo_80": "lower 80%", "hi_80": "upper 80%"})
    return pd.concat([actual, ahead], axis=1)


def main() -> None:
    cfg = load_config()
    st.set_page_config(page_title="Olist order forecast", layout="wide")
    st.title("Daily order forecast")
    st.caption("Olist orders per day, excluding canceled and unavailable orders.")

    data_path = ROOT / cfg["paths"]["processed_data"]
    out_dir = ROOT / cfg["paths"]["outputs"]
    forecasts = find_forecasts(out_dir)
    if not data_path.exists() or not forecasts:
        st.error("No data or forecast found. Run python -m src.data and then python -m src.forecast.")
        return

    name = st.selectbox("Forecast file", list(forecasts))
    forecast = pd.read_csv(forecasts[name], parse_dates=["date"])
    model = forecast["model"].iloc[0]
    history = pd.read_parquet(data_path)["orders"]

    if "fallback_reason" in forecast.columns:
        st.warning(f"The model was not used, a fallback was: {forecast['fallback_reason'].iloc[0]}")
    st.line_chart(chart_frame(history, forecast))

    row = holdout_row(out_dir, model)
    if row is not None:
        left, right = st.columns(2)
        left.metric(f"Holdout MAE of {model} (orders per day)", f"{row['mae']:.1f}")
        right.metric("Observed coverage of the nominal 80% interval", f"{row['cov80']:.0%}")
    st.info("Treat this as indicative. The history holds one Black Friday and under two years of data, "
            "and the intervals covered fewer days than their nominal level on the holdout.")
    st.dataframe(forecast.drop(columns="model"), hide_index=True)


if __name__ == "__main__":
    main()