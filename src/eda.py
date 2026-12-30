"""Exploratory analysis of the daily-orders series.

Writes figures to docs/figures/ and every number quoted later to outputs/eda_stats.json.
"""
import json
import logging

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT, load_config

matplotlib.use("Agg")
log = logging.getLogger(__name__)

WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ---------- pure helpers (unit-tested) ----------
def verdict(adf_p: float, kpss_p: float, alpha: float = 0.05) -> str:
    """ADF null = unit root. KPSS null = stationary. Combine both."""
    if adf_p < alpha and kpss_p >= alpha:
        return "stationary (ADF rejects unit root, KPSS does not reject stationarity)"
    if adf_p >= alpha and kpss_p < alpha:
        return "non-stationary (ADF does not reject unit root, KPSS rejects stationarity)"
    return "conflicting (the two tests disagree or both are inconclusive)"


def strength(component: pd.Series, resid: pd.Series) -> float:
    """Strength of a decomposition component in [0, 1]: 1 - Var(resid) / Var(component + resid)."""
    denom = float(np.var(component + resid))
    if denom == 0:
        return 0.0
    return float(max(0.0, 1.0 - np.var(resid) / denom))


def weekday_profile(orders: pd.Series, exclude: tuple | None = None) -> pd.Series:
    """Mean ratio of each weekday to the centered 7-day mean (Mon=0 ... Sun=6).
    `exclude` is an optional (start, end) date range left out of the average."""
    ratio = (orders / orders.rolling(7, center=True).mean()).dropna()
    if exclude is not None:
        ratio = ratio.loc[~ratio.index.isin(pd.date_range(*exclude))]
    return ratio.groupby(ratio.index.day_of_week).mean()


def growth_ratio(orders: pd.Series, a: tuple, b: tuple) -> float:
    """Mean daily orders in window b divided by window a. Windows are (start, end) dates."""
    wa = orders.loc[a[0]:a[1]]
    wb = orders.loc[b[0]:b[1]]
    if wa.empty or wb.empty:
        raise ValueError(f"Growth windows {a} and {b} must both fall inside the series "
                         f"({orders.index.min().date()} to {orders.index.max().date()}).")
    return float(wb.mean() / wa.mean())


# ---------- loading ----------
def load_series(cfg: dict) -> pd.DataFrame:
    path = ROOT / cfg["paths"]["processed_data"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.data")
    df = pd.read_parquet(path)
    if "orders" not in df.columns or df.empty:
        raise ValueError(f"{path} has no 'orders' column or is empty.")
    if not (df.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Series index is not continuous daily.")
    return df


# ---------- statistics ----------
def stationarity_table(series: dict[str, tuple[pd.Series, list[str]]]) -> dict:
    """ADF and KPSS for each series. KPSS p-values are truncated by statsmodels to [0.01, 0.1]."""
    import warnings

    from statsmodels.tsa.stattools import adfuller, kpss

    out = {}
    for name, (x, regs) in series.items():
        out[name] = {"n_obs": len(x)}
        for reg in regs:
            adf_stat, adf_p, *_ = adfuller(x, regression=reg, autolag="AIC", result_object=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                kpss_stat, kpss_p, *_ = kpss(x, regression=reg, nlags="auto")
            out[name][reg] = {
                "adf_stat": round(float(adf_stat), 3),
                "adf_p": round(float(adf_p), 4),
                "kpss_stat": round(float(kpss_stat), 3),
                "kpss_p_truncated_to_0.01_0.1": round(float(kpss_p), 4),
                "verdict": verdict(float(adf_p), float(kpss_p)),
            }
    return out


def stl_summary(log_orders: pd.Series):
    from statsmodels.tsa.seasonal import STL

    res = STL(log_orders, period=7, robust=True).fit()
    resid = res.resid
    mad = float((resid - resid.median()).abs().median())
    z = (resid - resid.median()) / (1.4826 * mad) if mad > 0 else resid * 0
    top = z.abs().sort_values(ascending=False).head(10)
    summary = {
        "seasonal_strength_weekly": round(strength(res.seasonal, resid), 3),
        "trend_strength": round(strength(res.trend, resid), 3),
        "top_residual_days": [{"date": str(d.date()), "resid_z": round(float(z[d]), 1)} for d in top.index],
    }
    return res, summary


# ---------- figures ----------
def save(fig, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    log.info("Saved %s", path)


def fig_overview(orders: pd.Series, bf: pd.Timestamp, path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, logy in zip(axes, (False, True)):
        ax.plot(orders.index, orders.values, lw=0.8, alpha=0.6, label="daily orders")
        ax.plot(orders.index, orders.rolling(7, center=True).mean(), lw=1.8, label="7-day mean")
        ax.axvline(bf, color="red", ls="--", lw=1, label="Black Friday 2017")
        if logy:
            ax.set_yscale("log")
            ax.set_ylabel("orders (log scale)")
        else:
            ax.set_ylabel("orders")
    axes[0].legend()
    axes[0].set_title("Olist daily orders (canceled and unavailable excluded)")
    save(fig, path)


def fig_weekday(prof_all: pd.Series, prof_ex: pd.Series, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(7)
    ax.bar(x - 0.2, prof_all.reindex(range(7)).values, width=0.4, label="all days")
    ax.bar(x + 0.2, prof_ex.reindex(range(7)).values, width=0.4, label="excluding Black Friday week")
    ax.axhline(1, color="k", lw=0.8)
    ax.set_xticks(x, WEEKDAYS)
    ax.set_ylabel("ratio to centered 7-day mean")
    ax.set_title("Weekday pattern")
    ax.legend()
    save(fig, path)


def fig_monthly(orders: pd.Series, path) -> None:
    m = orders.groupby(orders.index.to_period("M")).mean()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(m.index.astype(str), m.values)
    ax.set_ylabel("mean daily orders")
    ax.set_title("Mean daily orders per month (first and last months are partial)")
    ax.tick_params(axis="x", rotation=60)
    save(fig, path)


def fig_stl(res, path) -> None:
    fig = res.plot()
    fig.set_size_inches(11, 8)
    fig.suptitle("STL decomposition of log(1 + orders), period 7, robust", y=1.0)
    save(fig, path)


def fig_acf_pacf(d1: pd.Series, d1s7: pd.Series, path, lags: int = 35) -> None:
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    plot_acf(d1, lags=lags, ax=axes[0, 0], title="ACF: diff(1) of log orders")
    plot_pacf(d1, lags=lags, ax=axes[0, 1], method="ywm", title="PACF: diff(1) of log orders")
    plot_acf(d1s7, lags=lags, ax=axes[1, 0], title="ACF: diff(1) then diff(7)")
    plot_pacf(d1s7, lags=lags, ax=axes[1, 1], method="ywm", title="PACF: diff(1) then diff(7)")
    save(fig, path)


def eda_markdown(stats: dict) -> str:
    """The EDA findings as a generated document."""
    s = stats["series"]
    lines = [
        "# Exploratory analysis", "",
        "Generated by `python -m src.eda`. Do not edit by hand.", "",
        f"Series: {s['days']} days, {s['start']} to {s['end']}.", "",
        "## Level and trend", "",
        (f"Mean daily orders in March to July 2018 were "
         f"{stats['growth_mean_daily_orders_ratio_mar_jul_2018_vs_2017']:.2f} times those of the same months in 2017. "
         f"STL trend strength: {stats['stl']['trend_strength']:.2f} (0 to 1)."), "",
        "![Overview](figures/01_overview.png)", "", "![Monthly mean](figures/03_monthly_mean.png)", "",
        "## Weekly pattern", "",
        f"STL weekly seasonal strength: {stats['stl']['seasonal_strength_weekly']:.2f} (0 to 1).", "",
        "Ratio to the centred 7-day mean:", "",
        "| Days used | " + " | ".join(WEEKDAYS) + " |", "|---" * 8 + "|",
    ]
    for label, key in (("all", "weekday_ratio_all_days"),
                       ("excluding Black Friday week", "weekday_ratio_excluding_black_friday_week")):
        lines.append(f"| {label} | " + " | ".join(f"{stats[key][d]:.2f}" for d in WEEKDAYS) + " |")
    lines += ["", "![Weekday pattern](figures/02_weekday_profile.png)", "", "![STL](figures/04_stl.png)", "",
              "## Stationarity (ADF and KPSS)", "",
              "`c` tests around a constant, `ct` around a trend. KPSS p-values are cut off at 0.01 and 0.1.", "",
              "| Series | Regression | ADF p | KPSS p | Verdict |", "|---" * 5 + "|"]
    for name, result in stats["stationarity"].items():
        for reg in ("c", "ct"):
            if reg in result:
                r = result[reg]
                lines.append(f"| `{name}` | {reg} | {r['adf_p']:.4f} | "
                             f"{r['kpss_p_truncated_to_0.01_0.1']:.2f} | {r['verdict']} |")
    lines += ["", "![ACF and PACF](figures/05_acf_pacf.png)", ""]
    return "\n".join(lines)


# ---------- main ----------
def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    df = load_series(cfg)
    orders = df["orders"].astype(float)
    log_orders = np.log1p(orders)
    bf = pd.Timestamp(cfg["events"]["black_friday"])
    bf_window = (bf - pd.Timedelta(days=3), bf + pd.Timedelta(days=3))
    figs = ROOT / "docs" / "figures"

    prof_all = weekday_profile(orders)
    prof_ex = weekday_profile(orders, exclude=bf_window)
    res, stl = stl_summary(log_orders)
    d1 = log_orders.diff().dropna()
    d1s7 = d1.diff(7).dropna()

    stats = {
        "series": {"start": str(orders.index.min().date()), "end": str(orders.index.max().date()), "days": len(orders)},
        "weekday_ratio_all_days": {WEEKDAYS[i]: round(float(v), 3) for i, v in prof_all.items()},
        "weekday_ratio_excluding_black_friday_week": {WEEKDAYS[i]: round(float(v), 3) for i, v in prof_ex.items()},
        "stl": stl,
        "growth_mean_daily_orders_ratio_mar_jul_2018_vs_2017": round(
            growth_ratio(orders, ("2017-03-01", "2017-07-31"), ("2018-03-01", "2018-07-31")), 3),
        "stationarity": stationarity_table({
            "orders": (orders, ["c", "ct"]),
            "log_orders": (log_orders, ["c", "ct"]),
            "log_orders_diff1": (d1, ["c"]),
            "log_orders_diff1_seasdiff7": (d1s7, ["c"]),
        }),
    }

    fig_overview(orders, bf, figs / "01_overview.png")
    fig_weekday(prof_all, prof_ex, figs / "02_weekday_profile.png")
    fig_monthly(orders, figs / "03_monthly_mean.png")
    fig_stl(res, figs / "04_stl.png")
    fig_acf_pacf(d1, d1s7, figs / "05_acf_pacf.png")

    (ROOT / "docs" / "eda.md").write_text(eda_markdown(stats), encoding="utf-8")

    out = ROOT / cfg["paths"]["outputs"] / "eda_stats.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log.info(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()