# Demand forecasting: daily orders for an online marketplace

<div align="left">
  <img src="https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54" alt="Python" />
  <img src="https://img.shields.io/badge/PostgreSQL-316192?style=for-the-badge&logo=postgresql&logoColor=white" alt="PostgreSQL" />
  <img src="https://img.shields.io/badge/Prophet-4A90E2?style=for-the-badge" alt="Prophet" />
  <img src="https://img.shields.io/badge/LightGBM-02569B?style=for-the-badge" alt="LightGBM" />
  <img src="https://img.shields.io/badge/statsmodels-2B5B84?style=for-the-badge" alt="statsmodels" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white" alt="Docker" />
  <img src="https://img.shields.io/badge/GNU%20Make-A42E2B?style=for-the-badge" alt="Make" />
</div>

Forecasts the number of orders per day for the Olist Brazilian e-commerce data with a time-based
backtest, a holdout that is evaluated once, honest baselines and prediction intervals.
Every number below is written by `make readme` from the saved results; none is typed in by hand.

## Recommendation and audience

<!-- BEGIN:recommendation -->
- **Audience:** a demand or capacity planner at an online marketplace.
- **Decision:** how many orders to prepare for on each of the next 28 days (packing and support staffing, carrier pickups).
- **Key numbers (untouched holdout, 210 orders per day on average):** average miss per day, in orders and as a share of that average: `prophet_log` 67.4 (32%); `seasonal_avg_4w` 61.0 (29%); `seasonal_naive` 71.3 (34%). `prophet_log` beats `seasonal_naive` on MASE: **yes**.
- **Recommendation:** `prophet_log` was chosen before the holdout, but `seasonal_avg_4w` had the lowest holdout error (61.0 vs 67.4 orders per day). Preferring `seasonal_avg_4w` is a judgment made after seeing the holdout, not a tested selection. Use the forecast as a planning range, not a promise.
- **Caveats:** the nominal 80% interval held 49% of holdout days for `prophet_log`; the history holds one Black Friday; the latest dates of the data extract are incomplete, so a forecast past its end cannot be checked against actuals.
<!-- END:recommendation -->

## Problem

A planner has to decide how much capacity to prepare before the orders arrive. The question here is
how many orders will be placed on each of the next days, how wrong such a forecast typically is, and
whether a forecasting model is worth more than a simple rule.

## Data

Order timestamps come from the Olist public dataset, loaded into PostgreSQL in the first project of
this portfolio (the Olist SQL analysis). Orders with the statuses listed in `configs/config.yaml`
(canceled and unavailable) are excluded. The extract is cut where the raw data stops being complete,
and the weeks of the platform launch are dropped.

**Definition of the target:** the number of distinct orders per calendar day of
`order_purchase_timestamp`, taken as stored (no time-zone conversion), excluding canceled and unavailable orders.
What the exploratory analysis found: [`docs/eda.md`](docs/eda.md).

<!-- BEGIN:facts -->
- **Series:** 567 days of orders, 2017-01-30 to 2018-08-19.
- **Backtest:** 10 rolling-origin folds of 28 days, test days 2017-08-15 to 2018-05-21.
- **Holdout:** 90 days, 2018-05-22 to 2018-08-19, evaluated once.
- **Models:** 13 compared in the backtest (5 candidates, 4 baselines, 3 diagnostics or ablations, 1 added afterwards).
- **Numbers produced on:** Linux, Python 3.12.3. SARIMA, Prophet and the neural network can give slightly different values on other systems.
<!-- END:facts -->

## Method

- **Rolling-origin backtest.** Each fold trains on everything before its test window and forecasts the
  next block of days; the windows do not overlap and the training window grows. A random split would
  leak the future into the past.
- **Final holdout.** The last days of the series were not used for any decision until one final run.
  The model and the rule for choosing it were fixed beforehand. The holdout is forecast in blocks of the same
  length as the backtest horizon, each block refitted on all earlier days.
- **Metrics.** MAE, RMSE, sMAPE, bias and MASE (scaled by the in-sample same-weekday naive error), always
  against baselines: naive, seasonal naive, a 28-day moving average and a four-week same-weekday average.
- **Models.** SARIMA (log and raw scale), Prophet with a Black Friday term, and a direct LightGBM trained on
  features known at the forecast origin, plus a PyTorch network added later (below). Parameters are fixed or library defaults, not tuned on the judged folds.
- **Black Friday.** The history holds a single Black Friday, so results are shown with and without it and
  without the holiday-affected folds.
- **Intervals.** Empirical quantiles of earlier forecast errors on the log scale; coverage is measured, not assumed.
- **Fallbacks.** A model that fails or returns an unusable forecast is replaced by a baseline, and the
  output says so.

## Results

### Backtest

<!-- BEGIN:backtest -->
| Model | Role | MASE, all folds | MASE, no Black Friday days | MASE, no holiday folds | 80% interval coverage, ordinary folds |
|---|---|---|---|---|---|
| `prophet_log` | candidate | 1.618 | 1.339 | 0.880 | 0.90 |
| `lgbm_raw` | candidate | 1.782 | 1.504 | 0.856 | 0.93 |
| `sarima_raw` | candidate | 1.798 | 1.520 | 0.914 | 0.94 |
| `seasonal_avg_4w` | baseline | 1.811 | 1.533 | 0.854 | 0.96 |
| `nbeats_mlp` | extension | 1.836 | 1.553 | 1.152 | 0.93 |
| `moving_average_28` | baseline | 2.024 | 1.751 | 1.200 | 0.90 |
| `seasonal_naive` | baseline | 2.042 | 1.775 | 0.938 | 0.98 |
| `sarima_log` | candidate | 2.075 | 1.798 | 0.893 | 0.99 |
| `lgbm_ratio` | candidate | 2.140 | 1.861 | 0.865 | 0.99 |
| `naive` | baseline | 2.625 | 2.364 | 1.609 | 0.96 |

Mean MASE over folds, lower is better. Diagnostics and ablations: `docs/comparison.md`.
<!-- END:backtest -->

![Forecasts over all backtest folds](docs/figures/06_overlay_all_folds.png)

![Forecasts over the holiday folds](docs/figures/07_overlay_holiday_folds.png)

Every fold separately: [`docs/per_fold.md`](docs/per_fold.md). Failure analysis (worst days, where the error
comes from, weekday errors): [`docs/failure_analysis.md`](docs/failure_analysis.md).

### Did the trend adjustment help?

<!-- BEGIN:adjustment -->
| Model family (with vs without) | All folds | Without holiday folds |
|---|---|---|
| LightGBM (ratio to the trailing 28-day mean) | 2.140 vs 1.782 (hurt) | 0.865 vs 0.856 (hurt) |
| Prophet (log target) | 1.618 vs 1.651 (helped) | 0.880 vs 0.941 (helped) |
| SARIMA (log target) | 2.075 vs 1.798 (hurt) | 0.893 vs 0.914 (helped) |
<!-- END:adjustment -->

Mean MASE, lower is better. The holiday folds are the one containing Black Friday and the two after it, so the
difference between the two columns shows how much of the effect comes from that period.

### PyTorch sequence model

A small N-BEATS-style network (`src/seq_model.py`), backtested on the same folds. It was added after the
holdout had been looked at, so it cannot be selected and was not run on the holdout.

<!-- BEGIN:sequence -->
- **`nbeats_mlp` mean MASE:** 1.836. Compare: `lgbm_raw` 1.782 (the network is 3.1% worse); `seasonal_avg_4w` 1.811 (the network is 1.4% worse); `prophet_log` 1.618 (the network is 13.5% worse).
- **Seed dependence:** 1.759 to 1.907 over 5 seeds; differences smaller than this range mean little.
<!-- END:sequence -->

A likely reason it does not lead (not tested): the folds give it only a few hundred training days, with one
yearly cycle and one Black Friday, which is little data for a neural network. Its settings were fixed in
advance and not tuned on the judged folds.

### Holdout

<!-- BEGIN:holdout -->
| Model | MAE (orders/day) | MASE | Observed 80% coverage | Observed 95% coverage |
|---|---|---|---|---|
| `seasonal_avg_4w` | 61.0 | 1.832 | 0.58 | 0.98 |
| `prophet_log` | 67.4 | 2.022 | 0.49 | 0.84 |
| `seasonal_naive` | 71.3 | 2.140 | 0.62 | 0.96 |

Pooled over all holdout days. Chosen before this run: `prophet_log`.
<!-- END:holdout -->

![Holdout forecast and the next days](docs/figures/08_holdout_and_forecast.png)

### Forecast page

![Streamlit forecast page](docs/figures/09_streamlit.png)

## Limitations

- One series (all orders), no breakdown by product, category or region.
- One Black Friday and a short history: seasonal effects are barely identifiable, and the leading position of
  the more complex models in the backtest rests on that single episode.
- Many models were compared on the same folds, so the best backtest score is optimistic.
- The prediction intervals cover fewer days than their nominal level; treat them as a rough range.
- The data are from a past period, and the most recent dates of the extract are incomplete, so a forecast
  past its end cannot be checked against actuals.
- Prophet, LightGBM and the network use fixed settings; tuned models could do better.

## Run it

Needs Python 3.12, `make`, and the Olist PostgreSQL container from the SQL project running. Preferably inside a
virtual environment:

```bash
make setup      # installs the packages and creates .env
# set DB_PASSWORD in .env
make all        # extract, backtest, report, holdout, README numbers, forecast
```

Then:

```bash
make test
python -m src.forecast --series orders --horizon 28
python -m streamlit run src/app.py
```

Connection settings (host, port, database, user) are in `configs/config.yaml`; the password is only read
from `.env`. `notebooks/review_results.ipynb` shows the saved results after `make all`.

`make holdout` reruns the recorded holdout evaluation to reproduce its numbers; it is not for trying other
models. To run the page in Docker (data and outputs are mounted, not baked into the image):

```bash
docker build -t demand-forecasting .
docker run --rm -p 8501:8501 -v "$(pwd)/data:/app/data" -v "$(pwd)/outputs:/app/outputs" demand-forecasting
```

## Next steps

- Add price, promotion and calendar regressors, and forecast by category.
- Replace the empirical intervals with conformal or quantile-regression intervals and re-check coverage.
- Collect a longer history so that seasonality can be learned from more than one year.
- Test the sequence model on new data; it has no holdout result.
