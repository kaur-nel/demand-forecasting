# Final holdout

Generated once by `python -m src.final`. Do not edit by hand.
Holdout: 2018-05-22 to 2018-08-19, 90 days in 4 blocks.
Chosen before this run: `prophet_log`. Metrics are pooled over all days, so they are not directly
comparable with the backtest values (means over folds).

`prophet_log` beats `seasonal_naive` on MASE: **yes**.

| Model | MAE | RMSE | sMAPE | MASE | Bias | 80% cov. | 95% cov. |
|---|---|---|---|---|---|---|---|
| seasonal_avg_4w | 61.0 | 76.7 | 29.0 | 1.832 | -2.5 | 0.58 | 0.98 |
| prophet_log | 67.4 | 81.6 | 32.4 | 2.022 | -2.8 | 0.49 | 0.84 |
| seasonal_naive | 71.3 | 93.7 | 34.2 | 2.140 | -5.4 | 0.62 | 0.96 |
