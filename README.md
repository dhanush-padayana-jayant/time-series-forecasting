# Time-series forecasting: baselines vs lag-feature models

A small, honest comparison of forecasting methods with proper **walk-forward validation**.

> **The data is synthetic.** The demand series is generated from a random seed (trend, yearly and weekly seasonality, 6% multiplicative noise). It is reproducible, but the results say nothing about real-world demand. The point of the project is the method: no leakage, time-ordered validation, honest baselines.

![Summary](results/summary.png)

## What is compared

| Model | Idea |
|---|---|
| `naive` | tomorrow = today's value, repeated |
| `seasonal_naive` | repeat the last observed week |
| `ridge` | ridge regression on lag features (1, 7, 14, 28 days), rolling means (7, 28), day-of-week and day-of-year terms, and a time index |
| `gboost` | scikit-learn `HistGradientBoostingRegressor` on the same features |

The two learned models forecast **recursively**: each predicted day is fed back in as history for the next day, so there is no peeking at the true future.

## Validation

Expanding-window walk-forward: the first 730 days are the initial training set, then every 28 days the models are retrained on all data up to that point and asked for the next 14 days. This gives **26 folds** over a 1461-day series. Training data never includes any day being forecast (`tests/` checks this).

## Results (measured, 26 folds, 14-day horizon)

| Model | MAE (mean ± std over folds) | MAPE (mean ± std) |
|---|---|---|
| naive | 72.33 ± 26.92 | 26.62% ± 7.06 |
| seasonal_naive | 22.14 ± 5.82 | 7.66% ± 1.80 |
| **ridge** | **17.54 ± 3.61** | **6.18% ± 1.50** |
| gboost | 18.72 ± 5.35 | 6.47% ± 1.63 |

Per-fold results are in `results/metrics_per_fold.csv`.

- Ridge beats the seasonal-naive baseline in 22 of 26 folds and gradient boosting beats it in 23 of 26.
- Ridge beats gradient boosting in 18 of 26 folds; the difference between the two is small compared with the fold-to-fold spread.
- The generator's noise alone limits any forecaster to roughly 4.8% MAPE (6% standard deviation of multiplicative noise, mean absolute value about 0.048), so 6.2% is not far from the floor for this particular series.

## Limitations

- Synthetic data with a clean, regular structure. Real demand has promotions, holidays, outliers and structural breaks that are not modelled here.
- One series, one seed, one set of hyperparameters (not tuned). Do not read the ridge-vs-boosting ordering as a general result.
- No prediction intervals, no holiday effects, no exogenous variables.

## Run it

```bash
pip install -r requirements.txt
python run.py            # prints the table, writes results/metrics.csv and results/summary.png
python -m pytest -q      # 9 tests
```

## Layout

```
src/data.py       synthetic series generator
src/features.py   lag / rolling / calendar features (no leakage)
src/models.py     naive, seasonal naive, ridge, gradient boosting
src/evaluate.py   metrics and walk-forward validation
run.py            runs the experiment and makes the figure
tests/            pytest suite
```

## License

MIT
