"""Walk-forward (expanding window) validation and error metrics."""
import numpy as np
import pandas as pd


def mae(a, f):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(f))))


def mape(a, f):
    a = np.asarray(a, dtype=float)
    return float(np.mean(np.abs(a - np.asarray(f)) / np.abs(a)) * 100)


def folds(n, initial, horizon, step):
    """Yield (train_end, test_end): train = [0, train_end), test = [train_end, test_end)."""
    t = initial
    while t + horizon <= n:
        yield t, t + horizon
        t += step


def walk_forward(series, models, initial=730, horizon=14, step=28):
    rows, fc = [], {}
    for k, (a, b) in enumerate(folds(len(series), initial, horizon, step)):
        train, test = series.iloc[:a], series.iloc[a:b]
        for name, fn in models.items():
            f = fn(train, horizon)
            rows.append({"fold": k, "origin": train.index[-1].date(), "model": name,
                         "mae": mae(test.values, f), "mape": mape(test.values, f)})
            fc[(k, name)] = f
            for h in range(horizon):
                rows.append({"fold": k, "origin": train.index[-1].date(), "model": name, "h": h + 1,
                             "abs_err": abs(test.values[h] - f[h])})
    return pd.DataFrame(rows), fc
