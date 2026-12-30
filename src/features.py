"""Lag/rolling/calendar features. Row i only ever uses y[:i] (no leakage)."""
import numpy as np

LAGS = (1, 7, 14, 28)
MIN_HISTORY = 28


def feature_row(history, dow, doy, trend_idx):
    """Features for predicting the next value, given all values observed so far."""
    h = np.asarray(history, dtype=float)
    if len(h) < MIN_HISTORY:
        raise ValueError(f"need at least {MIN_HISTORY} past values")
    row = [h[-lag] for lag in LAGS]
    row += [h[-7:].mean(), h[-28:].mean()]
    row += [np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25), trend_idx]
    return np.array(row)


def build_matrix(series, end):
    """Training matrix from series[:end]: row for day i uses series[:i], target series[i]."""
    y = series.values
    X, t = [], []
    for i in range(MIN_HISTORY, end):
        d = series.index[i]
        X.append(feature_row(y[:i], d.dayofweek, d.dayofyear, i))
        t.append(y[i])
    return np.array(X), np.array(t)
