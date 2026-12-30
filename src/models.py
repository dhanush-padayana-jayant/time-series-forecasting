"""Forecasters. Each takes the training series and a horizon, returns an array of forecasts."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import build_matrix, feature_row


def naive(train, horizon):
    return np.repeat(train.values[-1], horizon)


def seasonal_naive(train, horizon, season=7):
    last = train.values[-season:]
    return np.array([last[i % season] for i in range(horizon)])


def _recursive(model, train, horizon):
    hist = list(train.values)
    idx = len(hist)
    out = []
    for k in range(horizon):
        d = train.index[-1] + pd.Timedelta(days=k + 1)
        x = feature_row(hist, d.dayofweek, d.dayofyear, idx + k)
        p = float(model.predict(x.reshape(1, -1))[0])
        out.append(p)
        hist.append(p)
    return np.array(out)


def ridge(train, horizon):
    X, y = build_matrix(train, len(train))
    m = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(X, y)
    return _recursive(m, train, horizon)


def gboost(train, horizon):
    X, y = build_matrix(train, len(train))
    m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_depth=4, random_state=0).fit(X, y)
    return _recursive(m, train, horizon)


MODELS = {"naive": naive, "seasonal_naive": seasonal_naive, "ridge": ridge, "gboost": gboost}
