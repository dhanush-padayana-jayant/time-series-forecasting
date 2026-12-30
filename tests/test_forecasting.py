import numpy as np
import pandas as pd
import pytest

from src.data import make_series
from src.evaluate import folds, mae, mape, walk_forward
from src.features import MIN_HISTORY, build_matrix, feature_row
from src.models import MODELS, naive, ridge, seasonal_naive


def test_series_is_reproducible_positive_and_daily():
    a, b = make_series(seed=1), make_series(seed=1)
    assert a.equals(b)
    assert not a.equals(make_series(seed=2))
    assert (a > 0).all() and a.index.freq == "D" and len(a) == 1461


def test_metrics_known_values():
    assert mae([10, 20], [12, 17]) == pytest.approx(2.5)
    assert mape([100, 200], [110, 180]) == pytest.approx(10.0)


def test_naive_and_seasonal_naive():
    s = pd.Series(np.arange(1, 15, dtype=float), index=pd.date_range("2024-01-01", periods=14))
    assert list(naive(s, 3)) == [14, 14, 14]
    assert list(seasonal_naive(s, 9)) == [8, 9, 10, 11, 12, 13, 14, 8, 9]


def test_features_do_not_leak_the_future():
    s = make_series(n_days=200)
    X1, _ = build_matrix(s, 150)
    s2 = s.copy(); s2.iloc[100:] = 1e6            # change everything from day 100 on
    X2, _ = build_matrix(s2, 150)
    i = 100 - MIN_HISTORY                          # row for day 100 only sees days < 100
    assert np.allclose(X1[:i], X2[:i])             # rows for days 28..99 untouched
    assert not np.allclose(X1[i + 1], X2[i + 1])   # a later row does change


def test_feature_row_needs_enough_history():
    with pytest.raises(ValueError):
        feature_row(np.ones(MIN_HISTORY - 1), 0, 1, 0)


def test_walk_forward_folds_never_overlap_train_and_test():
    fs = list(folds(1000, 500, 14, 28))
    assert fs[0] == (500, 514)
    assert all(b - a == 14 for a, b in fs) and all(b <= 1000 for _, b in fs)
    assert all(fs[i + 1][0] - fs[i][0] == 28 for i in range(len(fs) - 1))


def test_walk_forward_trains_only_on_the_past():
    s = make_series(n_days=300)
    seen = []

    def spy(train, horizon):
        seen.append((train.index[-1], len(train)))
        return np.repeat(train.values[-1], horizon)

    walk_forward(s, {"spy": spy}, initial=200, horizon=14, step=28)
    for last_train_day, n in seen:
        assert n == (last_train_day - s.index[0]).days + 1       # train is exactly the past
        assert last_train_day < s.index[-1]


def test_all_models_return_horizon_finite_values():
    s = make_series(n_days=400)
    for name, fn in MODELS.items():
        f = fn(s.iloc[:380], 14)
        assert len(f) == 14 and np.isfinite(f).all(), name


def test_ridge_beats_naive_on_a_clean_weekly_series():
    idx = pd.date_range("2023-01-01", periods=300)
    y = 100 + 20 * np.sin(2 * np.pi * idx.dayofweek / 7)
    s = pd.Series(y, index=idx)
    train, test = s.iloc[:280], s.iloc[280:294]
    assert mae(test, ridge(train, 14)) < mae(test, naive(train, 14))
