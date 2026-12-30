"""Reproducible SYNTHETIC daily demand series (not real data)."""
import numpy as np
import pandas as pd


def make_series(n_days=1461, seed=42, start="2021-01-01"):
    """Daily demand = trend * yearly seasonality * weekly pattern + noise.

    Everything here is generated from a random seed, so the results are
    reproducible but say nothing about real-world demand.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_days)
    trend = 200 + 0.08 * t
    yearly = 1 + 0.25 * np.sin(2 * np.pi * (t - 80) / 365.25) + 0.05 * np.sin(4 * np.pi * (t - 20) / 365.25)
    weekly = np.array([0.90, 0.88, 0.92, 0.97, 1.08, 1.25, 1.10])[pd.date_range(start, periods=n_days).dayofweek]
    noise = rng.normal(0, 0.06, n_days)
    y = trend * yearly * weekly * (1 + noise)
    return pd.Series(np.round(y, 1), index=pd.date_range(start, periods=n_days, freq="D"), name="demand")
