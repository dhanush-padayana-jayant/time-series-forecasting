"""Run the whole experiment: data -> walk-forward validation -> metrics.csv + summary.png"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.data import make_series
from src.evaluate import folds, walk_forward
from src.models import MODELS

OUT = "results"
COLORS = {"naive": "#9aa5b1", "seasonal_naive": "#2b8cbe", "ridge": "#31a354", "gboost": "#e6550d"}


def main():
    os.makedirs(OUT, exist_ok=True)
    s = make_series()
    df, fc = walk_forward(s, MODELS)
    per_fold = df[df["h"].isna()].drop(columns=["h", "abs_err"])
    per_h = df[df["h"].notna()]
    summary = per_fold.groupby("model").agg(MAE=("mae", "mean"), MAE_std=("mae", "std"),
                                            MAPE=("mape", "mean"), MAPE_std=("mape", "std"),
                                            folds=("fold", "nunique")).round(2)
    summary = summary.loc[list(MODELS)]
    summary.to_csv(f"{OUT}/metrics.csv")
    per_fold.to_csv(f"{OUT}/metrics_per_fold.csv", index=False)
    print(summary.to_string())
    best = summary["MAE"].idxmin()
    print("best by MAE:", best)

    # one merged figure
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    ax[0, 0].plot(s.index, s.values, color="#444", lw=.7)
    ax[0, 0].set(title="Synthetic daily demand (generated, not real)", ylabel="demand")
    last = list(folds(len(s), 730, 14, 28))[-1]
    k = len(list(folds(len(s), 730, 14, 28))) - 1
    a, b = last
    ax[0, 1].plot(s.index[a - 42:b], s.values[a - 42:b], color="black", lw=2, label="actual")
    for name in MODELS:
        ax[0, 1].plot(s.index[a:b], fc[(k, name)], color=COLORS[name], lw=1.6, label=name)
    ax[0, 1].axvline(s.index[a], color="grey", ls=":")
    ax[0, 1].set(title="Last walk-forward fold: 14-day forecasts"); ax[0, 1].legend(fontsize=8)
    for name in MODELS:
        d = per_fold[per_fold.model == name]
        ax[1, 0].plot(d["fold"], d["mae"], color=COLORS[name], label=name, marker="o", ms=3)
        h = per_h[per_h.model == name].groupby("h")["abs_err"].mean()
        ax[1, 1].plot(h.index, h.values, color=COLORS[name], label=name, marker="o", ms=3)
    ax[1, 0].set(title="MAE per walk-forward fold", xlabel="fold", ylabel="MAE")
    ax[1, 1].set(title="MAE by forecast horizon", xlabel="days ahead", ylabel="MAE")
    ax[1, 0].legend(fontsize=8)
    ax[0, 1].tick_params(axis='x', rotation=30)
    fig.tight_layout(); fig.savefig(f"{OUT}/summary.png", dpi=130)


if __name__ == "__main__":
    main()
