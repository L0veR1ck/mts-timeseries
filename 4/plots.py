import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evaluate import LABELS
from prepare import GROUPS


def example_codes(items):
    examples = {}
    for group in GROUPS:
        part = items.loc[items["group"].eq(group)].sort_values(["active_share", "train_mean"])
        examples[group] = part.index[len(part) // 2]
    return examples


def plot_panel(panel, items, config):
    train = panel.loc[: config["train_end"]]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3), layout="constrained")
    axes[0].hist(1 - items["active_share"], bins=25, color="steelblue")
    axes[0].set(xlabel="Доля нулевых дней после первой продажи", ylabel="Товаров", title="Разреженность на train")
    positive = train.to_numpy().ravel()
    positive = positive[positive > 0]
    axes[1].hist(np.log10(positive), bins=35, color="steelblue")
    axes[1].set(xlabel="log10(Продажи за ненулевой день)", ylabel="Дней × товаров", title="Распределение продаж")
    counts = items["group"].value_counts().reindex(GROUPS)
    axes[2].bar(counts.index, counts, color="steelblue")
    axes[2].tick_params(axis="x", labelrotation=15)
    axes[2].set(ylabel="Товаров", title="Группы по активности")
    plt.show()


def plot_series(panel, items, config):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for ax, (group, code) in zip(axes, example_codes(items).items()):
        ax.plot(panel.index, panel[code], lw=1)
        ax.axvline(
            pd.Timestamp(config["train_end"]) + pd.Timedelta(days=1), color="tab:orange", ls="--", label="Validation"
        )
        ax.axvline(
            pd.Timestamp(config["validation_end"]) + pd.Timedelta(days=1), color="tab:red", ls="--", label="Test"
        )
        ax.set(title=f"{group}: {code}, {items.loc[code, 'description']}", ylabel="Продажи, шт.")
    axes[0].legend()
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    plt.show()


def plot_training(history):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), layout="constrained")
    for hidden, part in history.groupby("hidden_size"):
        axes[0].plot(part["epoch"], part["train_loss_scaled"], label=f"MLP {hidden}")
        axes[1].plot(part["epoch"], part["val_pinball"], label=f"MLP {hidden}")
    axes[0].set(title="Train", xlabel="Эпоха", ylabel="Pinball в масштабе ряда")
    axes[1].set(title="Validation", xlabel="Эпоха", ylabel="Средний pinball, шт.")
    axes[1].legend()
    plt.show()


def plot_forecasts(panel, items, predictions):
    origin = predictions["origin"].min()
    examples = example_codes(items)
    fig, axes = plt.subplots(3, 2, figsize=(13, 8), sharex=True, sharey="row", layout="constrained")
    for row, (group, code) in enumerate(examples.items()):
        history = panel.loc[origin - pd.Timedelta(days=42) : origin - pd.Timedelta(days=1), code]
        for col, model in enumerate(LABELS):
            ax = axes[row, col]
            frame = predictions.loc[
                predictions["StockCode"].eq(code) & predictions["model"].eq(model) & predictions["origin"].eq(origin)
            ]
            ax.plot(history.index, history, color="0.5", label="История", lw=1)
            ax.plot(frame["date"], frame["actual"], color="black", label="Факт", marker=".")
            ax.plot(frame["date"], frame["p50"], color="tab:blue", label="P50")
            ax.fill_between(frame["date"], frame["p10"], frame["p90"], color="tab:blue", alpha=0.2, label="P10–P90")
            ax.axvline(origin, color="0.5", ls="--")
            ax.set(title=f"{group}, {code} — {LABELS[model]}", ylabel="Продажи, шт.")
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    axes[0, 0].legend(ncol=2, fontsize=8)
    plt.show()


def plot_horizon(metrics):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), layout="constrained")
    for name, part in metrics.groupby("model"):
        for ax, metric in zip(axes, ["MAE", "pinball_mean", "coverage"]):
            ax.plot(part["horizon"], part[metric], marker=".", label=LABELS[name])
    for ax, title in zip(axes, ["MAE, шт.", "Средний pinball, шт.", "Coverage"]):
        ax.set(title=title, xlabel="Горизонт, дней", xticks=[1, 7, 14])
    axes[2].axhline(0.8, color="0.5", ls="--", label="80%")
    axes[2].legend()
    plt.show()
