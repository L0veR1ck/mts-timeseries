import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

BLUE = "#1859a6"
ORANGE = "#c55316"
GREEN = "#067a69"
INK = "#263749"


def plot_horizon(by_step):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), layout="constrained")
    for ax, metric in zip(axes, ["MAE", "MASE"]):
        for h in (2, 9):
            ax.axvspan(h - 0.4, h + 0.4, color="#e5edf5")
        for model, label, color in [("Baseline", "P50 baseline", ORANGE), ("MLP", "MLP", BLUE)]:
            ax.plot(by_step.index, by_step[f"{metric} {model}"], "o-", color=color, ms=4, label=label)
        ax.set(xticks=by_step.index, xlabel="Шаг прогноза", ylabel="MAE, шт." if metric == "MAE" else metric)
        ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    plt.show()


def plot_product(panel, predictions, code):
    data = predictions.loc[predictions["StockCode"] == code]
    origins = data["origin"].unique()
    fig, axes = plt.subplots(len(origins), 2, figsize=(12, 7.1), sharey="col", width_ratios=[1.35, 1])
    fig.subplots_adjust(left=0.08, right=0.99, top=0.89, bottom=0.08, wspace=0.21, hspace=0.43)
    for row, (origin, frame) in enumerate(data.groupby("origin")):
        left, right = axes[row]
        history = panel.loc[panel.index < origin, code].tail(28)
        dates = frame["date"]
        left.plot(history.index, history, color="#738293", lw=1.4, label="История")
        left.axvspan(origin - pd.Timedelta(hours=12), dates.iloc[-1], color="#edf3fb")
        left.plot(dates, frame["actual"], "o-", color=INK, ms=4, label="Факт")
        left.plot(dates, frame["forecast"], "o-", color=BLUE, ms=3, label="Прогноз")
        left.set_title(f"Прогноз с {origin:%d.%m}", loc="left", fontsize=10)
        left.set_xticks(pd.date_range(history.index[0], dates.iloc[-1], freq="7D"))
        left.set_ylabel("Продажи, шт.")
        left.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))

        right.axhline(0, color=INK, lw=0.8)
        right.bar(dates, frame["weekly"], color=GREEN, alpha=0.8, label="Неделя")
        right.plot(dates, frame["trend"], color=ORANGE, lw=2, label="Тренд")
        right.plot(dates, frame["correction"], "x", color="#823a98", ms=5, label="Обрезка")
        right.plot(dates, frame["forecast"], "o-", color=BLUE, lw=1.3, ms=3, label="Сумма")
        right.set_xticks(dates.iloc[::2])
        right.set_ylabel("Вклад, шт.")
        right.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for ax in (left, right):
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
            ax.tick_params(labelsize=9)
            ax.margins(x=0.025, y=0.12)
    for ax in axes[0]:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.17),
            ncol=len(labels),
            frameon=False,
            fontsize=9,
            columnspacing=1.2,
            handlelength=1.8,
        )
    plt.show()
