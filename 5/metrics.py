import numpy as np
import pandas as pd
from additive import HW4


def check_forecasts(frame, panel, items, config):
    saved = pd.read_csv(
        HW4 / "results/predictions.csv.gz",
        dtype={"StockCode": str},
        parse_dates=["origin", "date"],
    )
    keys = ["origin", "StockCode", "date", "horizon", "group"]
    expected = saved.loc[saved["model"] == "seasonal_naive"].set_index(keys).sort_index()
    test = frame.set_index(keys).sort_index()
    assert test.index.is_unique and test.index.equals(expected.index)
    np.testing.assert_array_equal(test["actual"], expected["actual"])
    np.testing.assert_array_equal(test["baseline"], expected["p50"])
    assert frame["StockCode"].nunique() == len(items)
    assert frame["date"].min() > pd.Timestamp(config["validation_end"])
    assert frame["date"].max() == panel.index[-1]
    assert np.isfinite(frame.select_dtypes("number")).all().all()
    assert (frame[["forecast", "correction"]] >= 0).all().all()

    reconstructed = frame["trend"] + frame["weekly"] + frame["correction"]
    np.testing.assert_allclose(frame["forecast"], reconstructed, atol=1e-4, rtol=0)
    week = frame["weekly"].to_numpy().reshape(-1, config["horizon"])
    np.testing.assert_allclose(week[:, :7].sum(axis=1), 0, atol=1e-10)
    np.testing.assert_array_equal(week[:, :7], week[:, 7:])
    return (reconstructed - frame["forecast"]).abs()


def mase_scale(panel, items, config):
    train = panel.loc[: config["train_end"]]
    first = train.index.get_indexer(items["first_sale"])
    valid = np.arange(len(train))[:, None] >= first[None, :] + 7
    scale = train.diff(7).abs().where(valid).mean()
    assert scale.gt(0).all()
    return scale


def errors(frame, scale):
    scores = frame[["StockCode", "group", "origin", "horizon"]].copy()
    for name, column in [("Baseline", "baseline"), ("MLP", "forecast")]:
        absolute = (frame["actual"].astype(float) - frame[column]).abs()
        scores[f"MAE {name}"] = absolute
        scores[f"MASE {name}"] = absolute / frame["StockCode"].map(scale)
    return scores


def summarize(scores, groups):
    columns = ["MAE Baseline", "MAE MLP", "MASE Baseline", "MASE MLP"]
    total = scores[columns].mean().to_frame().T.rename(index={0: "Все"})
    by_group = scores.groupby("group")[columns].mean().loc[groups]
    metrics = pd.concat([total, by_group]).rename_axis("group")
    by_item = scores.groupby(["StockCode", "group"])[columns].mean()
    by_step = scores.groupby("horizon")[columns].mean()
    by_origin = scores.groupby("origin")[columns].mean()
    return metrics, by_item, by_step, by_origin


def component_errors(frame):
    level = frame.groupby(["StockCode", "origin"])["trend"].transform("mean")
    forecasts = pd.DataFrame(
        {
            "Только уровень": level,
            "Без наклона": level + frame["weekly"],
            "Без недели": frame["trend"],
            "Полная модель": frame["forecast"],
        }
    )
    absolute = forecasts.clip(lower=0).sub(frame["actual"], axis=0).abs()
    saturday = frame["date"].dt.day_of_week == 5
    return pd.DataFrame(
        {
            "Все дни": absolute.mean(),
            "Субботы": absolute.loc[saturday].mean(),
            "Кроме суббот": absolute.loc[~saturday].mean(),
        }
    ).T
