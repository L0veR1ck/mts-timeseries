import json

import numpy as np
import pandas as pd
from model import evaluation_origins, pinball, predict_network, train_models
from prepare import FOLDER, GROUPS, load_config, load_panel

LABELS = {"seasonal_naive": "Seasonal-naive", "mlp": "MLP"}


def seasonal_naive(values, first_positions, origin, config):
    prediction = np.empty((len(values), config["horizon"], 3), dtype=np.float32)
    for h in range(config["horizon"]):
        lag = 7 * (h // 7 + 1)
        start = max(lag, origin - config["baseline_residual_days"])
        times = np.arange(start, origin)
        residuals = values[:, times] - values[:, times - lag]
        # Не используем пары, в которых прошлое значение ещё до первой продажи товара.
        residuals = np.where(times[None, :] - lag >= first_positions[:, None], residuals, np.nan)
        offsets = np.nanquantile(residuals, config["quantiles"], axis=1).T
        center = values[:, origin - 7 + h % 7]
        prediction[:, h] = np.maximum(0, center[:, None] + offsets)
    return prediction


def forecasts(panel, items, model, config, split="test"):
    values = panel.to_numpy(dtype=np.float32).T
    scales = items["scale"].to_numpy(dtype=np.float32)
    first = panel.index.get_indexer(items["first_sale"])
    frames = []
    for origin in evaluation_origins(panel.index, config, split):
        predictions = {
            "seasonal_naive": seasonal_naive(values, first, origin, config),
            "mlp": predict_network(model, values, panel.index, scales, origin, config),
        }
        horizon = config["horizon"]
        for name, prediction in predictions.items():
            frame = pd.DataFrame(
                {
                    "model": name,
                    "origin": panel.index[origin],
                    "StockCode": np.repeat(panel.columns, horizon),
                    "group": np.repeat(items["group"].to_numpy(), horizon),
                    "date": np.tile(panel.index[origin : origin + horizon], len(items)),
                    "horizon": np.tile(np.arange(1, horizon + 1), len(items)),
                    "actual": values[:, origin : origin + horizon].ravel(),
                    "p10": prediction[:, :, 0].ravel(),
                    "p50": prediction[:, :, 1].ravel(),
                    "p90": prediction[:, :, 2].ravel(),
                }
            )
            frames.append(frame)
    result = pd.concat(frames, ignore_index=True)
    assert np.isfinite(result[["actual", "p10", "p50", "p90"]]).all().all()
    assert (result["p10"] >= 0).all()
    assert (result["p10"] <= result["p50"]).all() and (result["p50"] <= result["p90"]).all()
    assert not result.duplicated(["model", "origin", "StockCode", "date"]).any()
    return result


def score(frame):
    actual = frame["actual"].to_numpy()
    predictions = frame[["p10", "p50", "p90"]].to_numpy()
    losses = pinball(actual, predictions, np.array([0.1, 0.5, 0.9])).mean(axis=0)
    return {
        "n": len(frame),
        "MAE": np.abs(actual - predictions[:, 1]).mean(),
        "pinball_p10": losses[0],
        "pinball_p50": losses[1],
        "pinball_p90": losses[2],
        "pinball_mean": losses.mean(),
        "coverage": ((actual >= predictions[:, 0]) & (actual <= predictions[:, 2])).mean(),
        "width": (predictions[:, 2] - predictions[:, 0]).mean(),
    }


def metrics_table(predictions):
    rows = []
    for name, frame in predictions.groupby("model", sort=False):
        rows.append({"group": "Все", "model": name, **score(frame)})
        for group in GROUPS:
            rows.append({"group": group, "model": name, **score(frame.loc[frame["group"].eq(group)])})
    return pd.DataFrame(rows)


def save_evaluation(predictions):
    results = FOLDER / "results"
    metrics = metrics_table(predictions)
    metrics.to_csv(results / "metrics.csv", index=False)
    predictions.to_csv(results / "predictions.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    by_origin = pd.DataFrame(
        [
            {"model": model, "origin": origin, **score(frame)}
            for (model, origin), frame in predictions.groupby(["model", "origin"])
        ]
    )
    by_origin.to_csv(results / "metrics_by_origin.csv", index=False)
    by_horizon = pd.DataFrame(
        [
            {"model": model, "horizon": h, **score(frame)}
            for (model, h), frame in predictions.groupby(["model", "horizon"])
        ]
    )
    by_horizon.to_csv(results / "metrics_by_horizon.csv", index=False)
    return metrics, by_origin, by_horizon


if __name__ == "__main__":
    config = load_config()
    panel, items, _ = load_panel()
    model, selection, _, _ = train_models(panel, items, config)
    (FOLDER / "results/selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    predictions = forecasts(panel, items, model, config)
    metrics, _, _ = save_evaluation(predictions)
    print(metrics.to_string(index=False))
