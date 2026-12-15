import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

FOLDER = Path(__file__).resolve().parent
HW4 = FOLDER.parent / "4"
sys.path.insert(0, str(HW4))

from evaluate import seasonal_naive  # noqa: E402
from model import evaluation_origins, make_features, make_training_data, set_seed  # noqa: E402
from prepare import load_config  # noqa: E402


def settings():
    return load_config() | json.loads((FOLDER / "config.json").read_text())


class AdditiveMLP(nn.Module):
    def __init__(self, input_size, config):
        super().__init__()
        width = config["hidden_size"]
        self.network = nn.Sequential(
            nn.Linear(input_size, width),
            nn.ReLU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 2 + 7),
        )
        h = config["horizon"]
        week = torch.eye(7)[torch.arange(h) % 7] - 1 / 7
        basis = torch.vstack([torch.ones(h), torch.linspace(-1, 1, h), week.T])
        self.register_buffer("basis", basis)

    def forward(self, x):
        return self.network(x) @ self.basis


def windows(panel, items, config, split):
    values = panel.to_numpy(dtype=np.float32).T
    scales = items["scale"].to_numpy(dtype=np.float32)
    for origin in evaluation_origins(panel.index, config, split):
        x = make_features(values, panel.index, scales, origin, config)
        y = values[:, origin : origin + config["horizon"]]
        yield origin, torch.from_numpy(x), torch.from_numpy(y)


def fit(panel, items, config):
    set_seed(config)
    x, y = make_training_data(panel, items, config)
    validation = list(windows(panel, items, config, "validation"))
    scales = torch.tensor(items["scale"].to_numpy(), dtype=torch.float32)[:, None]
    model = AdditiveMLP(x.shape[1], config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    best_mae = np.inf
    history = []
    for epoch in range(1, config["max_epochs"] + 1):
        model.train()
        train_sum = 0.0
        for batch in torch.randperm(len(x)).split(config["batch_size"]):
            optimizer.zero_grad()
            loss = (model(x[batch]) - y[batch]).abs().mean()
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            errors = [(model(xv).clamp_min(0) * scales - yv).abs().mean() for _, xv, yv in validation]
            mae = torch.stack(errors).mean().item()
        history.append({"epoch": epoch, "train_mae_scaled": train_sum / len(x), "val_mae": mae})
        if mae < best_mae:
            best_mae = mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= config["patience"]:
            break
    model.load_state_dict(best_state)
    selection = {"epoch": best_epoch, "val_mae": best_mae, "training_windows": len(x), "input_size": x.shape[1]}
    return model, selection, pd.DataFrame(history)


@torch.no_grad()
def forecasts(model, panel, items, config):
    model.eval()
    h = config["horizon"]
    scales = items["scale"].to_numpy()[:, None]
    first = panel.index.get_indexer(items["first_sale"])
    values = panel.to_numpy(dtype=np.float32).T
    frames = []
    for origin, x, y in windows(panel, items, config, "test"):
        baseline = seasonal_naive(values, first, origin, config)[:, :, config["quantiles"].index(0.5)]
        prediction = model(x).clamp_min(0).numpy() * scales
        # Восстановим вклады из коэффициентов независимо от умножения на матрицу базиса.
        coef = model.network(x).double().numpy() * scales
        level = coef[:, :1]
        trend = level + coef[:, 1:2] * np.linspace(-1, 1, h)
        week = coef[:, 2:]
        weekly = (week - week.mean(axis=1, keepdims=True))[:, np.arange(h) % 7]
        correction = np.maximum(0, -trend - weekly)
        frames.append(
            pd.DataFrame(
                {
                    "origin": panel.index[origin],
                    "StockCode": np.repeat(items.index, h),
                    "group": np.repeat(items["group"].to_numpy(), h),
                    "date": np.tile(panel.index[origin : origin + h], len(items)),
                    "horizon": np.tile(np.arange(1, h + 1), len(items)),
                    "actual": y.numpy().ravel(),
                    "baseline": baseline.ravel(),
                    "trend": trend.ravel(),
                    "weekly": weekly.ravel(),
                    "correction": correction.ravel(),
                    "forecast": prediction.ravel(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)
