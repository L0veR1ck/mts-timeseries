import copy
import random

import numpy as np
import pandas as pd
import torch
from prepare import FOLDER
from torch import nn


class QuantileMLP(nn.Module):
    def __init__(self, input_size, hidden_size, horizon, dropout):
        super().__init__()
        self.horizon = horizon
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, horizon * 3),
        )

    def forward(self, inputs):
        return self.network(inputs).reshape(-1, self.horizon, 3)


def set_seed(config):
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["num_threads"])
    torch.use_deterministic_algorithms(True)


def make_features(values, dates, scales, origin, config):
    context = values[:, origin - config["context"] : origin] / scales[:, None]
    weekdays = dates[origin : origin + config["horizon"]].dayofweek.to_numpy()
    calendar = np.tile(np.eye(7, dtype=np.float32)[weekdays].reshape(1, -1), (len(values), 1))
    summary = np.column_stack(
        [context[:, -7:].mean(1), context[:, -28:].mean(1), (context > 0).mean(1), np.log1p(scales)]
    )
    return np.column_stack([np.log1p(context), summary, calendar]).astype(np.float32)


def make_training_data(panel, items, config):
    values = panel.to_numpy(dtype=np.float32).T
    scales = items["scale"].to_numpy(dtype=np.float32)
    first = panel.index.get_indexer(items["first_sale"])
    train_stop = panel.index.get_loc(pd.Timestamp(config["train_end"])) + 1
    xs, ys = [], []
    for origin in range(config["context"], train_stop - config["horizon"] + 1, config["train_stride"]):
        eligible = first + config["context"] <= origin
        xs.append(make_features(values, panel.index, scales, origin, config)[eligible])
        ys.append((values[:, origin : origin + config["horizon"]] / scales[:, None])[eligible])
    return torch.from_numpy(np.concatenate(xs)), torch.from_numpy(np.concatenate(ys))


def evaluation_origins(dates, config, split):
    start = pd.Timestamp(config["train_end"] if split == "validation" else config["validation_end"]) + pd.Timedelta(
        days=1
    )
    end = pd.Timestamp(config["validation_end"] if split == "validation" else config["test_end"])
    return list(range(dates.get_loc(start), dates.get_loc(end) - config["horizon"] + 2, config["origin_stride"]))


def pinball(actual, prediction, quantiles):
    error = actual[..., None] - prediction
    return np.maximum(quantiles * error, (quantiles - 1) * error)


def predict_network(model, values, dates, scales, origin, config):
    model.eval()
    features = torch.from_numpy(make_features(values, dates, scales, origin, config))
    with torch.no_grad():
        prediction = model(features).numpy()
    return np.sort(np.maximum(prediction, 0), axis=-1) * scales[:, None, None]


def train_models(panel, items, config):
    values = panel.to_numpy(dtype=np.float32).T
    scales = items["scale"].to_numpy(dtype=np.float32)
    x, y = make_training_data(panel, items, config)
    origins = evaluation_origins(panel.index, config, "validation")
    quantiles = torch.tensor(config["quantiles"], dtype=torch.float32)
    history, candidates = [], []
    best_overall = float("inf")
    chosen = None
    for hidden_size in config["hidden_sizes"]:
        set_seed(config)
        model = QuantileMLP(x.shape[1], hidden_size, config["horizon"], config["dropout"])
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"]
        )
        best_score, stale = float("inf"), 0
        for epoch in range(1, config["max_epochs"] + 1):
            model.train()
            permutation = torch.randperm(len(x))
            train_sum = 0.0
            for indices in permutation.split(config["batch_size"]):
                optimizer.zero_grad()
                error = y[indices, :, None] - model(x[indices])
                loss = torch.maximum(quantiles * error, (quantiles - 1) * error).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                train_sum += loss.item() * len(indices)
            validation_losses = []
            for origin in origins:
                prediction = predict_network(model, values, panel.index, scales, origin, config)
                actual = values[:, origin : origin + config["horizon"]]
                validation_losses.append(pinball(actual, prediction, np.array(config["quantiles"])).mean())
            score = float(np.mean(validation_losses))
            history.append(
                {
                    "hidden_size": hidden_size,
                    "epoch": epoch,
                    "train_loss_scaled": train_sum / len(x),
                    "val_pinball": score,
                }
            )
            print(
                f"hidden={hidden_size}, epoch={epoch:02}, train={train_sum / len(x):.4f}, validation={score:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                stale += 1
            if stale >= config["patience"]:
                break
        candidates.append({"hidden_size": hidden_size, "best_epoch": best_epoch, "val_pinball": best_score})
        if best_score < best_overall:
            best_overall = best_score
            chosen = QuantileMLP(x.shape[1], hidden_size, config["horizon"], config["dropout"])
            chosen.load_state_dict(best_state)
            selection = {
                "hidden_size": hidden_size,
                "epoch": best_epoch,
                "val_pinball": best_score,
                "input_size": x.shape[1],
                "training_windows": len(x),
            }
    results = FOLDER / "results"
    results.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(results / "training.csv", index=False)
    pd.DataFrame(candidates).to_csv(results / "validation.csv", index=False)
    torch.save({"state_dict": chosen.state_dict(), "selection": selection, "config": config}, results / "model.pt")
    return chosen, selection, pd.DataFrame(history), pd.DataFrame(candidates)
