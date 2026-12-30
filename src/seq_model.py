"""PyTorch N-BEATS-style MLP, evaluated with the same rolling-origin backtest as every other model.

Input: the last `input_days` days of log1p(orders). Output: the next `horizon` days, all at once.
Each window is centred on the mean of its own last 28 days (handles the growth trend) and divided by
one standard deviation fitted on the training fold only. Early stopping uses windows whose targets lie
in the last `val_days` of the training data; training targets end before that block, so neither the
fitting nor the stopping rule sees the test window.

It was added after the holdout had been looked at, so it is an "extension": shown in the comparison,
never selectable, and never run on the holdout.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.backtest import ForecastFn, make_folds, run_backtest, split_holdout
from src.config import ROOT, load_config
from src.stat_models import fallback_setup, mark_fallbacks, with_fallback

log = logging.getLogger(__name__)

NAME = "nbeats_mlp"
LEVEL_DAYS = 28  # each window is centred on the mean of its last 28 days


class Block(nn.Module):
    """One residual block: explain part of the input (backcast) and add to the forecast."""

    def __init__(self, input_days: int, horizon: int, hidden: int, dropout: float):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_days, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.backcast = nn.Linear(hidden, input_days)
        self.forecast = nn.Linear(hidden, horizon)

    def forward(self, x):
        h = self.body(x)
        return self.backcast(h), self.forecast(h)


class NBeatsMLP(nn.Module):
    def __init__(self, input_days: int, horizon: int, hidden: int, blocks: int, dropout: float):
        super().__init__()
        self.blocks = nn.ModuleList(Block(input_days, horizon, hidden, dropout) for _ in range(blocks))

    def forward(self, x):
        out = 0
        for block in self.blocks:
            back, fore = block(x)
            x = x - back
            out = out + fore
        return out


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_windows(values: np.ndarray, input_days: int, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """All (input, target) pairs inside `values`. Row i uses values[i:i+L] to predict values[i+L:i+L+H]."""
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("values must be a finite 1-D array")
    if input_days < 1 or horizon < 1:
        raise ValueError("input_days and horizon must be at least 1")
    n = v.size - input_days - horizon + 1
    if n < 1:
        raise ValueError(f"{v.size} values are too few for input_days={input_days} and horizon={horizon}")
    x = np.stack([v[i:i + input_days] for i in range(n)])
    y = np.stack([v[i + input_days:i + input_days + horizon] for i in range(n)])
    return x, y


def _level(x: np.ndarray) -> np.ndarray:
    return x[:, -min(LEVEL_DAYS, x.shape[1]):].mean(axis=1, keepdims=True)


def fit(train: np.ndarray, horizon: int, params: dict, seed: int, device: torch.device | None = None) -> dict:
    """Fit on raw daily orders. Returns a checkpoint dict that `predict` and `save_checkpoint` accept."""
    device = device or pick_device()
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    length, val_days = params["input_days"], params["val_days"]
    values = np.asarray(train, dtype=float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("train must be finite and non-negative")
    if val_days < horizon:
        raise ValueError(f"val_days={val_days} must be at least the horizon ({horizon})")
    logs = np.log1p(values)
    fit_part = logs[:-val_days]
    x_tr, y_tr = make_windows(fit_part, length, horizon)
    # validation windows: inputs may reach back into the fit part, targets lie fully in the last val_days
    x_va, y_va = make_windows(logs[-(val_days + length):], length, horizon)
    scale = float(np.std(fit_part))
    if scale == 0:
        raise ValueError("training data is constant; cannot scale")

    def prepare(x, y):
        level = _level(x)
        return (torch.tensor((x - level) / scale, dtype=torch.float32, device=device),
                torch.tensor((y - level) / scale, dtype=torch.float32, device=device))

    xt, yt = prepare(x_tr, y_tr)
    xv, yv = prepare(x_va, y_va)
    model = NBeatsMLP(length, horizon, params["hidden"], params["blocks"], params["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=params["lr"], weight_decay=params["weight_decay"])
    loss_fn = nn.L1Loss()
    gen = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch, waited = float("inf"), None, 0, 0
    for epoch in range(1, params["max_epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(xt), generator=gen).split(params["batch_size"]):
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(xv), yv))
        if val < best - 1e-5:
            best, best_epoch, waited = val, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= params["patience"]:
                break
    if best_state is None:
        raise RuntimeError("validation loss never became finite")
    return {"state": best_state, "scale": scale, "input_days": length, "horizon": horizon,
            "hidden": params["hidden"], "blocks": params["blocks"], "dropout": params["dropout"],
            "best_epoch": best_epoch, "val_loss": best}


def predict(checkpoint: dict, history: np.ndarray, device: torch.device | None = None) -> np.ndarray:
    """Forecast `checkpoint['horizon']` days following `history` (raw daily orders)."""
    device = device or pick_device()
    length = checkpoint["input_days"]
    values = np.asarray(history, dtype=float)
    if values.size < length:
        raise ValueError(f"history has {values.size} days, the model needs {length}")
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("history must be finite and non-negative")
    x = np.log1p(values[-length:])[None, :]
    level = _level(x)
    model = NBeatsMLP(length, checkpoint["horizon"], checkpoint["hidden"], checkpoint["blocks"],
                      checkpoint["dropout"]).to(device)
    model.load_state_dict(checkpoint["state"])
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor((x - level) / checkpoint["scale"], dtype=torch.float32, device=device))
    logs = out.cpu().numpy()[0] * checkpoint["scale"] + level[0, 0]
    return np.clip(np.expm1(logs), 0.0, None)


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)


def load_checkpoint(path: Path) -> dict:
    """Load on the CPU, so a file written on a GPU machine still opens."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def sequence_forecaster(params: dict, seed: int) -> ForecastFn:
    def forecast(train: pd.Series, horizon: int) -> np.ndarray:
        values = train.to_numpy(dtype=float)
        return predict(fit(values, horizon, params, seed), values)

    return forecast


def min_train_days(params: dict, horizon: int) -> int:
    """Enough for one training window plus the validation block."""
    return params["input_days"] + horizon + params["val_days"]


def run_sequence(series: pd.Series, cfg: dict, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """Backtest on the development data only, with the same folds as the other models."""
    f, params = cfg["forecast"], cfg["models"]["sequence"]
    dev, _ = split_holdout(series, f["holdout_days"])
    folds = make_folds(dev.index, f["n_folds"], f["horizon_days"], f["step_days"], f["min_train_days"])
    events: list[dict] = []
    fallback, wrap = fallback_setup(cfg, events)
    wrap = {**wrap, "min_train_days": min_train_days(params, f["horizon_days"])}
    model = with_fallback(NAME, sequence_forecaster(params, seed), fallback, **wrap)
    metrics, preds = run_backtest(dev, folds, {NAME: model}, f["horizon_days"], f["seasonal_period"])
    return mark_fallbacks(metrics, events), preds, events


def replace_model(path: Path, new: pd.DataFrame) -> None:
    """Add the rows of this model to a combined CSV, replacing any from an earlier run."""
    old = pd.read_csv(path)
    old = old[old["model"] != NAME]
    pd.concat([old, new], ignore_index=True).to_csv(path, index=False)


def main() -> None:
    cfg = load_config()
    logging.basicConfig(level=cfg["logging"]["level"], format="%(levelname)s %(message)s")
    data_path = ROOT / cfg["paths"]["processed_data"]
    out_dir = ROOT / cfg["paths"]["outputs"]
    for path, command in ((data_path, "python -m src.data"),
                          (out_dir / "combined_metrics.csv", "python -m src.gbm_models"),
                          (out_dir / "combined_predictions.csv", "python -m src.gbm_models")):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: {command}")
    torch.set_num_threads(1)
    series = pd.read_parquet(data_path)["orders"]
    params = cfg["models"]["sequence"]

    runs = {seed: run_sequence(series, cfg, seed) for seed in [cfg["seed"], *params["extra_seeds"]]}
    metrics, preds, events = runs[cfg["seed"]]
    seeds = pd.DataFrame([{"seed": s, "mase": float(m["mase"].mean())} for s, (m, _, _) in runs.items()])
    seeds.to_csv(out_dir / "sequence_seeds.csv", index=False)
    replace_model(out_dir / "combined_metrics.csv", metrics)
    preds = preds.assign(date=preds["date"].dt.strftime("%Y-%m-%d"))
    replace_model(out_dir / "combined_predictions.csv", preds)

    dev, _ = split_holdout(series, cfg["forecast"]["holdout_days"])
    final = fit(dev.to_numpy(dtype=float), cfg["forecast"]["horizon_days"], params, cfg["seed"])
    save_checkpoint(final, out_dir / "nbeats_mlp.pt")
    log.info("Mean MASE %.3f (seed %d), fallback folds: %d", metrics["mase"].mean(), cfg["seed"], len(events))
    log.info("MASE by seed:\n%s", seeds.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
