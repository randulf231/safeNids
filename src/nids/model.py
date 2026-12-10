"""MLP intrusion detector over Modbus packet features.

Feature standardization is a layer inside the network, so the model takes raw
feature values (bytes, counts, log-seconds). Adversarial attacks then perturb
those raw values directly, which is what protocol-compliance constraints are
written in.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class Standardize(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.where(std > 0, std, 1.0), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class MLPDetector(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray, n_classes: int,
                 hidden: tuple[int, ...] = (256, 128, 64), dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = [Standardize(mean, std)]
        width = len(mean)
        for h in hidden:
            layers += [nn.Linear(width, h), nn.ReLU(), nn.Dropout(dropout)]
            width = h
        layers.append(nn.Linear(width, n_classes))
        self.net = nn.Sequential(*layers)
        self.config = {"n_features": len(mean), "n_classes": n_classes, "hidden": list(hidden), "dropout": dropout}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def save(model: MLPDetector, path, extra: dict | None = None) -> None:
    torch.save({"config": model.config, "state_dict": model.state_dict(), **(extra or {})}, path)


def load(path) -> tuple[MLPDetector, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    n = cfg["n_features"]
    model = MLPDetector(np.zeros(n), np.ones(n), cfg["n_classes"], tuple(cfg["hidden"]), cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
