
from __future__ import annotations

import torch
import torch.nn as nn


class EDFAMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EDFACNN1D(nn.Module):
    def __init__(self, in_len: int, out_dim: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, padding=4),
            nn.GELU(),
            nn.Conv1d(16, 32, kernel_size=7, padding=3),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=7, padding=3),
            nn.GELU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(32),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LazyLinear(512),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(512, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        return self.head(self.features(x))


def build_model(name: str, in_dim: int, out_dim: int) -> nn.Module:
    name = name.lower()
    if name == "mlp":
        return EDFAMLP(in_dim=in_dim, out_dim=out_dim)
    if name == "cnn1d":
        return EDFACNN1D(in_len=in_dim, out_dim=out_dim)
    raise ValueError("model must be 'mlp' or 'cnn1d'")
