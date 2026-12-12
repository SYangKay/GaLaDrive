from __future__ import annotations

import math

import torch
from torch import Tensor, nn


class TimestepEmbedding(nn.Module):
    def __init__(self, dim: int, frequency_dim: int = 256) -> None:
        super().__init__()
        self.frequency_dim = frequency_dim
        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, timestep: Tensor) -> Tensor:
        if timestep.ndim != 1:
            raise ValueError(f"timestep must be [B], got {tuple(timestep.shape)}")
        half = self.frequency_dim // 2
        frequencies = torch.exp(
            -math.log(10_000)
            * torch.arange(half, device=timestep.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        angles = timestep.float()[:, None] * frequencies[None]
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        if self.frequency_dim % 2:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return self.mlp(embedding.to(dtype=self.mlp[0].weight.dtype))


class FeedForward(nn.Module):
    def __init__(self, dim: int, multiplier: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * multiplier)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden * 2),
            nn.SiLU(),
            GatedLinearUnit(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class GatedLinearUnit(nn.Module):
    def __init__(self, split_dim: int) -> None:
        super().__init__()
        self.split_dim = split_dim

    def forward(self, value: Tensor) -> Tensor:
        left, gate = value.split(self.split_dim, dim=-1)
        return left * torch.sigmoid(gate)
