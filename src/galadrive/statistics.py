"""Representation-independent streaming channel statistics."""
from __future__ import annotations

import torch
from torch import Tensor


class RunningMoments:
    """Numerically stable channel-wise moments accumulated in float64."""

    def __init__(self, channels: int) -> None:
        self.count = 0
        self.mean = torch.zeros(channels, dtype=torch.float64)
        self.m2 = torch.zeros(channels, dtype=torch.float64)

    def update(self, value: Tensor) -> None:
        flat = value.detach().reshape(-1, value.shape[-1]).double().cpu()
        if flat.numel() == 0:
            return
        if not torch.isfinite(flat).all():
            raise ValueError("Cannot accumulate statistics containing NaN or Inf")
        batch_count = flat.shape[0]
        batch_mean = flat.mean(dim=0)
        batch_m2 = ((flat - batch_mean) ** 2).sum(dim=0)
        if self.count == 0:
            self.count = batch_count
            self.mean = batch_mean
            self.m2 = batch_m2
            return
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * (batch_count / total)
        self.m2 += batch_m2 + delta.square() * self.count * batch_count / total
        self.count = total

    def result(self, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
        if self.count == 0:
            raise RuntimeError("No samples accumulated")
        variance = self.m2 / max(self.count - 1, 1)
        return self.mean.float(), variance.clamp_min(eps**2).sqrt().float()
