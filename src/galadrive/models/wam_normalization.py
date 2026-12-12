"""Channel statistics carried with each world/action checkpoint."""
from __future__ import annotations

import torch
from torch import Tensor, nn


class TensorNormalizer(nn.Module):
    def __init__(self, mean, std, *, floor=1e-6):
        super().__init__()
        mean, std = torch.as_tensor(mean).float(), torch.as_tensor(std).float()
        if mean.ndim != 1 or mean.shape != std.shape:
            raise ValueError("Normalization statistics must be matching channel vectors")
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
            raise ValueError("Normalization statistics must be finite, with nonnegative std")
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", torch.maximum(std, torch.as_tensor(floor).float()).clone())

    def normalize(self, value: Tensor) -> Tensor:
        return (value - self.mean) / self.std

    def denormalize(self, value: Tensor) -> Tensor:
        return value * self.std + self.mean


class ActionNormalizer(TensorNormalizer):
    def __init__(self, mean, std, *, floor=(0.1, 0.1, 0.01)):
        if torch.as_tensor(mean).shape != (3,) or torch.as_tensor(std).shape != (3,):
            raise ValueError("Action statistics must be [3] for x, y, heading")
        super().__init__(mean, std, floor=floor)

    @staticmethod
    def wrap_heading(value):
        value = value.float().clone()
        value[..., 2] = torch.atan2(value[..., 2].sin(), value[..., 2].cos())
        return value

    def normalize(self, value):
        return super().normalize(self.wrap_heading(value))

    def denormalize(self, value):
        return self.wrap_heading(super().denormalize(value))
