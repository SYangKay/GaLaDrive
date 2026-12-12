from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class FlowBatch:
    noisy: Tensor
    timestep: Tensor
    target_velocity: Tensor
    noise: Tensor
    clean: Tensor


def make_flow_batch(
    clean: Tensor, *, noise: Tensor | None = None, timestep: Tensor | None = None
) -> FlowBatch:
    if clean.ndim < 2:
        raise ValueError("clean must include batch and feature dimensions")
    noise = torch.randn_like(clean) if noise is None else noise
    if noise.shape != clean.shape:
        raise ValueError("noise and clean must have identical shapes")
    if timestep is None:
        timestep = torch.rand(clean.shape[0], device=clean.device, dtype=clean.dtype)
    if tuple(timestep.shape) != (clean.shape[0],):
        raise ValueError("timestep must be [B]")
    shape = (clean.shape[0],) + (1,) * (clean.ndim - 1)
    t = timestep.reshape(shape)
    noisy = (1 - t) * noise + t * clean
    return FlowBatch(noisy, timestep, clean - noise, noise, clean)
