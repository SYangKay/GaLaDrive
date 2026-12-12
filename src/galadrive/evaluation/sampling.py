"""Scene-indexed noise, independent of worker and batch order."""

from __future__ import annotations

import hashlib
from typing import Sequence

import torch


def sample_key(log_name, token):
    return repr((str(log_name), str(token)))


def stable_seed(seed: int, *parts: str) -> int:
    digest = hashlib.sha256(repr((int(seed), *parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)


def fixed_gaussian_noise(reference, sample_keys: Sequence[str], *, seed: int, stream: str):
    if reference.shape[0] != len(sample_keys):
        raise ValueError("Noise batch size and scene identity count differ")
    if not sample_keys:
        return torch.empty_like(reference)
    samples = [
        torch.randn(
            reference.shape[1:],
            generator=torch.Generator().manual_seed(stable_seed(seed, stream, key)),
            dtype=torch.float32,
        )
        for key in sample_keys
    ]
    return torch.stack(samples).to(device=reference.device, dtype=reference.dtype)
