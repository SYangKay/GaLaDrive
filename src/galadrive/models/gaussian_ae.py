"""Deterministic semantic Gaussian compression with shared representation slots."""
from dataclasses import asdict, dataclass
from collections.abc import Mapping

import torch

from .autoencoder.gaussian_tokenizer import GaussianTokenizer
from .autoencoder.loss import SeedLossConfig, SeedWeightedGaussianLoss
from .autoencoder.normalization import GaussianStatsAccumulator
from .autoencoder.schema import GaussianSchema


@dataclass(frozen=True)
class GaussianAEConfig:
    num_gaussians: int = 28800
    num_latents: int = 512
    latent_dim: int = 32
    hidden_dim: int = 256
    encoder_depth: int = 4
    decoder_depth: int = 4
    num_heads: int = 8
    head_dim: int = 32
    positional_mode: str = "index"
    dropout: float = 0.0

    def to_dict(self):
        return asdict(self)


class GaussianAE(GaussianTokenizer):
    def __init__(self, config: Mapping | GaussianAEConfig | None = None, stats=None):
        cfg = config if isinstance(config, GaussianAEConfig) else GaussianAEConfig(**dict(config or {}))
        if cfg.positional_mode != "index":
            raise ValueError("The mainline AE uses shared index embeddings")
        schema = GaussianSchema(num_gaussians=cfg.num_gaussians)
        architecture = cfg.to_dict()
        architecture.pop("num_gaussians")
        super().__init__(schema, stats=stats, **architecture)
        self.config = cfg

    def encode(self, batch):
        if isinstance(batch, torch.Tensor):
            batch = unpack_gaussians(batch)
        if batch["means"].shape[-2:] != (self.schema.num_gaussians, 3):
            raise ValueError("Gaussian count does not match the shared slot embedding")
        return super().encode(batch)

    def forward(self, batch):
        if isinstance(batch, torch.Tensor):
            batch = unpack_gaussians(batch)
        return super().forward(batch)


class GaussianAELoss(SeedWeightedGaussianLoss):
    def __init__(self, config=None, schema=None):
        settings = dict(position=1.0, scale=1.0, rotation=1.0, opacity=1.0,
                        semantic=2.0, semantic_loss="mse", opacity_loss="bce",
                        semantic_channel_weights=[1., 2., 1., 1., 1., 1., 1., 1., 1., 1.])
        settings.update(config or {})
        super().__init__(schema or GaussianSchema(), SeedLossConfig(**settings))


def pack_gaussians(attributes):
    return torch.cat([attributes[key] for key in
                      ("means", "scales", "rotations", "opacities", "semantics")], dim=-1)


def unpack_gaussians(value):
    if value.ndim != 3 or value.shape[-1] != 21:
        raise ValueError("Expected Gaussian attributes [B,N,21]")
    fields = value.split([3, 3, 4, 1, 10], dim=-1)
    return dict(zip(("means", "scales", "rotations", "opacities", "semantics"), fields))


__all__ = ["GaussianAE", "GaussianAEConfig", "GaussianAELoss", "GaussianSchema",
           "GaussianStatsAccumulator", "pack_gaussians", "unpack_gaussians"]
