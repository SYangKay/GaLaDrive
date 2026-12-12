"""Framewise occupancy VAE adapted from DOME's VAERes2D (Apache-2.0).

Modified for eleven classes, ignored labels, explicit log variance, and tokens.
See https://github.com/gusongen/DOME/tree/02677f93/model/VAE.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Mapping

import torch
from torch import nn

from .vae_blocks import Decoder2D, Encoder2D


@dataclass(frozen=True)
class OccupancyVAEConfig:
    grid_shape: tuple[int, int, int] = (200, 200, 16)
    num_classes: int = 11
    empty_label: int = 10
    ignore_label: int = 255
    embedding_dim: int = 8
    base_channels: int = 64
    channel_multipliers: tuple[int, ...] = (1, 2, 4, 8)
    num_res_blocks: int = 2
    latent_channels: int = 64
    attention_resolutions: tuple[int, ...] = (50,)
    dropout: float = 0.0
    logvar_min: float = -30.0
    logvar_max: float = 20.0

    def __post_init__(self):
        object.__setattr__(self, "grid_shape", tuple(self.grid_shape))
        object.__setattr__(self, "channel_multipliers", tuple(self.channel_multipliers))
        object.__setattr__(self, "attention_resolutions", tuple(self.attention_resolutions))
        if len(self.grid_shape) != 3 or min(self.grid_shape) < 1:
            raise ValueError("grid_shape must contain positive X, Y, Z dimensions")
        if not self.channel_multipliers or min(self.channel_multipliers) < 1:
            raise ValueError("Channel multipliers must be positive")
        if min(self.embedding_dim, self.base_channels, self.latent_channels, self.num_res_blocks) < 1:
            raise ValueError("VAE dimensions must be positive")
        if not 0 <= self.empty_label < self.num_classes or 0 <= self.ignore_label < self.num_classes:
            raise ValueError("Empty is a valid class; ignore must be outside the class vocabulary")
        if self.logvar_min >= self.logvar_max or not 0 <= self.dropout < 1:
            raise ValueError("Invalid posterior clamp or dropout")

    def to_dict(self):
        return asdict(self)


class OccupancyVAE(nn.Module):
    def __init__(self, config: Mapping | OccupancyVAEConfig | None = None):
        super().__init__()
        self.config = config if isinstance(config, OccupancyVAEConfig) else OccupancyVAEConfig(**dict(config or {}))
        cfg = self.config
        self.stage_shapes = [cfg.grid_shape[:2]]
        for _ in cfg.channel_multipliers[1:]:
            self.stage_shapes.append(tuple((size + 1) // 2 for size in self.stage_shapes[-1]))
        self.latent_shape = (cfg.latent_channels, *self.stage_shapes[-1])
        self.num_latents = self.latent_shape[1] * self.latent_shape[2]
        self.latent_dim = cfg.latent_channels
        self.class_embeds = nn.Embedding(cfg.num_classes, cfg.embedding_dim)
        channels = cfg.grid_shape[2] * cfg.embedding_dim
        shared = dict(base_channels=cfg.base_channels, channel_multipliers=cfg.channel_multipliers,
                      num_res_blocks=cfg.num_res_blocks, latent_channels=cfg.latent_channels,
                      attention_resolutions=cfg.attention_resolutions, dropout=cfg.dropout)
        self.encoder = Encoder2D(in_channels=channels, resolution=cfg.grid_shape[0], **shared)
        self.decoder = Decoder2D(out_channels=channels, stage_shapes=self.stage_shapes, **shared)

    def embed_labels(self, labels):
        if labels.ndim != 4 or tuple(labels.shape[1:]) != self.config.grid_shape:
            raise ValueError(f"Expected occupancy labels [B,{self.config.grid_shape}]")
        if labels.is_floating_point() or labels.dtype == torch.bool:
            raise ValueError("Occupancy labels must use an integer dtype")
        valid = labels != self.config.ignore_label
        if ((labels[valid] < 0) | (labels[valid] >= self.config.num_classes)).any():
            raise ValueError("Occupancy label is outside the class vocabulary")
        labels = labels.long().masked_fill(~valid, self.config.empty_label)
        value = self.class_embeds(labels)
        batch, x_size, y_size = labels.shape[:3]
        # Channels are z-major and embedding-minor, matching DOME's (d c) fold.
        return value.reshape(batch, x_size, y_size, -1).permute(0, 3, 1, 2).contiguous()

    def posterior(self, labels):
        moments = self.encoder(self.embed_labels(labels))
        mean, logvar = moments.chunk(2, dim=1)
        return mean, logvar.clamp(self.config.logvar_min, self.config.logvar_max)

    @staticmethod
    def to_tokens(value):
        if value.ndim != 4:
            raise ValueError("Expected a [B,C,X,Y] latent map")
        return value.flatten(2).transpose(1, 2).contiguous()

    def from_tokens(self, tokens):
        if tokens.ndim != 3 or tuple(tokens.shape[1:]) != (self.num_latents, self.latent_dim):
            raise ValueError(f"Expected latent tokens [B,{self.num_latents},{self.latent_dim}]")
        return tokens.transpose(1, 2).reshape(tokens.shape[0], *self.latent_shape)

    def encode(self, labels, sample=False):
        mean, logvar = self.posterior(labels)
        latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean) if sample else mean
        return self.to_tokens(latent)

    def decode(self, tokens):
        if self.decoder is None:
            raise RuntimeError("The VAE decoder was removed for planning-only inference")
        features = self.decoder(self.from_tokens(tokens))
        batch = features.shape[0]
        x_size, y_size, z_size = self.config.grid_shape
        features = features.permute(0, 2, 3, 1).reshape(batch, x_size, y_size, z_size, self.config.embedding_dim)
        logits = features @ self.class_embeds.weight.T
        return logits.permute(0, 4, 1, 2, 3).contiguous()

    def forward(self, labels, sample=True):
        mean, logvar = self.posterior(labels)
        latent = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean) if sample else mean
        tokens = self.to_tokens(latent)
        return {"logits": self.decode(tokens), "mean": mean, "logvar": logvar, "latent": tokens}

    def drop_decoder(self):
        self.decoder = None
        return self

    def online_modules(self):
        return self.class_embeds, self.encoder
