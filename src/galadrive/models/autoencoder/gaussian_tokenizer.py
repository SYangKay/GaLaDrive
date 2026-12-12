from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from galadrive.models.autoencoder.gaussian_embedding import (
    GaussianInputEmbedding,
    GaussianSlotEmbedding,
)
from galadrive.models.autoencoder.gaussian_heads import GaussianPropertyHeads
from galadrive.models.autoencoder.tokenizer_decoder import GaussianTokenizerDecoder
from galadrive.models.autoencoder.tokenizer_encoder import GaussianTokenizerEncoder
from galadrive.models.autoencoder.normalization import GaussianNormalizer, safe_logit
from galadrive.models.autoencoder.schema import GaussianSchema


class GaussianTokenizer(nn.Module):
    def __init__(
        self,
        schema: GaussianSchema,
        *,
        stats: Mapping | None = None,
        latent_dim: int = 32,
        hidden_dim: int | None = 256,
        num_latents: int = 512,
        encoder_depth: int = 4,
        decoder_depth: int = 4,
        num_heads: int = 8,
        head_dim: int = 32,
        positional_mode: str = "index",
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.schema = schema
        self.latent_dim = latent_dim
        # Only the boundary projections depend on the bottleneck width.
        self.hidden_dim = latent_dim if hidden_dim is None else hidden_dim
        if min(self.hidden_dim, latent_dim, num_latents) <= 0:
            raise ValueError("hidden_dim, latent_dim and num_latents must be positive")
        self.num_latents = num_latents
        self.normalizer = GaussianNormalizer(schema, stats)
        shared_slots = GaussianSlotEmbedding(
            schema.num_gaussians, self.hidden_dim, positional_mode
        )
        embedding = GaussianInputEmbedding(
            self.normalizer.dim, self.hidden_dim, shared_slots
        )
        self.encoder = GaussianTokenizerEncoder(
            embedding,
            num_latents=num_latents,
            latent_dim=self.hidden_dim,
            depth=encoder_depth,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
        )
        self.decoder = GaussianTokenizerDecoder(
            shared_slots,
            latent_dim=self.hidden_dim,
            depth=decoder_depth,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
        )
        self.heads = GaussianPropertyHeads(self.hidden_dim, schema)
        self.to_latent = (
            nn.Identity() if self.hidden_dim == latent_dim
            else nn.Linear(self.hidden_dim, latent_dim)
        )
        self.from_latent = (
            nn.Identity() if self.hidden_dim == latent_dim
            else nn.Linear(latent_dim, self.hidden_dim)
        )

    def encode(self, batch: Mapping[str, Tensor]) -> Tensor:
        normalized = self.normalizer.normalize(batch)
        return self.to_latent(self.encoder(normalized, batch.get("anchor_xyz")))

    def decode(
        self, latent: Tensor, anchor_xyz: Tensor | None = None
    ) -> dict[str, Tensor]:
        if latent.ndim != 3 or tuple(latent.shape[1:]) != (self.num_latents, self.latent_dim):
            raise ValueError(
                f"Expected latent [B,{self.num_latents},{self.latent_dim}], got {tuple(latent.shape)}"
            )
        decoded = self.decoder(self.from_latent(latent), anchor_xyz)
        encoded_reconstruction = self.heads(decoded)
        reconstruction = self.normalizer.denormalize(encoded_reconstruction)
        reconstruction["encoded"] = encoded_reconstruction
        return reconstruction

    def forward(
        self, batch: Mapping[str, Tensor]
    ) -> dict[str, Tensor | dict[str, Tensor]]:
        latent = self.encode(batch)
        reconstruction = self.decode(latent, batch.get("anchor_xyz"))
        return {"latent": latent, "reconstruction": reconstruction}


@dataclass(frozen=True)
class GaussianTokenizerLossConfig:
    position: float = 1.0
    scale: float = 1.0
    rotation: float = 1.0
    opacity: float = 1.0
    semantic: float = 1.0
    feature: float = 1.0
    semantic_loss: str = "mse"
    opacity_loss: str = "bce"


class GaussianTokenizerLoss(nn.Module):
    def __init__(
        self, schema: GaussianSchema, config: GaussianTokenizerLossConfig | None = None
    ) -> None:
        super().__init__()
        self.schema = schema
        self.config = config or GaussianTokenizerLossConfig()
        if self.config.semantic_loss != "mse":
            raise ValueError("The mainline AE uses weighted semantic MSE")

    def forward(
        self, prediction: Mapping[str, Tensor], target: Mapping[str, Tensor]
    ) -> dict[str, Tensor]:
        # Cast before log/normalization; autocast alone does not make these safe.
        prediction = {key: value.float() for key, value in prediction.items()}
        target = {
            key: value.float()
            for key, value in target.items()
            if isinstance(value, Tensor)
        }
        losses: dict[str, Tensor] = {}
        losses["position"] = F.smooth_l1_loss(prediction["means"], target["means"])
        losses["scale"] = F.smooth_l1_loss(
            prediction["scales"].clamp_min(1e-8).log(),
            target["scales"].clamp_min(1e-8).log(),
        )
        pred_q = F.normalize(prediction["rotations"], dim=-1)
        target_q = F.normalize(target["rotations"], dim=-1)
        losses["rotation"] = (1 - (pred_q * target_q).sum(dim=-1).abs()).mean()
        if (
            self.config.opacity_loss == "bce"
            and self.schema.opacity_mode == "probability"
        ):
            logits = prediction.get("opacity_logits")
            if logits is None:
                logits = safe_logit(prediction["opacities"], eps=1e-6)
            losses["opacity"] = F.binary_cross_entropy_with_logits(
                logits,
                target["opacities"].clamp(0, 1),
            )
        elif self.config.opacity_loss == "smooth_l1":
            losses["opacity"] = F.smooth_l1_loss(
                prediction["opacities"], target["opacities"]
            )
        else:
            raise ValueError(f"Unsupported opacity loss: {self.config.opacity_loss}")
        if self.config.semantic_loss == "mse":
            losses["semantic"] = F.mse_loss(
                prediction["semantics"], target["semantics"]
            )
        else:
            raise ValueError(f"Unsupported semantic loss: {self.config.semantic_loss}")
        if self.schema.feature_dim:
            losses["feature"] = F.mse_loss(prediction["features"], target["features"])
        weights = {
            "position": self.config.position,
            "scale": self.config.scale,
            "rotation": self.config.rotation,
            "opacity": self.config.opacity,
            "semantic": self.config.semantic,
            "feature": self.config.feature,
        }
        losses["total"] = sum(loss * weights[name] for name, loss in losses.items())
        return losses
