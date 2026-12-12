from __future__ import annotations

import torch
from torch import Tensor, nn

from galadrive.models.autoencoder.blocks import CrossAttentionBlock
from galadrive.models.autoencoder.gaussian_embedding import GaussianSlotEmbedding


class GaussianTokenizerDecoder(nn.Module):
    def __init__(
        self,
        slots: GaussianSlotEmbedding,
        *,
        latent_dim: int,
        depth: int,
        num_heads: int,
        head_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.slots = slots
        self.blocks = nn.ModuleList(
            [
                CrossAttentionBlock(latent_dim, latent_dim, num_heads, head_dim, dropout)
                for _ in range(depth)
            ]
        )
        self.output_norm = nn.LayerNorm(latent_dim)

    def forward(self, latent: Tensor, anchor_xyz: Tensor | None = None) -> Tensor:
        queries = self.slots(latent.shape[0], anchor_xyz=anchor_xyz)
        for block in self.blocks:
            queries = block(queries, latent)
        decoded = self.output_norm(queries)
        return decoded
