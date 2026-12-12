from __future__ import annotations

import torch
from torch import Tensor, nn

from galadrive.models.autoencoder.blocks import CrossAttentionBlock, SelfAttentionBlock
from galadrive.models.autoencoder.gaussian_embedding import GaussianInputEmbedding


class GaussianTokenizerEncoder(nn.Module):
    def __init__(
        self,
        input_embedding: GaussianInputEmbedding,
        *,
        num_latents: int,
        latent_dim: int,
        depth: int,
        num_heads: int,
        head_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.input_embedding = input_embedding
        self.latent_queries = nn.Parameter(torch.randn(1, num_latents, latent_dim) * 0.02)
        self.cross = CrossAttentionBlock(
            latent_dim, latent_dim, num_heads, head_dim, dropout
        )
        self.blocks = nn.ModuleList(
            [SelfAttentionBlock(latent_dim, num_heads, head_dim, dropout) for _ in range(depth)]
        )
        self.output_norm = nn.LayerNorm(latent_dim)

    def forward(self, gaussian: Tensor, anchor_xyz: Tensor | None = None) -> Tensor:
        tokens = self.input_embedding(gaussian, anchor_xyz)
        latent = self.latent_queries.expand(gaussian.shape[0], -1, -1)
        latent = self.cross(latent, tokens)
        for block in self.blocks:
            latent = block(latent)
        latent = self.output_norm(latent)
        return latent
