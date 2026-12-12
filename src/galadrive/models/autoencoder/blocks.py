from __future__ import annotations

from torch import Tensor, nn

from galadrive.models.autoencoder.common import FeedForward
from galadrive.models.autoencoder.attention import SDPAAttention


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = SDPAAttention(
            dim, dim, dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = FeedForward(dim, dropout=dropout)

    def forward(self, value: Tensor) -> Tensor:
        normalized = self.norm1(value)
        value = value + self.attention(normalized, normalized)
        return value + self.ffn(self.norm2(value))


class CrossAttentionBlock(nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: int,
        num_heads: int,
        head_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(query_dim)
        self.context_norm = nn.LayerNorm(context_dim)
        self.attention = SDPAAttention(
            query_dim,
            context_dim,
            query_dim,
            num_heads=num_heads,
            head_dim=head_dim,
            dropout=dropout,
        )
        self.ffn_norm = nn.LayerNorm(query_dim)
        self.ffn = FeedForward(query_dim, dropout=dropout)

    def forward(self, query: Tensor, context: Tensor) -> Tensor:
        query = query + self.attention(self.query_norm(query), self.context_norm(context))
        return query + self.ffn(self.ffn_norm(query))
