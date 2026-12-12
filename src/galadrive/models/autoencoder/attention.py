from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SDPAAttention(nn.Module):
    def __init__(
        self,
        query_dim: int,
        context_dim: int,
        output_dim: int,
        *,
        num_heads: int,
        head_dim: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.dropout = dropout
        self.q_proj = nn.Linear(query_dim, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(context_dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(context_dim, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, output_dim, bias=False)

    def _heads(self, value: Tensor) -> Tensor:
        batch, length, _ = value.shape
        return value.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query: Tensor, context: Tensor, mask: Tensor | None = None) -> Tensor:
        q = self._heads(self.q_proj(query))
        k = self._heads(self.k_proj(context))
        v = self._heads(self.v_proj(context))
        if mask is not None:
            if mask.ndim == 2:
                mask = mask[None, None]
            elif mask.ndim == 3:
                mask = mask[:, None]
            mask = mask.to(device=q.device)
        attended = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).contiguous().flatten(2)
        return self.out_proj(attended)
