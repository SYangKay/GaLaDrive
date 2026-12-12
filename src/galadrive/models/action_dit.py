from __future__ import annotations

from torch import Tensor, nn


class ActionDiTIO(nn.Module):
    """Action-expert input/output projections around shared MoT blocks."""

    def __init__(self, action_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_projection = nn.Linear(action_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.velocity_head = nn.Linear(hidden_dim, action_dim)

    def embed(self, action: Tensor) -> Tensor:
        return self.input_projection(action)

    def velocity(self, hidden: Tensor) -> Tensor:
        return self.velocity_head(self.output_norm(hidden))
