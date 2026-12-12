from __future__ import annotations

import torch
from torch import Tensor, nn

from galadrive.models.autoencoder.schema import GaussianSchema


class GaussianPropertyHeads(nn.Module):
    """Separate attribute heads in transformed, normalized coordinates."""

    def __init__(self, hidden_dim: int, schema: GaussianSchema) -> None:
        super().__init__()
        self.names = ["means", "log_scales", "rotations", "opacities", "semantics"]
        widths = [3, 3, 4, 1, schema.semantic_dim]
        if schema.feature_dim:
            self.names.append("features")
            widths.append(schema.feature_dim)
        self.heads = nn.ModuleDict(
            {
                name: nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, width))
                for name, width in zip(self.names, widths)
            }
        )

    def forward(self, value: Tensor) -> Tensor:
        return torch.cat([self.heads[name](value) for name in self.names], dim=-1)
