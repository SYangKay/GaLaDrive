from __future__ import annotations

from torch import Tensor, nn


class GaussianSlotEmbedding(nn.Module):
    def __init__(self, num_gaussians: int, dim: int, mode: str = "index") -> None:
        super().__init__()
        if mode != "index":
            raise ValueError("The mainline uses learned Gaussian slot indices")
        self.num_gaussians, self.dim, self.mode = num_gaussians, dim, mode
        self.index = nn.Embedding(num_gaussians, dim)

    def forward(self, batch_size: int, *, anchor_xyz: Tensor | None = None) -> Tensor:
        return self.index.weight.unsqueeze(0).expand(batch_size, -1, -1)


class GaussianInputEmbedding(nn.Module):
    def __init__(self, input_dim: int, dim: int, slots: GaussianSlotEmbedding) -> None:
        super().__init__()
        self.slots = slots
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(self, value: Tensor, anchor_xyz: Tensor | None = None) -> Tensor:
        embedded = self.mlp(value)
        return embedded + self.slots(value.shape[0], anchor_xyz=anchor_xyz)
