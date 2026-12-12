import torch
from torch import Tensor, nn


class FeedForward(nn.Module):
    def __init__(self, dim: int, multiplier: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = int(dim * multiplier)
        self.net = nn.Sequential(
            nn.Linear(dim, hidden * 2),
            nn.SiLU(),
            GatedLinearUnit(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, value: Tensor) -> Tensor:
        return self.net(value)


class GatedLinearUnit(nn.Module):
    def __init__(self, split_dim: int) -> None:
        super().__init__()
        self.split_dim = split_dim

    def forward(self, value: Tensor) -> Tensor:
        left, gate = value.split(self.split_dim, dim=-1)
        return left * torch.sigmoid(gate)
