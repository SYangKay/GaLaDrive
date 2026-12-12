from __future__ import annotations

import torch
from torch import Tensor, nn


class EgoStateEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        context_dim: int,
        num_context_tokens: int = 1,
        driving_command_classes: int = 0,
    ) -> None:
        super().__init__()
        if input_dim <= 0 or num_context_tokens <= 0:
            raise ValueError("Ego dimensions must be positive")
        self.input_dim = input_dim
        self.context_dim = context_dim
        self.num_context_tokens = num_context_tokens
        self.driving_command_classes = driving_command_classes
        # Keep absolute speed and acceleration after field-wise normalization.
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, context_dim * 2),
            nn.SiLU(),
            nn.Linear(context_dim * 2, context_dim * num_context_tokens),
        )
        self.token_embedding = nn.Parameter(
            torch.randn(1, num_context_tokens, context_dim) * 0.02
        )
        self.command_embedding = (
            nn.Embedding(driving_command_classes, context_dim)
            if driving_command_classes > 0
            else None
        )

    def forward(self, state: Tensor, driving_command: Tensor | None = None) -> Tensor:
        if state.ndim != 2 or state.shape[-1] != self.input_dim:
            raise ValueError(f"ego state must be [B,{self.input_dim}]")
        encoded = self.encoder(state).view(-1, self.num_context_tokens, self.context_dim)
        if self.command_embedding is not None:
            if driving_command is None:
                raise ValueError("driving_command is required by the configured ego encoder")
            command = driving_command.reshape(-1).long()
            if command.shape[0] != state.shape[0]:
                raise ValueError("driving_command batch dimension does not match ego state")
            if (command < 0).any() or (command >= self.driving_command_classes).any():
                raise ValueError("driving_command contains an out-of-range class id")
            encoded = encoded + self.command_embedding(command)[:, None]
        elif driving_command is not None:
            raise ValueError("driving_command was provided but command conditioning is disabled")
        return encoded + self.token_embedding
