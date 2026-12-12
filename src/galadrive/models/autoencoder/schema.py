"""The ordered semantic Gaussian interface shared by perception and GaussianAE."""
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class GaussianSchema:
    num_gaussians: int = 28800
    semantic_dim: int = 10
    feature_dim: int = 0
    opacity_mode: str = "probability"
    semantic_mode: str = "probabilities"
    quaternion_order: str = "wxyz"
    version: str = "gaussianseed_q800_r36_probabilities_v1"
    semantic_activation: str = "softmax"

    def __post_init__(self):
        if self.num_gaussians <= 0:
            raise ValueError("num_gaussians must be positive")
        if (self.semantic_dim != 10 or self.feature_dim != 0
                or self.opacity_mode != "probability" or self.semantic_mode != "probabilities"
                or self.quaternion_order != "wxyz" or self.semantic_activation != "softmax"):
            raise ValueError("GaLaDrive requires ten semantic probabilities and wxyz quaternions")

    @property
    def property_dim(self):
        return 21

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**dict(value))

    def validate_semantics(self, value, *, finite=True):
        if value.shape[-1] != 10 or (finite and not torch.isfinite(value).all()):
            raise ValueError("Expected ten finite semantic probabilities")
        if (value < 0).any():
            raise ValueError("Semantic probabilities cannot be negative")
        total = value.float().sum(-1)
        if not torch.allclose(total, torch.ones_like(total), atol=2e-2, rtol=2e-2):
            raise ValueError("Semantic probabilities must sum to one")
