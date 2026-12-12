"""Geometric reconstruction and class-weighted semantic probability loss."""
from dataclasses import dataclass
import math

import torch
from galadrive.models.autoencoder.gaussian_tokenizer import (
    GaussianTokenizerLoss, GaussianTokenizerLossConfig,
)


@dataclass(frozen=True)
class SeedLossConfig(GaussianTokenizerLossConfig):
    semantic_channel_weights: tuple | list | None = None


class SeedWeightedGaussianLoss(GaussianTokenizerLoss):
    def __init__(self, schema, config):
        super().__init__(schema, config)
        weights = config.semantic_channel_weights
        if (schema.semantic_mode != 'probabilities' or schema.semantic_dim != 10
                or config.semantic_loss != 'mse' or weights is None
                or len(weights) != 10 or any(not math.isfinite(w) or w <= 0 for w in weights)):
            raise ValueError('Expected 10 probability channels and positive weighted-MSE weights')
        self.channel_weights = tuple(float(w) for w in weights)

    def forward(self, prediction, target):
        losses = super().forward(prediction, target)
        raw = losses['semantic']
        error = (prediction['semantics'].float() - target['semantics'].float()).square()
        per_channel = error.mean(dim=tuple(range(error.ndim - 1)))
        weights = per_channel.new_tensor(self.channel_weights)
        weighted = (per_channel * weights).sum() / weights.sum()
        properties = sum(losses[k] * getattr(self.config, k)
                         for k in ('position', 'scale', 'rotation', 'opacity'))
        losses['semantic'] = weighted
        losses['total'] = properties + self.config.semantic * weighted
        losses['semantic_unweighted'] = raw.detach()
        losses['semantic_vehicle'] = per_channel[1].detach()
        for channel, value in enumerate(per_channel):
            losses[f'semantic_class_{channel}'] = value.detach()
        return losses
