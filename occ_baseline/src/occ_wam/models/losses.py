"""Occupancy reconstruction and posterior losses.

Lovasz-Softmax follows Maxim Berman's implementation (2018, MIT), as used
by DOME (Apache-2.0). Modified to use a shared explicit validity mask.
https://github.com/bermanmaxim/LovaszSoftmax
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn
import torch.nn.functional as F


def _lovasz_gradient(sorted_foreground):
    count = sorted_foreground.sum()
    intersection = count - sorted_foreground.cumsum(0)
    union = count + (1.0 - sorted_foreground).cumsum(0)
    gradient = 1.0 - intersection / union
    if gradient.numel() > 1:
        gradient = torch.cat((gradient[:1], gradient[1:] - gradient[:-1]))
    return gradient


def occupancy_reconstruction_loss(logits, target, mask=None, ignore_label=255):
    """Mean CE and present-class Lovasz over valid voxels, including empty."""
    if logits.ndim != 5 or target.shape != logits.shape[:1] + logits.shape[2:]:
        raise ValueError("Expected logits [B,K,X,Y,Z] and labels [B,X,Y,Z]")
    if target.is_floating_point() or target.dtype == torch.bool:
        raise ValueError("Occupancy labels must use an integer dtype")
    valid = target != ignore_label
    if mask is not None:
        if mask.shape != target.shape:
            raise ValueError("The occupancy mask must have the same shape as the labels")
        valid = valid & mask.bool()
    labels = target[valid].long()
    if labels.numel() == 0:
        zero = logits.float().sum() * 0.0
        return {"ce": zero, "lovasz": zero}
    if ((labels < 0) | (labels >= logits.shape[1])).any():
        raise ValueError("Occupancy label is outside the class vocabulary")
    scores = logits.permute(0, 2, 3, 4, 1)[valid].float()
    ce = F.cross_entropy(scores, labels)
    probabilities = scores.softmax(dim=-1)
    class_losses = []
    for label in labels.unique():
        foreground = (labels == label).to(probabilities.dtype)
        errors = (foreground - probabilities[:, label]).abs()
        errors, permutation = errors.sort(descending=True)
        gradient = _lovasz_gradient(foreground[permutation])
        class_losses.append(torch.dot(errors, gradient))
    return {"ce": ce, "lovasz": torch.stack(class_losses).mean()}


@dataclass(frozen=True)
class OccupancyVAELossConfig:
    ce_weight: float = 10.0
    lovasz_weight: float = 1.0
    kl_weight: float = 5e-5
    ignore_label: int = 255

    def __post_init__(self):
        if min(self.ce_weight, self.lovasz_weight, self.kl_weight) < 0:
            raise ValueError("Loss weights must be non-negative")


class OccupancyVAELoss(nn.Module):
    def __init__(self, config: Mapping | OccupancyVAELossConfig | None = None):
        super().__init__()
        self.config = config if isinstance(config, OccupancyVAELossConfig) else OccupancyVAELossConfig(**dict(config or {}))

    def forward(self, output, target, mask=None):
        terms = occupancy_reconstruction_loss(output["logits"], target, mask, self.config.ignore_label)
        mean, logvar = output["mean"].float(), output["logvar"].float()
        if mean.ndim != 4 or mean.shape != logvar.shape or mean.shape[0] != target.shape[0]:
            raise ValueError("Expected matching posterior mean and log variance [B,C,X,Y]")
        # Sum each frame's latent variables, then average frames, matching DOME.
        kl = 0.5 * (mean.square() + logvar.exp() - 1.0 - logvar).flatten(1).sum(1).mean()
        total = self.config.ce_weight * terms["ce"] + self.config.lovasz_weight * terms["lovasz"] + self.config.kl_weight * kl
        return {"total": total, **terms, "kl": kl}
