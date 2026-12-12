"""Explicit semantic weights for fine-tuning; preserve the installed frontend.

NLL uses a weighted mean, so a common rescaling of every class weight cancels.
The 'none' policy nevertheless makes recorded/effective vehicle weight exactly 1.
"""
from __future__ import annotations

import math


def weight_specification(settings):
    classes = int(settings.get('num_classes', 10))
    values = settings.get('class_weights', [1.] * classes)
    if len(values) != classes:
        raise ValueError('class_weights must contain one value per occupied class')
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
           not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('class_weights must be finite positive numbers')
    values = [float(v) for v in values]
    normalization = settings.get('class_weight_normalization', 'mean_one')
    if normalization not in ('none', 'mean_one'):
        raise ValueError('class_weight_normalization must be none or mean_one')
    factor = classes / sum(values) if normalization == 'mean_one' else 1.
    return dict(normalization=normalization, requested=values,
                effective=[v * factor for v in values],
                class_ids=list(range(classes)), empty_label=int(settings.get('empty_label', classes)),
                nll_weight=float(settings.get('nll_weight', 10.)),
                rare_classes=list(settings.get('rare_classes', [])),
                binary_weight=1., applies_to='occupied_semantic_nll_only')


def build_loss(settings):
    import torch
    from .losses import GaussianSeedLoss
    specification = weight_specification(settings)
    loss = GaussianSeedLoss(settings)
    if specification['normalization'] == 'none':
        with torch.no_grad():
            loss.class_weights.copy_(loss.class_weights.new_tensor(specification['effective']))
    return loss, specification
