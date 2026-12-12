"""GaussianSeed intermediate rendering and bidirectional position supervision.

Adapted mathematically from GUSD commit 0a5ab9e59208a09fbd986c28a86b84b138c85f21.
nuScenes class frequencies/rare-class IDs are not transplanted to NAVSIM.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from .renderer import _configuration


def voxel_centers(config, device, batch=1):
    pc_range, spacing, shape = _configuration(config)
    axes = [(torch.arange(n, device=device, dtype=torch.float32) + .5) * spacing + pc_range[i]
            for i, n in enumerate(shape)]
    xyz = torch.stack(torch.meshgrid(*axes, indexing='ij'), -1).reshape(1, -1, 3)
    return xyz.expand(batch, -1, -1)


@torch.no_grad()
def nearest_indices(reference, query, backend='auto', chunk_size=1024):
    """Exact nearest-neighbor indices; assignments detached, matched points are not.

    mmcv CUDA KNN is preferred when present. cKDTree is an exact CPU indexing
    fallback that avoids quadratic GPU allocation; bounded torch chunks are the
    dependency-free fallback. No sampling/truncation of occupied GT is applied.
    """
    if reference.ndim != 2 or query.ndim != 2 or reference.shape[-1] != 3 or query.shape[-1] != 3:
        raise ValueError('Nearest-neighbor inputs must be [N,3]')
    if reference.shape[0] == 0:
        raise ValueError('Nearest-neighbor reference cannot be empty')
    if query.shape[0] == 0:
        return torch.empty(0, dtype=torch.long, device=query.device)
    if backend not in ('auto', 'mmcv', 'scipy', 'torch'):
        raise ValueError('Unknown nearest-neighbor backend')
    if backend in ('auto', 'mmcv') and query.is_cuda:
        try:
            from mmcv.ops import knn
        except (ImportError, ModuleNotFoundError):
            if backend == 'mmcv':
                raise RuntimeError('mmcv CUDA knn is unavailable')
        else:
            return knn(1, reference[None].contiguous(), query[None].contiguous()).reshape(-1).long()
    if backend in ('auto', 'scipy'):
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            if backend == 'scipy':
                raise
        else:
            tree = cKDTree(reference.detach().float().cpu().numpy())
            _, idx = tree.query(query.detach().float().cpu().numpy(), k=1, workers=1)
            return torch.as_tensor(idx, dtype=torch.long, device=query.device)
    if backend == 'mmcv':
        raise RuntimeError('mmcv backend requires CUDA tensors')
    results = []
    for q in query.split(int(chunk_size)):
        best = torch.full((q.shape[0],), float('inf'), device=q.device)
        index = torch.zeros(q.shape[0], dtype=torch.long, device=q.device)
        for start in range(0, reference.shape[0], int(chunk_size)):
            ref = reference[start:start+int(chunk_size)]
            distances = torch.cdist(q.float(), ref.float(), compute_mode='donot_use_mm_for_euclid_dist')
            value, where = distances.min(-1)
            improved = value < best
            best, index = torch.minimum(best, value), torch.where(improved, where+start, index)
        results.append(index)
    return torch.cat(results)


def lovasz_probabilities(probabilities, labels):
    """Lovasz-Softmax on present occupied classes, already normalized probabilities."""
    if probabilities.shape[0] == 0:
        return probabilities.sum() * 0
    values = []
    for class_id in range(probabilities.shape[-1]):
        foreground = (labels == class_id).to(probabilities.dtype)
        if not bool(foreground.any()):
            continue
        errors = (foreground-probabilities[:, class_id]).abs()
        errors, permutation = torch.sort(errors, descending=True)
        sorted_fg = foreground[permutation]
        total = sorted_fg.sum()
        intersection = total - sorted_fg.cumsum(0)
        union = total + (1-sorted_fg).cumsum(0)
        gradient = 1-intersection/union.clamp_min(1e-12)
        if gradient.numel() > 1:
            gradient = torch.cat((gradient[:1], gradient[1:]-gradient[:-1]))
        values.append(torch.dot(errors, gradient))
    return torch.stack(values).mean() if values else probabilities.sum()*0


def occupancy_predictions(rendered, grid_shape, empty_label=10, score_topk=76800, padding=True):
    """Official top-k occupied voxels, then optional 3x3x3 binary closing."""
    b, voxels = rendered['occupancy'].shape
    if math.prod(grid_shape) != voxels:
        raise ValueError('Rendered voxel count does not match grid_shape')
    if not 0 <= int(score_topk) <= voxels:
        raise ValueError('score_topk must be between zero and the voxel count')
    semantic = rendered['semantics'].argmax(-1)
    labels = torch.full_like(semantic, int(empty_label))
    indices = rendered['occupancy'].topk(int(score_topk), dim=-1).indices
    labels.scatter_(1, indices, semantic.gather(1, indices))
    labels = labels.reshape(b, *grid_shape)
    semantic = semantic.reshape_as(labels)
    if padding:
        occupied = (labels != empty_label).float().unsqueeze(1)
        dilated = F.max_pool3d(occupied, 3, stride=1, padding=1)
        closed = (-F.max_pool3d(-dilated, 3, stride=1, padding=1) > .5).squeeze(1)
        new = closed & (labels == empty_label)
        labels = torch.where(new, semantic, labels)
    return labels


class GaussianSeedLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        _, _, self.grid = _configuration(config)
        self.classes = int(config.get('num_classes', 10))
        self.empty = int(config.get('empty_label', self.classes))
        if self.empty != self.classes:
            raise ValueError('empty_label must follow the occupied class IDs')
        weights = torch.as_tensor(config.get('class_weights', [1.]*self.classes), dtype=torch.float32)
        if weights.shape != (self.classes,) or not bool((weights > 0).all()):
            raise ValueError('class_weights must contain a positive weight per NAVSIM class')
        self.register_buffer('class_weights', weights / weights.sum() * self.classes)
        self.refines = list(config.get('refines', [2, 4, 8, 18, 36]))
        self.rare_classes = list(config.get('rare_classes', []))
        if any(c < 0 or c >= self.classes for c in self.rare_classes):
            raise ValueError('rare_classes must use NAVSIM occupied class IDs')

    def position_loss(self, prediction, gt_points, gt_masks, gt_labels):
        if prediction.ndim == 4:
            prediction = prediction.flatten(1, 2)
        gt_sum, pred_sum = prediction.sum()*0, prediction.sum()*0
        gt_count = pred_count = 0
        beta = float(self.config.get('position_beta', .2))
        backend = self.config.get('nearest_backend', 'auto')
        chunk = int(self.config.get('nearest_chunk_size', 1024))
        for pred, gt, visible, labels in zip(prediction, gt_points, gt_masks, gt_labels):
            if gt.shape[0] == 0 or pred.shape[0] == 0:
                continue
            gt_index = nearest_indices(pred, gt, backend, chunk)
            pred_index = nearest_indices(gt, pred, backend, chunk)
            matched = pred[gt_index]
            with torch.no_grad():
                weight = torch.ones(gt.shape[0], dtype=pred.dtype, device=pred.device)
                distant = ((gt-matched).norm(dim=-1) > float(self.config.get('empty_dist_thr', .2))) & visible
                weight[distant] = float(self.config.get('empty_weights', 5.))
                for class_id in self.rare_classes:
                    rare = (labels == class_id) & visible
                    weight[rare] = weight[rare].clamp_min(float(self.config.get('rare_weights', 10.)))
            gt_sum = gt_sum + (F.smooth_l1_loss(matched, gt, reduction='none', beta=beta)*weight[:, None]).sum()
            pred_sum = pred_sum + F.smooth_l1_loss(pred, gt[pred_index], reduction='sum', beta=beta)
            gt_count += gt.shape[0]
            pred_count += pred.shape[0]
        return float(self.config.get('position_weight', .5)) * (
            gt_sum/max(gt_count, 1) + pred_sum/max(pred_count, 1))

    def forward(self, outputs, target, camera_mask, renderer, *, final_only=False):
        if target.ndim != 4 or tuple(target.shape[1:]) != self.grid:
            raise ValueError('Target must be [B,H,W,D] matching grid_shape')
        if not bool((((target >= 0) & (target <= self.empty)) | (target == 255)).all()):
            raise ValueError('Target contains unknown semantic IDs')
        if camera_mask is None:
            camera_mask = torch.ones_like(target, dtype=torch.bool)
        if camera_mask.shape != target.shape:
            raise ValueError('Camera mask and target shapes differ')
        camera_mask = camera_mask.bool()
        centers = voxel_centers(self.config, target.device, target.shape[0])
        flat_target, flat_mask = target.flatten(1).long(), camera_mask.flatten(1)
        valid = flat_target != 255
        nonempty = (flat_target != self.empty) & valid
        semantic_mask = nonempty & flat_mask
        gt_points = [centers[b][nonempty[b]] for b in range(target.shape[0])]
        gt_masks = [flat_mask[b][nonempty[b]] for b in range(target.shape[0])]
        gt_labels = [flat_target[b][nonempty[b]] for b in range(target.shape[0])]
        layers = outputs['layers']
        if not layers:
            raise ValueError('Model must return at least one Gaussian layer')
        terms, final_render = {}, None
        indices = [len(layers)-1] if final_only else list(range(len(layers)))
        for i in indices:
            layer = layers[i]
            prefix = '' if i == len(layers)-1 else f'd{i}.'
            rendered = renderer(layer, centers)
            probability = rendered['semantics'][semantic_mask]
            labels = flat_target[semantic_mask]
            if labels.numel():
                ce = F.nll_loss(probability.clamp(1e-6, 1-1e-6).log(), labels,
                                weight=self.class_weights.to(probability))
                lovasz = lovasz_probabilities(probability, labels)
            else:
                ce = rendered['semantics'].sum()*0
                lovasz = ce
            terms[prefix+'loss_nll'] = float(self.config.get('nll_weight', 10.))*ce
            terms[prefix+'loss_lovasz'] = float(self.config.get('lovasz_weight', 1.))*lovasz
            occ = rendered['occupancy'].clamp(1e-7, 1-1e-7)
            terms[prefix+'loss_binary'] = (F.binary_cross_entropy(occ[valid], nonempty[valid].to(occ))
                                                if bool(valid.any()) else occ.sum()*0)
            terms[prefix+'loss_position'] = self.position_loss(
                layer.get('points', layer['means']), gt_points, gt_masks, gt_labels)
            if i == len(layers)-1:
                final_render = rendered
        if not final_only and outputs.get('initial_points') is not None:
            terms['init_loss_position'] = self.position_loss(outputs['initial_points'], gt_points, gt_masks, gt_labels)
        scale_regs, entropy_regs = [], []
        for i in indices:
            layer = layers[i]
            r = int(layer.get('refines', self.refines[i]))
            b, g, _ = layer['scales'].shape
            if g % r:
                raise ValueError('Gaussian count is not divisible by refines')
            scales = layer['scales'].reshape(b, g//r, r, 3)
            opacities = layer['opacities'].reshape(b, g//r, r)
            variance = scales.norm(dim=-1).var(dim=-1, unbiased=False)
            scale_regs.append(F.relu(variance-float(self.config.get('scale_reg_tau', 0.))**2).mean())
            importance = opacities/(opacities.sum(-1, keepdim=True).clamp_min(1e-8)+1e-8)
            entropy = -(importance*(importance+1e-8).log()).sum(-1)
            minimum = float(self.config.get('entropy_min_ratio', .5))*math.log(r)
            entropy_regs.append(F.relu(minimum-entropy).mean())
        terms['loss_scale_reg'] = float(self.config.get('scale_reg_weight', .001))*torch.stack(scale_regs).mean()
        terms['loss_entropy_reg'] = float(self.config.get('entropy_reg_weight', .01))*torch.stack(entropy_regs).mean()
        total = torch.stack(tuple(terms.values())).sum()
        return total, terms, final_render
