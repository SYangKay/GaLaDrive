"""Pinned GaussianSeed probability splatting with explicit per-sample batching.

CUDA math follows GUSD commit 0a5ab9e59208a09fbd986c28a86b84b138c85f21.
The native kernel accepts one scene. GaussianRenderer loops over scenes while
retaining each autograd graph; it never merges coordinates across batch items.
"""
from __future__ import annotations

import math
import torch
from torch import nn

from .build_renderer import load_extension


def prepare_render_inputs(attributes, config):
    """Project only out-of-grid centers for rendering; leave AE outputs intact."""
    keys = ("means", "scales", "rotations", "opacities", "semantics")
    values = {name: attributes[name].float() for name in keys}
    if any(not torch.isfinite(value).all() for value in values.values()):
        raise ValueError("Nonfinite Gaussian attributes")
    means = values["means"]
    bounds = means.new_tensor(config.get("pc_range", [-50., -50., -3., 50., 50., 5.]))
    extent = bounds[3:] - bounds[:3]
    outside = (means < bounds[:3]) | (means >= bounds[3:])
    projected = means.clamp(min=bounds[:3] + extent * 1e-5,
                            max=bounds[:3] + extent * (1 - 1e-5))
    means = torch.where(outside, projected, means)
    radii = values["scales"] * config.get("scale_multiplier", 3.) / config.get("grid_size", .5)
    if not (values["scales"] > 0).all() or not (radii < 2147483000).all():
        raise ValueError("Invalid Gaussian scale for the native CUDA renderer")
    return dict(means=means.contiguous(), scales=values["scales"].contiguous(),
                quaternions=values["rotations"].contiguous(),
                opacities=values["opacities"].squeeze(-1).contiguous(),
                semantics=values["semantics"].contiguous())


def joint_prediction(rendered, grid=(200, 200, 16)):
    """Argmax over ten occupied probabilities and the empty probability."""
    occupancy = rendered["occupancy"].float()
    semantics = rendered["semantics"].float()
    if semantics.shape != occupancy.shape + (10,):
        raise ValueError("Expected ten conditional occupied-class probabilities")
    if not torch.isfinite(occupancy).all() or not torch.isfinite(semantics).all():
        raise ValueError("Nonfinite rendered probabilities")
    best, labels = semantics.max(-1)
    labels = torch.where(occupancy * best >= 1 - occupancy, labels, torch.full_like(labels, 10))
    return labels.reshape(-1, *grid)


def rotation_matrix(quaternion):
    norm = torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True)
    identity = torch.zeros_like(quaternion)
    identity[..., 0] = 1
    q = torch.where(norm > 1e-12, quaternion / norm.clamp_min(1e-12), identity)
    w, x, y, z = q.unbind(-1)
    values = (1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
              2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
              2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))
    return torch.stack(values, -1).reshape(*q.shape[:-1], 3, 3)


def inverse_covariance(scales, quaternions):
    # A .float() cast alone does not stop autocast from downcasting matmul.
    with torch.autocast(device_type=scales.device.type, enabled=False):
        scales = scales.float()
        rotation = rotation_matrix(quaternions.float())
        # Preserve upstream detached variance jitter, including its units/convention.
        jitter = (scales.detach().amax(-1, keepdim=True) * .01).clamp_min(.001)
        variance = scales.square() + jitter
        return (rotation * variance.reciprocal().unsqueeze(-2)) @ rotation.transpose(-1, -2)


def _configuration(config):
    pc_range = config.get('pc_range', [-50., -50., -3., 50., 50., 5.])
    grid_size = float(config.get('grid_size', .5))
    grid_shape = tuple(int(v) for v in config.get('grid_shape', [200, 200, 16]))
    if len(grid_shape) != 3 or len(pc_range) != 6:
        raise ValueError('Renderer requires a three-dimensional grid and six pc_range bounds')
    if any(v <= 0 for v in grid_shape) or grid_size <= 0:
        raise ValueError('Renderer grid must have positive dimensions')
    expected = [(pc_range[i+3] - pc_range[i]) / grid_size for i in range(3)]
    if any(abs(a-b) > 1e-5 for a, b in zip(expected, grid_shape)):
        raise ValueError('pc_range, grid_shape and isotropic grid_size are inconsistent')
    return pc_range, grid_size, grid_shape


class _LocalAggregate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, extension, pts, indices, means, mean_indices, opacities,
                semantics, radii, inverse, grid, tile):
        result = extension.local_aggregate(pts, indices, means, mean_indices,
                                           opacities, semantics, radii, inverse,
                                           *grid, tile)
        count, sem, occ, density, probability, geom, bins, image = result
        ctx.extension, ctx.grid, ctx.tile, ctx.count = extension, grid, tile, count
        ctx.save_for_backward(geom, bins, image, means, pts, indices, mean_indices,
                              radii, inverse, opacities, semantics, sem, occ,
                              density, probability)
        return sem, occ, density

    @staticmethod
    def backward(ctx, sem_grad, occ_grad, density_grad):
        (geom, bins, image, means, pts, indices, mean_indices, radii, inverse,
         opacities, semantics, sem, occ, density, probability) = ctx.saved_tensors
        sem_grad = torch.zeros_like(sem) if sem_grad is None else sem_grad.contiguous()
        occ_grad = torch.zeros_like(occ) if occ_grad is None else occ_grad.contiguous()
        density_grad = torch.zeros_like(density) if density_grad is None else density_grad.contiguous()
        with torch.cuda.device(means.device):
            means_grad, opacity_grad, semantic_grad, inverse_grad = ctx.extension.local_aggregate_backward(
                geom, bins, image, *ctx.grid, ctx.count, means, pts, indices,
                mean_indices, radii, inverse, opacities, semantics, sem, occ,
                density, probability, sem_grad, occ_grad, density_grad, ctx.tile)
        return (None, None, None, means_grad, None, opacity_grad,
                semantic_grad, None, inverse_grad, None, None)


class GaussianRenderer(nn.Module):
    """Production CUDA renderer. Building is a separate explicit command."""
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        pc_range, self.grid_size, self.grid = _configuration(config)
        self.num_classes = int(config.get('num_classes', 10))
        if self.num_classes != 10:
            raise ValueError('CUDA extension is compiled for exactly 10 semantic classes')
        self.tile = int(config.get('tile_size', 4))
        if self.tile not in (2, 4, 8):
            raise ValueError('tile_size must be 2, 4 or 8')
        self.scale_multiplier = float(config.get('scale_multiplier', 3.))
        self.register_buffer('pc_min', torch.tensor(pc_range[:3], dtype=torch.float32))
        self._extension = None

    def forward(self, layer, points):
        _validate_inputs(layer, points, self.num_classes)
        if not points.is_cuda:
            raise RuntimeError('Production GaussianRenderer requires CUDA; use TorchReferenceRenderer only for tiny tests')
        if self._extension is None:
            self._extension = load_extension(self.config.get('renderer_build_dir'))
        means = layer['means'].float()
        scales = layer['scales'].float()
        inverse = inverse_covariance(scales, layer['quaternions'])
        opacities, semantics = layer['opacities'].float(), layer['semantics'].float()
        pc_min = self.pc_min.to(points.device)
        results = []
        for b in range(points.shape[0]):
            pts = points[b].float().contiguous()
            m = means[b].contiguous()
            inverse_flat = inverse[b].flatten(1)[:, [0, 4, 8, 1, 5, 2]].contiguous()
            if pts.shape[0] == 0 or m.shape[0] == 0:
                results.append(_empty_result(pts, m, opacities[b], semantics[b], inverse[b]))
                continue
            indices = ((pts - pc_min) / self.grid_size).to(torch.int32).contiguous()
            mean_indices = ((m.detach() - pc_min) / self.grid_size).to(torch.int32).contiguous()
            grid = indices.new_tensor(self.grid)
            # Check floating boundaries too: integer truncation masks small negative values.
            upper = pc_min + grid * self.grid_size
            if not bool(((pts >= pc_min) & (pts < upper)).all()):
                raise ValueError('Voxel centers lie outside renderer pc_range')
            if not bool(((m >= pc_min) & (m < upper)).all()):
                raise ValueError('Gaussian means lie outside renderer pc_range')
            radii = torch.ceil(scales[b].detach() * self.scale_multiplier / self.grid_size)
            radii = radii.to(torch.int32).clamp_min(1).contiguous()
            with torch.cuda.device(pts.device):
                results.append(_LocalAggregate.apply(
                    self._extension, pts, indices, m, mean_indices,
                    opacities[b].contiguous(), semantics[b].contiguous(),
                    radii, inverse_flat, self.grid, self.tile))
        return {key: torch.stack([r[i] for r in results])
                for i, key in enumerate(('semantics', 'occupancy', 'density'))}


def _validate_inputs(layer, points, classes):
    if points.ndim != 3 or points.shape[-1] != 3 or points.requires_grad:
        raise ValueError('points must be non-differentiable [B,V,3] voxel centers')
    b = points.shape[0]
    means = layer['means']
    if means.ndim != 3 or means.shape[0] != b or means.shape[-1] != 3 or b == 0:
        raise ValueError('means must be [B,G,3] with nonempty batch')
    g = means.shape[1]
    shapes = dict(scales=(b, g, 3), quaternions=(b, g, 4),
                  opacities=(b, g), semantics=(b, g, classes))
    for key, shape in shapes.items():
        if tuple(layer[key].shape) != shape or layer[key].device != points.device:
            raise ValueError('Invalid renderer shape or device: ' + key)
    if means.device != points.device:
        raise ValueError('Gaussian means and voxel centers must share a device')
    for name, tensor in [('points', points), ('means', means)]+[(key, layer[key]) for key in shapes]:
        if not torch.is_floating_point(tensor) or not bool(torch.isfinite(tensor).all()):
            raise ValueError('Renderer requires finite floating-point input: ' + name)
    if not bool((layer['scales'] > 0).all()):
        raise ValueError('Gaussian scales must be positive')
    if not bool(((layer['opacities'] >= 0) & (layer['opacities'] <= 1)).all()):
        raise ValueError('Gaussian opacities must be probabilities')
    if not bool((layer['semantics'] >= 0).all()):
        raise ValueError('Gaussian semantics must be nonnegative probabilities')


def _empty_result(points, means, opacities, semantics, inverse):
    link = (means.sum() + opacities.sum() + semantics.sum() + inverse.sum()) * 0
    probabilities = points.new_zeros((points.shape[0], semantics.shape[-1]))
    if semantics.shape[-1] > 1:
        # Preserve upstream uncovered-voxel fallback exactly (last channel zero).
        probabilities[..., :-1] = 1. / (semantics.shape[-1] - 1)
    return probabilities + link, points.new_zeros(points.shape[0]) + link, points.new_zeros(points.shape[0]) + link


class TorchReferenceRenderer(nn.Module):
    """Slow exact equations for tiny CPU/gradient tests; never an automatic fallback.

    Gaussian contributions use the same integer support bounds as CUDA. Voxel
    chunks bound temporary memory, but complexity remains O(B*V*G).
    """
    def __init__(self, config, chunk_size=256):
        super().__init__()
        self.config = dict(config)
        pc_range, self.grid_size, self.grid = _configuration(config)
        self.num_classes = int(config.get('num_classes', 10))
        self.scale_multiplier = float(config.get('scale_multiplier', 3.))
        self.chunk_size = int(chunk_size)
        self.register_buffer('pc_min', torch.tensor(pc_range[:3], dtype=torch.float32))

    def forward(self, layer, points):
        _validate_inputs(layer, points, self.num_classes)
        means, scales = layer['means'].float(), layer['scales'].float()
        cov = inverse_covariance(scales, layer['quaternions'])
        pc_min = self.pc_min.to(points.device)
        outputs = []
        for b in range(points.shape[0]):
            if means.shape[1] == 0 or points.shape[1] == 0:
                outputs.append(_empty_result(points[b], means[b], layer['opacities'][b], layer['semantics'][b], cov[b]))
                continue
            mi = ((means[b].detach()-pc_min)/self.grid_size).to(torch.int32)
            radii = torch.ceil(scales[b].detach()*self.scale_multiplier/self.grid_size).clamp_min(1).to(torch.int32)
            normalization = (2*math.pi)**(-1.5) * torch.linalg.det(cov[b]).clamp_min(0).sqrt()
            pieces = []
            for pts in points[b].float().split(self.chunk_size):
                pi = ((pts-pc_min)/self.grid_size).to(torch.int32)
                support = ((pi[:, None] >= mi-radii) & (pi[:, None] <= mi+radii)).all(-1)
                delta = means[b][None] - pts[:, None]
                power = torch.exp(-.5*torch.einsum('vgi,gij,vgj->vg', delta, cov[b], delta))
                power = power * support
                weight = power * normalization * layer['opacities'][b]
                total = weight.sum(-1, keepdim=True)
                sem = (weight @ layer['semantics'][b]) / total.clamp_min(1e-9)
                fallback = torch.zeros_like(sem)
                fallback[..., :-1] = 1./max(self.num_classes-1, 1)
                sem = torch.where(total > 1e-9, sem, fallback)
                # Occupancy intentionally excludes opacity, as in official CUDA.
                occ = 1 - torch.prod(1-power, -1)
                pieces.append((sem, occ, power.sum(-1)))
            outputs.append(tuple(torch.cat([p[i] for p in pieces]) for i in range(3)))
        return {key: torch.stack([r[i] for r in outputs])
                for i, key in enumerate(('semantics', 'occupancy', 'density'))}
