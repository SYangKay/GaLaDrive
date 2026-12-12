# Copyright (c) OpenMMLab. All rights reserved.
# Copyright (c) Phigent Robotics. All rights reserved.
# Adapted from FlashOCC (Apache-2.0), commit
# 449dc7947d6549ccb72a99d6f6d8c02f166ec0dd. Modified: inverse homogeneous
# projection and differentiable, depth-chunked PyTorch sum pooling.
"""Learned depth lifting and sum splatting with FlashOCC's ray/grid conventions."""
from __future__ import annotations

import torch
from torch import nn


def unproject_frustum(projection_matrices, uv, depths):
    """Invert P on [u*d,v*d,d,1], where P maps scene points to image/depth.

    P must include camera intrinsics, extrinsics and image resize/crop. Its
    third output is camera z depth; its final row is [0,0,0,1]. This is the
    homogeneous form of FlashOCC's inverse post-transform, K, R and translation.
    """
    if projection_matrices.shape[-2:] != (4, 4) or projection_matrices.ndim != 4:
        raise ValueError("Expected complete projection matrices [B,V,4,4]")
    if not torch.isfinite(projection_matrices).all():
        raise ValueError("Projection matrices must be finite")
    expected = projection_matrices.new_tensor([0, 0, 0, 1])
    if not torch.allclose(projection_matrices[..., 3, :], expected.expand_as(projection_matrices[..., 3, :])):
        raise ValueError("Projection matrices must have homogeneous final row [0,0,0,1]")
    inverse = torch.linalg.inv(projection_matrices.double()).to(dtype=uv.dtype)
    depth = depths[:, None, None].expand(-1, *uv.shape[:2])
    pixel = uv[None] * depth[..., None]
    rays = torch.cat([pixel, depth[..., None], torch.ones_like(depth[..., None])], dim=-1)
    return torch.einsum("bvij,dhwj->bvdhwi", inverse, rays)[..., :3]


def splat_sum(points, depth_probabilities, features, pc_range, grid_shape):
    """Sum depth-weighted features into a single-height BEV volume.

    Arguments are [B,V,D,H,W,3], [B,V,D,H,W], and [B,V,C,H,W]. The
    returned BEV is [B,C,Y,X]. As in the pinned upstream, integer conversion
    truncates before checking bounds; changing this to floor changes boundary
    points just below the grid minimum.
    """
    batch, views, depth_bins, height, width, _ = points.shape
    channels = features.shape[2]
    nx, ny, _ = grid_shape
    lower = points.new_tensor(pc_range[:3])
    extent = points.new_tensor(pc_range[3:]) - lower
    interval = extent / points.new_tensor([nx, ny, 1])
    indices = ((points - lower) / interval).long()
    valid = ((indices[..., 0] >= 0) & (indices[..., 0] < nx)
             & (indices[..., 1] >= 0) & (indices[..., 1] < ny)
             & (indices[..., 2] == 0))
    batch_ids = torch.arange(batch, device=points.device)[:, None, None, None, None]
    ranks = batch_ids * (nx * ny) + indices[..., 1] * nx + indices[..., 0]
    values = features.permute(0, 1, 3, 4, 2)[:, :, None] * depth_probabilities[..., None]
    output = values.new_zeros(batch * ny * nx, channels)
    output.index_add_(0, ranks[valid], values[valid])
    return output.reshape(batch, ny, nx, channels).permute(0, 3, 1, 2).contiguous()


class LiftSplat(nn.Module):
    """FlashOCC LSSViewTransformer with a single BEV height bin."""

    def __init__(self, in_channels, context_channels, depth_bounds, pc_range,
                 grid_shape, depth_chunk_size=4):
        super().__init__()
        self.register_buffer("depth_values", torch.arange(*depth_bounds, dtype=torch.float32))
        self.depth_net = nn.Conv2d(in_channels, len(self.depth_values) + context_channels, 1)
        self.context_channels = context_channels
        self.pc_range, self.grid_shape = tuple(pc_range), tuple(grid_shape)
        self.depth_chunk_size = depth_chunk_size

    def forward(self, features, projection_matrices, image_hw):
        batch, views, channels, height, width = features.shape
        depth_and_context = self.depth_net(features.reshape(batch * views, channels, height, width))
        depth_logits, context = depth_and_context.split([len(self.depth_values), self.context_channels], 1)
        probabilities = depth_logits.float().softmax(1).reshape(batch, views, -1, height, width)
        context = context.float().reshape(batch, views, self.context_channels, height, width)
        u = torch.linspace(0, image_hw[1] - 1, width, device=features.device, dtype=torch.float32)
        v = torch.linspace(0, image_hw[0] - 1, height, device=features.device, dtype=torch.float32)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        uv = torch.stack([uu, vv], dim=-1)
        result = None
        for start in range(0, len(self.depth_values), self.depth_chunk_size):
            stop = start + self.depth_chunk_size
            points = unproject_frustum(projection_matrices, uv, self.depth_values[start:stop])
            pooled = splat_sum(points, probabilities[:, :, start:stop], context,
                               self.pc_range, self.grid_shape)
            result = pooled if result is None else result + pooled
        return result
