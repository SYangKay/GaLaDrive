"""Ten-class occupancy labels and explicit grid conversion."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

OCCUPIED_CLASSES = ('other_ground_static', 'vehicle', 'bicycle', 'pedestrian', 'traffic_cone',
                    'barrier', 'construction_zone_sign', 'generic_object', 'road', 'road_line')
GRID_SHAPE = (200, 200, 16)
EMPTY, IGNORE = 10, 255


def downsample_sparse(occupied):
    """Map r400 indices to r200 with occupied-majority voting and lowest-ID ties."""
    occupied = np.asarray(occupied)
    if occupied.ndim != 2 or occupied.shape[1] != 4 or not np.isfinite(occupied).all():
        raise ValueError('Expected finite sparse occupancy [N,4]')
    if not np.array_equal(occupied, np.round(occupied)):
        raise ValueError('Sparse occupancy must contain integer indices and class IDs')
    occupied = occupied.astype(np.int64)
    if np.any(occupied[:, :3] < 0) or np.any(occupied[:, :3] >= [400, 400, 32]) or np.any(occupied[:, 3] < 0) or np.any(occupied[:, 3] > 9):
        raise ValueError('Sparse r400 occupancy lies outside its grid/taxonomy')
    target = occupied[:, :3] // 2
    keys = np.ravel_multi_index(target.T, GRID_SHAPE)
    counts = np.bincount(keys * 10 + occupied[:, 3], minlength=int(np.prod(GRID_SHAPE)) * 10).reshape(-1, 10)
    dense = np.full(int(np.prod(GRID_SHAPE)), EMPTY, dtype=np.uint8)
    present = counts.sum(-1) > 0
    dense[present] = counts[present].argmax(axis=1)
    return dense.reshape(GRID_SHAPE)


def check_grid_recipe(metadata, path):
    if metadata.get('label_reduction') == 'occupied_majority_highest_label_tie':
        raise ValueError(f'Occupancy labels use a different voting rule: {path}. '
                         'Generate trainval r400 labels in a separate occupancy_root.')


def load_occupancy(path, *, include_camera_mask=True):
    with np.load(Path(path), allow_pickle=False) as data:
        if 'recipe_metadata' in data:
            check_grid_recipe(json.loads(str(data['recipe_metadata'])), path)
        if 'semantics' not in data:
            raise ValueError('Occupancy labels require semantics[200,200,16]')
        labels = data['semantics']
        if include_camera_mask and 'mask_camera' not in data:
            raise ValueError('Camera visibility requires explicit mask_camera')
        mask = data['mask_camera'] if include_camera_mask else None
    if labels.shape != GRID_SHAPE or (mask is not None and mask.shape != GRID_SHAPE):
        raise ValueError('Occupancy grid must be 200x200x16')
    if not np.isin(labels, list(range(11)) + [IGNORE]).all():
        raise ValueError('Invalid occupancy labels')
    if mask is not None:
        if not np.isin(mask, [0, 1]).all():
            raise ValueError('Invalid visibility mask')
        mask = mask.astype(bool, copy=False)
    return labels, mask


def camera_visibility(projection, image_wh, *, chunk_size=65536):
    """Geometric camera-frustum mask, without depth-occlusion reasoning."""
    projection, image_wh = np.asarray(projection), np.asarray(image_wh)
    xyz = np.stack(np.meshgrid(*[np.arange(n) for n in GRID_SHAPE], indexing='ij'), -1).reshape(-1, 3)
    xyz = (xyz + .5) * .5 + np.array([-50, -50, -3])
    mask = np.zeros(len(xyz), dtype=bool)
    for start in range(0, len(xyz), chunk_size):
        points = np.c_[xyz[start:start + chunk_size], np.ones(min(chunk_size, len(xyz) - start))]
        pixels = np.einsum('vij,nj->vni', projection, points)
        depth = pixels[..., 2]
        uv = pixels[..., :2] / np.maximum(depth[..., None], 1e-8)
        visible = (depth > 1e-8) & (uv[..., 0] >= 0) & (uv[..., 1] >= 0)
        visible &= (uv[..., 0] < image_wh[:, None, 0]) & (uv[..., 1] < image_wh[:, None, 1])
        mask[start:start + len(points)] = visible.any(0)
    return mask.reshape(GRID_SHAPE)
