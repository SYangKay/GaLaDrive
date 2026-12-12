"""Refine published NuPlan-Occ labels using the original map-rasterization logic."""
from __future__ import annotations

import importlib
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np

GRID_SIZE = np.array([400, 400, 32], dtype=np.int64)
GRID_MAX = GRID_SIZE - 1
ROAD_CHANNELS = [0, 1, 3, 4, 5, 6, 7]
DIVIDER_CHANNEL, BOUNDARY_CHANNEL = 15, 17

@dataclass
class SanitizeStats:
    input_rows: int
    output_rows: int
    oob_rows: int
    dedup_groups: int
    dedup_extra_rows: int


def quat_to_matrix(qvals: Sequence[float]) -> np.ndarray:
    from pyquaternion import Quaternion

    q = Quaternion(*np.asarray(qvals, dtype=np.float64).tolist())
    return q.rotation_matrix


def get_transform_matrix(
    frame: Mapping,
    matrix_key: str,
    translation_key: str,
    rotation_key: str,
) -> np.ndarray:
    if matrix_key in frame and frame[matrix_key] is not None:
        mat = np.asarray(frame[matrix_key], dtype=np.float64)
        if mat.shape == (4, 4):
            return mat.copy()

    if translation_key not in frame or rotation_key not in frame:
        raise KeyError(
            f"Need frame['{matrix_key}'] or both frame['{translation_key}'] "
            f"and frame['{rotation_key}']"
        )

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = quat_to_matrix(frame[rotation_key])
    mat[:3, 3] = np.asarray(frame[translation_key], dtype=np.float64)[:3]
    return mat


def adapt_navsim_frame_for_uniscene(frame: Mapping) -> dict:
    """Create only the fields required by UniSceneV2 BEV mapping."""
    token = str(frame.get("token", ""))
    if not token:
        raise KeyError("Frame token is missing")

    map_name = frame.get("map_location")
    if map_name is None:
        desc = frame.get("description", {}) or {}
        map_name = desc.get("map_version")
    if map_name is None:
        raise KeyError("Frame has neither map_location nor description.map_version")

    # Keep this temporary representation intentionally small. A NAVSIM log can
    # contain camera/path metadata that UniScene's map rasterizer never reads.
    info = {
        "token": token,
        "lidar2ego": get_transform_matrix(
            frame, "lidar2ego", "lidar2ego_translation", "lidar2ego_rotation"
        ),
        "ego2global": get_transform_matrix(
            frame, "ego2global", "ego2global_translation", "ego2global_rotation"
        ),
        "description": {"map_version": map_name},
        # We only consume static HD-map channels plus vector-map line channels.
        # Empty dynamic annotations preserve the same 7 dynamic-channel slots,
        # so vector channels remain 15..17 while avoiding box projection work.
        "anns": {
            "gt_boxes": np.zeros((0, 7), dtype=np.float32),
            "gt_names": [],
            "gt_velocity_3d": np.zeros((0, 3), dtype=np.float32),
        },
    }
    return info


def import_uniscene_dataset(uniscene_root: Path, maps_root: Path):
    bev_dir = (
        uniscene_root
        / "occupancy_generation"
        / "data_preprocess"
        / "nuplan"
        / "bev_preprocess"
    )
    module_path = bev_dir / "nuplan_dataset.py"
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Cannot find {module_path}; --uniscene-root must point to UniSceneV2 v2 repo root"
        )

    sys.path.insert(0, str(bev_dir))
    nd = importlib.import_module("nuplan_dataset")

    from nuplan.database.maps_db.gpkg_mapsdb import GPKGMapsDB as RealGPKGMapsDB

    def _patched_mapsdb(map_version: str, _ignored_author_path: str):
        return RealGPKGMapsDB(map_version, str(maps_root))

    # UniSceneV2 hard-codes the original author's maps path in __init__.
    nd.GPKGMapsDB = _patched_mapsdb
    return nd


def build_log_bev_dataset(
    nd,
    adapted_frames: Sequence[dict],
    dataset_root: Path,
    tmp_dir: Path,
):
    tmp_pkl = tmp_dir / "log_frames.pkl"
    with open(tmp_pkl, "wb") as f:
        pickle.dump({"infos": list(adapted_frames)}, f, protocol=pickle.HIGHEST_PROTOCOL)

    return nd.nuplan_bev_dataset(
        data_path=str(dataset_root),
        return_len=1,
        offset=0,
        imageset=str(tmp_pkl),
        nusc=None,
        occ_dataroot=None,
        quantize_size=(400, 400, 32),
    )


def sanitize_raw_occ(path: Path) -> Tuple[np.ndarray, SanitizeStats]:
    data = np.load(path, allow_pickle=False)
    if "occ" not in data.files:
        raise KeyError(f"{path} has keys {data.files}, expected 'occ'")

    occ = np.asarray(data["occ"], dtype=np.int64).copy()
    if occ.ndim != 2 or occ.shape[1] != 4:
        raise ValueError(f"Expected occ [N,4], got {occ.shape} in {path}")

    labels = occ[:, 3]
    if np.any((labels < 0) | (labels > 7)):
        raise ValueError(f"Unexpected raw labels in {path}: {np.unique(labels)}")

    input_rows = int(len(occ))
    xyz = occ[:, :3]
    oob_mask = np.any((xyz < 0) | (xyz >= GRID_SIZE[None, :]), axis=1)
    oob_rows = int(oob_mask.sum())
    if oob_rows:
        occ[:, :3] = np.clip(xyz, [0, 0, 0], GRID_MAX)

    # Efficient deterministic sparse deduplication after clipping.
    # Flat key is unique for each [x,y,z] in the 400x400x32 grid.
    xyz = occ[:, :3]
    keys = (xyz[:, 0] * GRID_SIZE[1] + xyz[:, 1]) * GRID_SIZE[2] + xyz[:, 2]
    order = np.argsort(keys, kind="stable")
    keys_s = keys[order]
    occ_s = occ[order]

    if len(occ_s) == 0:
        stats = SanitizeStats(input_rows, 0, oob_rows, 0, 0)
        return occ_s, stats

    starts = np.r_[0, np.flatnonzero(keys_s[1:] != keys_s[:-1]) + 1]
    group_counts = np.diff(np.r_[starts, len(occ_s)])
    dedup_groups = int(np.sum(group_counts > 1))
    dedup_extra_rows = int(len(occ_s) - len(starts))

    if dedup_extra_rows == 0:
        result = occ_s
    else:
        labels_s = occ_s[:, 3].astype(np.int64)
        label_bits = np.left_shift(np.int64(1), labels_s)
        group_bits = np.bitwise_or.reduceat(label_bits, starts)
        non_bg_bits = group_bits & np.int64(~1)
        conflicts = (non_bg_bits != 0) & ((non_bg_bits & (non_bg_bits - 1)) != 0)
        if np.any(conflicts):
            bad_group = int(np.flatnonzero(conflicts)[0])
            s = starts[bad_group]
            e = starts[bad_group + 1] if bad_group + 1 < len(starts) else len(occ_s)
            rows = occ_s[s:e]
            raise ValueError(
                "Conflicting non-background labels after boundary clipping at "
                f"xyz={rows[0, :3].tolist()}: labels={np.unique(rows[:, 3]).tolist()}"
            )

        # With at most one distinct non-background class per XYZ, max(label)
        # implements: non-background > background, otherwise preserve the label.
        chosen_labels = np.maximum.reduceat(labels_s, starts)
        unique_xyz = occ_s[starts, :3]
        result = np.column_stack([unique_xyz, chosen_labels]).astype(np.int64, copy=False)

    stats = SanitizeStats(
        input_rows=input_rows,
        output_rows=int(len(result)),
        oob_rows=oob_rows,
        dedup_groups=dedup_groups,
        dedup_extra_rows=dedup_extra_rows,
    )
    return result, stats


def apply_xy_transform(mask: np.ndarray, name: str) -> np.ndarray:
    if name == "official":
        return mask
    if name == "rot90":
        return np.rot90(mask, 1)
    if name == "rot180":
        return np.rot90(mask, 2)
    if name == "rot270":
        return np.rot90(mask, 3)
    if name == "flip-x":
        return np.flip(mask, axis=0)
    if name == "flip-y":
        return np.flip(mask, axis=1)
    if name == "transpose":
        return mask.T
    if name == "anti-transpose":
        return np.flip(np.flip(mask.T, axis=0), axis=1)
    raise ValueError(name)


def dilate_binary(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return mask.astype(bool)
    try:
        import cv2

        kernel = np.ones((k, k), np.uint8)
        return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)
    except ImportError:
        pad = k // 2
        src = np.pad(mask.astype(bool), ((pad, k - 1 - pad), (pad, k - 1 - pad)))
        out = np.zeros_like(mask, dtype=bool)
        for dx in range(k):
            for dy in range(k):
                out |= src[dx : dx + mask.shape[0], dy : dy + mask.shape[1]]
        return out


def make_masks(
    gt_masks_bev: np.ndarray,
    transform: str,
    line_dilate: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bev = np.asarray(gt_masks_bev)
    if bev.ndim != 3 or bev.shape[0] < 18:
        raise ValueError(f"Expected gt_masks_bev [>=18,H,W], got {bev.shape}")
    if bev.shape[1:] != (400, 400):
        raise ValueError(f"Expected BEV 400x400, got {bev.shape}")

    base_road = np.any(bev[ROAD_CHANNELS] > 0, axis=0)
    base_line = (bev[DIVIDER_CHANNEL] > 0) | (bev[BOUNDARY_CHANNEL] > 0)

    road = apply_xy_transform(base_road, transform).astype(bool)
    line = apply_xy_transform(base_line, transform).astype(bool)
    line = dilate_binary(line, line_dilate)
    return road, line, base_road.astype(bool), base_line.astype(bool)


def fuse_10class(
    raw_occ: np.ndarray,
    road: np.ndarray,
    line: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, int]]:
    out = raw_occ.copy()
    bg = out[:, 3] == 0
    x = out[:, 0]
    y = out[:, 1]

    bg_road = bg & road[x, y]
    bg_line = bg & line[x, y]

    out[bg_road, 3] = 8
    out[bg_line, 3] = 9

    stats = {
        "num_raw_voxels": int(len(raw_occ)),
        "raw_background_voxels": int(bg.sum()),
        "background_to_road": int((bg_road & ~bg_line).sum()),
        "background_to_road_line": int(bg_line.sum()),
    }
    return out, stats
