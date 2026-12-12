"""Causal ego features and navigation vocabulary shared by training and evaluation."""
from __future__ import annotations

import bisect
import json
import math
from pathlib import Path

import numpy as np

def wrap_angle(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def relative_poses(current, poses):
    poses = np.asarray(poses, dtype=np.float64)
    d = poses[..., :2] - current[:2]
    c, s = np.cos(current[2]), np.sin(current[2])
    return np.stack(
        (
            c * d[..., 0] + s * d[..., 1],
            -s * d[..., 0] + c * d[..., 1],
            wrap_angle(poses[..., 2] - current[2]),
        ),
        -1,
    )


def pose_from_frame(frame):
    translation = np.asarray(frame["ego2global_translation"], dtype=np.float64)
    q = np.asarray(frame["ego2global_rotation"], dtype=np.float64)
    if (
        translation.size < 2
        or q.shape != (4,)
        or not np.isfinite(translation).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("Invalid ego2global translation/quaternion")
    norm = np.linalg.norm(q)
    if norm < 1e-8:
        raise ValueError("Zero ego quaternion")
    w, x, y, z = q / norm
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([translation[0], translation[1], yaw], dtype=np.float64)


def past_index(times, index, lag_us, tolerance_us):
    target = int(times[index]) - int(lag_us)
    pos = bisect.bisect_left(times, target, 0, index)
    candidates = [j for j in (pos - 1, pos) if 0 <= j < index]
    if not candidates:
        return None
    j = min(candidates, key=lambda k: abs(int(times[k]) - target))
    return j if abs(int(times[j]) - target) <= tolerance_us else None


def causal_features(
    times, poses, index, *, history_points=4, delta_us=500000, tolerance_us=100000
):
    """5 motion fields + [relative x,y,yaw,actual dt] for each past point.

    Velocity/acceleration are backward pose differences, not CAN measurements.
    The boolean validity mask is per scalar. Invalid values are exactly zero.
    """
    value = np.zeros(5 + history_points * 4, dtype=np.float32)
    valid = np.zeros(value.shape, dtype=bool)
    now = poses[index]
    p = past_index(times, index, delta_us, tolerance_us)
    if p is not None:
        dt = (int(times[index]) - int(times[p])) * 1e-6
        c, s = np.cos(now[2]), np.sin(now[2])
        vg = (now[:2] - poses[p, :2]) / dt
        value[:2] = (c * vg[0] + s * vg[1], -s * vg[0] + c * vg[1])
        value[4] = wrap_angle(now[2] - poses[p, 2]) / dt
        valid[[0, 1, 4]] = True
        pp = past_index(times, p, delta_us, tolerance_us)
        if pp is not None:
            prev_dt = (int(times[p]) - int(times[pp])) * 1e-6
            pv = (poses[p, :2] - poses[pp, :2]) / prev_dt
            ag = (vg - pv) / (0.5 * (dt + prev_dt))
            value[2:4] = (c * ag[0] + s * ag[1], -s * ag[0] + c * ag[1])
            valid[2:4] = True
    # Chronological order [-2,-1.5,-1,-0.5] seconds for the default setup.
    for k, lag in enumerate(range(history_points, 0, -1)):
        p = past_index(times, index, lag * delta_us, tolerance_us)
        if p is not None:
            start = 5 + 4 * k
            value[start : start + 3] = relative_poses(now, poses[p])
            value[start + 3] = (int(times[p]) - int(times[index])) * 1e-6
            valid[start : start + 4] = True
    return value, valid


def command_key(frame, field):
    """Preserve raw categorical identity. Never invent left/right enum names."""
    if not field or field not in frame or frame[field] is None:
        return None
    raw = frame[field]
    if hasattr(raw, "name"):
        raw = str(raw.name)
    elif isinstance(raw, np.ndarray):
        raw = raw.tolist()
    elif isinstance(raw, np.generic):
        raw = raw.item()
    if isinstance(raw, (list, tuple)):
        a = np.asarray(raw)
        if a.ndim != 1 or not 1 <= a.size <= 32 or not np.isfinite(a).all():
            raise ValueError(f"{field} is not a finite categorical/one-hot vector")
        # Continuous vectors are not treated as commands.
        if a.size > 1 and (not np.isin(a, [0, 1]).all() or a.sum() != 1):
            raise ValueError(
                f"{field} vector must be one-hot; specify the correct field or 'none'"
            )
        raw = a.tolist()
    elif not isinstance(raw, (str, int, bool)):
        raise ValueError(f"Unsupported command type {type(raw).__name__} in {field}")
    return json.dumps(raw, ensure_ascii=False, sort_keys=True, allow_nan=False)



def load_conditioning_stats(value):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    mean = np.asarray(value['feature_mean'], dtype=np.float32)
    std = np.asarray(value['feature_std'], dtype=np.float32)
    if mean.shape != (21,) or std.shape != (21,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or not (std > 0).all():
        raise ValueError('Conditioning statistics require 21 finite means and positive scales')
    return value


def encode_conditioning(times, poses, index, command, statistics):
    statistics = load_conditioning_stats(statistics)
    values, valid = causal_features(times, poses, index)
    mean = np.asarray(statistics['feature_mean'], dtype=np.float32)
    std = np.asarray(statistics['feature_std'], dtype=np.float32)
    normalized = np.where(valid, (values - mean) / std, 0)
    state = np.concatenate([normalized, valid.astype(np.float32)])
    key = command_key({'command': command}, 'command')
    command_id = statistics['command_vocabulary_raw'].get(key, 0)
    if not 0 <= command_id < 5:
        raise ValueError('Navigation vocabulary exceeds five classes')
    return state.astype(np.float32), int(command_id)


class ConditioningStatistics:
    """Train-only masked population moments, matching the archived normalization."""
    def __init__(self):
        self.count = np.zeros(21, dtype=np.int64)
        self.total = np.zeros(21, dtype=np.float64)
        self.square = np.zeros(21, dtype=np.float64)
        self.commands = set()

    def update(self, values, valid, command):
        values = np.asarray(values, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        self.count += valid
        self.total += np.where(valid, values, 0)
        self.square += np.where(valid, values * values, 0)
        key = command_key({'command': command}, 'command')
        if key is not None:
            self.commands.add(key)

    def finalize(self, *, available_history_frames=4):
        if len(self.commands) > 4:
            raise ValueError('Expected at most four observed navigation categories plus unknown')
        count = np.maximum(self.count, 1)
        mean = self.total / count
        variance = np.maximum(self.square / count - mean * mean, 0)
        floors = np.asarray([.1, .1, .1, .1, .01] + [.1, .1, .01, .01] * 4)
        std = np.where(self.count > 0, np.maximum(np.sqrt(variance), floors), 1)
        return {'feature_mean': mean.tolist(), 'feature_std': std.tolist(),
                'feature_valid_train_counts': self.count.tolist(),
                'command_vocabulary_raw': {key: i + 1 for i, key in enumerate(sorted(self.commands))},
                'command_unknown_id': 0, 'ego_input_dim': 42, 'command_classes': 5,
                'history_points': 4, 'available_history_frames': available_history_frames,
                'expected_delta_us': 500000, 'timestamp_tolerance_us': 100000,
                'motion_source': 'causal_backward_pose_differences_not_CAN'}
