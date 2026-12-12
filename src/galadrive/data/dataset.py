"""Raw multi-view frame and temporal-window datasets."""
from __future__ import annotations

import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .cameras import frame_camera_inputs
from .conditioning import causal_features, encode_conditioning, load_conditioning_stats, pose_from_frame, relative_poses
from .occupancy import load_occupancy


def load_log(path):
    with Path(path).open('rb') as stream:
        frames = pickle.load(stream)
    if isinstance(frames, dict):
        frames = frames['frames']
    if not isinstance(frames, (list, tuple)) or not frames:
        raise ValueError(f'Expected a nonempty trusted NAVSIM log: {path}')
    times = [int(frame['timestamp']) for frame in frames]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError(f'Log timestamps are not strictly ordered: {path}')
    tokens = [str(frame['token']) for frame in frames]
    if len(set(tokens)) != len(tokens):
        raise ValueError(f'Duplicate frame token: {path}')
    return frames


def read_index(path):
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if not rows:
        raise ValueError(f'Empty index: {path}')
    identities = {(row['log_name'], row['token']) for row in rows}
    if len(identities) != len(rows):
        raise ValueError(f'Duplicate frame identity: {path}')
    return rows


class RawFrameDataset(Dataset):
    def __init__(self, index_path, logs_root, sensor_root, preprocessing,
                 occupancy_root=None, require_occupancy=False,
                 augment_photometric=False, augmentation_seed=1701, include_camera_mask=True):
        self.records = read_index(index_path)
        self.logs_root, self.sensor_root = Path(logs_root), Path(sensor_root)
        self.occupancy_root = Path(occupancy_root) if occupancy_root is not None else None
        self.preprocessing = dict(preprocessing)
        self.require_occupancy = bool(require_occupancy)
        self.include_camera_mask = bool(include_camera_mask)
        self.augment_photometric = bool(augment_photometric)
        self.augmentation_seed, self.epoch = int(augmentation_seed), 0
        if self.augmentation_seed < 0:
            raise ValueError('augmentation_seed must be nonnegative')
        self._log = lru_cache(maxsize=2)(load_log)

    def __getstate__(self):
        result = self.__dict__.copy()
        result.pop('_log', None)
        return result

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._log = lru_cache(maxsize=2)(load_log)

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        """Set before creating workers so a resumed sample keeps its augmentation."""
        self.epoch = int(epoch)
        if self.epoch < 0:
            raise ValueError('epoch must be nonnegative')

    def _resolve(self, row):
        frames = self._log(str(self.logs_root / (row['log_name'] + '.pkl')))
        index = int(row['frame_index'])
        frame = frames[index]
        if str(frame['token']) != row['token'] or int(frame['timestamp']) != row['timestamp']:
            raise ValueError('Raw log no longer matches its prepared index')
        return frames, index

    def _inputs(self, frame, *, sample_index=None):
        rng = None
        if self.augment_photometric:
            if sample_index is None:
                raise ValueError('Photometric augmentation requires a stable sample index')
            seed = np.random.SeedSequence([self.augmentation_seed, self.epoch, int(sample_index)])
            rng = np.random.RandomState(seed.generate_state(1)[0])
        return frame_camera_inputs(frame, self.sensor_root, self.preprocessing, photometric_rng=rng)

    def __getitem__(self, index):
        row = self.records[index]
        frames, anchor = self._resolve(row)
        result = self._inputs(frames[anchor], sample_index=index)
        result.update(token=row['token'], log_name=row['log_name'])
        if self.require_occupancy:
            path = Path(row['occupancy_path'])
            if not path.is_absolute():
                if self.occupancy_root is None:
                    raise ValueError('Relative occupancy paths require occupancy_root')
                path = self.occupancy_root / path
            labels, mask = load_occupancy(path, include_camera_mask=self.include_camera_mask)
            result['occ_label'] = torch.from_numpy(labels.astype(np.int64))
            if mask is not None:
                result['occ_cam_mask'] = torch.from_numpy(mask)
        return result


class RawWindowDataset(RawFrameDataset):
    def __init__(self, *args, conditioning_stats, available_history_frames=4, **kwargs):
        super().__init__(*args, **kwargs)
        if self.require_occupancy:
            raise ValueError('World/action training needs image targets, not voxel labels')
        if self.augment_photometric:
            raise ValueError('Frozen representation targets require deterministic pixel preprocessing')
        self.conditioning_stats = load_conditioning_stats(conditioning_stats)
        self.available_history_frames = int(available_history_frames)
        if self.available_history_frames != int(self.conditioning_stats.get('available_history_frames', 4)):
            raise ValueError('History availability differs from conditioning statistics')
        self.shard_ranges = [range(len(self))]

    def _window(self, index):
        row = self.records[index]
        frames, anchor = self._resolve(row)
        selected = frames[anchor:anchor + 9]
        if len(selected) != 9 or [str(x['token']) for x in selected[1:]] != row['future_tokens']:
            raise ValueError('Incomplete or changed eight-frame target window')
        times = np.asarray([int(frame['timestamp']) for frame in selected])
        if np.any(np.abs(np.diff(times) - 500000) > 100000):
            raise ValueError('Temporal window is not a continuous 2 Hz sequence')
        return row, frames, anchor, selected

    def targets(self, index):
        row, frames, anchor, selected = self._window(index)
        history = frames[max(0, anchor + 1 - self.available_history_frames):anchor + 1]
        history_times = [int(frame['timestamp']) for frame in history]
        history_poses = np.stack([pose_from_frame(frame) for frame in history])
        values, valid = causal_features(history_times, history_poses, len(history) - 1)
        state, command = encode_conditioning(history_times, history_poses, len(history) - 1,
                                             frames[anchor].get('driving_command'), self.conditioning_stats)
        future = relative_poses(pose_from_frame(selected[0]),
                                np.stack([pose_from_frame(frame) for frame in selected[1:]]))
        return dict(ego_state=torch.from_numpy(state), command=torch.tensor(command, dtype=torch.long),
                    raw_ego_values=torch.from_numpy(values), raw_ego_valid=torch.from_numpy(valid),
                    future_trajectory=torch.from_numpy(future.astype(np.float32)),
                    valid_mask=torch.ones(8, dtype=torch.bool), token=row['token'], log_name=row['log_name'])

    def __getitem__(self, index):
        _, _, _, selected = self._window(index)
        inputs = [self._inputs(frame) for frame in selected]
        result = {key: torch.stack([item[key] for item in inputs]) for key in inputs[0]}
        result.update(self.targets(index))
        return result
