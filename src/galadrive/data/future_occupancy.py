"""Shared raw-image readers and ground-truth occupancy evaluation windows."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .dataset import RawWindowDataset
from .occupancy import load_occupancy


def dataset_kwargs(config, index_name):
    paths = config['paths']
    if not config['indices'].get(index_name):
        raise ValueError(f'Missing data index: {index_name}')
    return dict(index_path=config['indices'][index_name], logs_root=paths['logs_root'],
                sensor_root=paths['sensor_root'], preprocessing=config['preprocessing'],
                occupancy_root=paths.get('occupancy_root'),
                conditioning_stats=paths['conditioning_stats'],
                available_history_frames=config.get('available_history_frames', 4))


class OccupancyEvaluationDataset(RawWindowDataset):
    """Read current images only; future images are never model inputs.

    Ground truth uses the same dense labels as perception training. Every one of
    the eight future targets is required, even though metrics report 1–4 seconds.
    """

    def future_label_paths(self, index):
        row = self.records[index]
        synthetic = (row.get('is_synthetic') or row.get('synthetic_scene_path') or
                     row.get('synthetic_scenario_path') or row.get('scene_source') == 'synthetic')
        if synthetic:
            raise ValueError(f"Synthetic occupancy GT is not provided by the original-log reader: {row['token']}")
        explicit = row.get('future_occupancy_paths')
        if explicit is not None:
            if not isinstance(explicit, list) or len(explicit) != 8:
                raise ValueError('future_occupancy_paths must list all eight future label files')
            paths = [Path(path) for path in explicit]
        else:
            if len(row['future_tokens']) != 8:
                raise ValueError('Occupancy evaluation requires eight future frame tokens')
            paths = [Path(row['log_name']) / (str(token) + '.npz') for token in row['future_tokens']]
        if any(not path.is_absolute() for path in paths) and self.occupancy_root is None:
            raise ValueError('Relative future occupancy paths require occupancy_root')
        paths = [path if path.is_absolute() else self.occupancy_root / path for path in paths]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing future occupancy GT for {row['token']}: {missing}")
        return paths

    def validate_coverage(self, expected_windows=None):
        if expected_windows is not None and len(self) != int(expected_windows):
            raise ValueError(f'Expected {expected_windows} occupancy windows, found {len(self)}')
        labels = set()
        for index in range(len(self)):
            self._window(index)
            labels.update(str(path) for path in self.future_label_paths(index))
        return {'requested_windows': len(self), 'future_frame_targets': 8 * len(self),
                'unique_label_files': len(labels), 'scene_source': 'original_raw_logs',
                'tokens': [{'log_name': row['log_name'], 'token': row['token'],
                            'future_tokens': row['future_tokens']} for row in self.records]}

    def __getitem__(self, index):
        _, _, _, selected = self._window(index)
        result = self._inputs(selected[0])
        result.update(self.targets(index))
        ground_truth = [load_occupancy(path, include_camera_mask=self.include_camera_mask)
                        for path in self.future_label_paths(index)]
        result['future_occupancy_gt'] = torch.from_numpy(np.stack([pair[0] for pair in ground_truth]))
        if self.include_camera_mask:
            result['future_mask_camera'] = torch.from_numpy(np.stack([pair[1] for pair in ground_truth]))
        return result
