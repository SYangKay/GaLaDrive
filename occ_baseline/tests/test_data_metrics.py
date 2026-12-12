import json
import pickle
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from occ_wam.data import OccupancyEvaluationDataset
from occ_wam.metrics import FutureOccupancyMetrics


class OccupancyMetricsTest(unittest.TestCase):
    def test_evaluator_passes_current_images_and_decodes_all_requested_windows(self):
        evaluate = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                     'scripts/evaluate_occupancy.py'))['evaluate']
        stats = {'feature_mean': [0.] * 21, 'feature_std': [1.] * 21,
                 'command_vocabulary_raw': {}, 'available_history_frames': 4}

        class TinyDataset:
            preprocessing, conditioning_stats, available_history_frames = {}, stats, 4

            def __len__(self):
                return 2

            def validate_coverage(self, expected_windows):
                return {'requested_windows': 2, 'tokens': ['t0', 't1']}

            def __getitem__(self, index):
                return {'images': torch.zeros(8, 3, 1, 1), 'lidar2img': torch.eye(4).repeat(8, 1, 1),
                        'image_wh': torch.ones(8, 2), 'ego_state': torch.zeros(42),
                        'command': torch.tensor(0), 'log_name': 'log', 'token': f't{index}',
                        'future_occupancy_gt': torch.zeros(8, 1, 1, 1, dtype=torch.long),
                        'future_mask_camera': torch.ones(8, 1, 1, 1, dtype=torch.bool)}

        class TinyModel:
            preprocessing, conditioning_stats = {}, stats
            calls = []

            def eval(self):
                return self

            def predict(self, **inputs):
                self.calls.append(inputs)
                return {'future_occupancy': torch.zeros(len(inputs['images']), 8, 1, 1, 1,
                                                         dtype=torch.long)}

        model = TinyModel()
        result = evaluate(model, TinyDataset(), batch_size=2)
        self.assertFalse(result['camera_mask'])
        self.assertEqual(result['evaluated_windows'], 2)
        self.assertEqual(result['horizons']['1']['occupied_miou'], 1)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0]['images'].shape, (2, 8, 3, 1, 1))
        self.assertTrue(model.calls[0]['decode_world'])
        self.assertEqual(model.calls[0]['sample_keys'], ["('log', 't0')", "('log', 't1')"])
        self.assertNotIn('future_occupancy_gt', model.calls[0])

        class GaussianModel(TinyModel):
            def predict(self, **inputs):
                labels = torch.arange(8).expand(len(inputs['images']), 8)
                return {'future_gaussians': {'means': labels[:, :, None, None]}}

        horizons = []
        def render(attributes):
            data = attributes['means']
            self.assertTrue(data.eq(data[0, 0, 0]).all())
            horizons.append(data[0, 0, 0].item())
            return torch.zeros(data.shape[0], 1, 1, 1, dtype=torch.uint8)

        gaussian = evaluate(GaussianModel(), TinyDataset(), batch_size=2, gaussian_decoder=render)
        self.assertEqual(horizons, [1, 3, 5, 7])
        self.assertEqual(gaussian['horizons'], result['horizons'])

    def test_pooled_confusion_retains_empty_errors_and_ignores_255(self):
        metric = FutureOccupancyMetrics()
        target = np.tile([0, 0, 10, 255], (1, 8, 1))
        prediction = np.tile([0, 10, 0, 9], (1, 8, 1))
        metric.update(prediction, target)
        result = metric.result()
        self.assertAlmostEqual(result['horizons']['1']['occupied_miou'], 1 / 3)
        self.assertIsNone(result['horizons']['1']['per_class_iou']['road_line'])
        metric.update(np.zeros((1, 8, 4), int), np.zeros((1, 8, 4), int))
        result = metric.result()
        for seconds in ('1', '2', '3', '4'):
            self.assertAlmostEqual(result['horizons'][seconds]['occupied_miou'], 5 / 7)
            self.assertEqual(result['horizons'][seconds]['evaluated_voxels'], 7)
        self.assertEqual(result['evaluated_windows'], 2)

    def test_masks_horizon_indices_and_zero_union_policy(self):
        metric = FutureOccupancyMetrics(use_camera_mask=True)
        target = np.tile([0, 0, 10, 255], (1, 8, 1))
        prediction = np.tile([0, 10, 0, 9], (1, 8, 1))
        prediction[:, ::2] = 7  # Half-second intermediate frames are not reported horizons.
        mask = np.tile([1, 1, 0, 1], (1, 8, 1))
        metric.update(prediction, target, mask)
        self.assertEqual(metric.result()['horizons']['1']['occupied_miou'], .5)
        empty = FutureOccupancyMetrics(use_camera_mask=False)
        empty.update(np.full((1, 8, 2), 10), np.full((1, 8, 2), 10))
        result = empty.result()
        self.assertIsNone(result['horizons']['4']['occupied_miou'])
        self.assertEqual(result['horizons']['4']['per_class_iou']['empty'], 1)
        json.dumps(result, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'visibility mask'):
            metric.update(prediction, target)
        with self.assertRaisesRegex(ValueError, 'invalid semantic class'):
            empty.update(np.full((1, 8, 2), 11), np.full((1, 8, 2), 10))


class RawOccupancyWindowTest(unittest.TestCase):
    def make_dataset(self, root):
        frames = [{'token': f't{i}', 'timestamp': i * 500000,
                   'ego2global_translation': [float(i), 0, 0],
                   'ego2global_rotation': [1, 0, 0, 0],
                   'driving_command': [1, 0, 0, 0]} for i in range(12)]
        with (root / 'log.pkl').open('wb') as stream:
            pickle.dump(frames, stream)
        row = {'log_name': 'log', 'token': 't3', 'timestamp': 1500000,
               'frame_index': 3, 'future_tokens': [f't{i}' for i in range(4, 12)]}
        (root / 'index.jsonl').write_text(json.dumps(row) + '\n')
        stats = {'feature_mean': [0.] * 21, 'feature_std': [1.] * 21,
                 'command_vocabulary_raw': {json.dumps([1, 0, 0, 0]): 1},
                 'available_history_frames': 4}
        (root / 'labels/log').mkdir(parents=True)
        for i in range(4, 12):
            np.savez_compressed(root / 'labels/log' / f't{i}.npz',
                                semantics=np.full((200, 200, 16), i % 11, np.uint8),
                                mask_camera=np.ones((200, 200, 16), bool))
        return OccupancyEvaluationDataset(root / 'index.jsonl', root, root, {},
                    occupancy_root=root / 'labels', conditioning_stats=stats)

    def test_current_images_only_and_exact_future_gt_coverage(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = self.make_dataset(root)
            coverage = dataset.validate_coverage(expected_windows=1)
            self.assertEqual(coverage['future_frame_targets'], 8)
            self.assertEqual(coverage['unique_label_files'], 8)
            inputs = {'images': torch.zeros(8, 3, 2, 2), 'lidar2img': torch.eye(4).repeat(8, 1, 1),
                      'image_wh': torch.full((8, 2), 2.)}
            with patch.object(dataset, '_inputs', return_value=inputs) as load_images:
                sample = dataset[0]
            load_images.assert_called_once()
            self.assertEqual(load_images.call_args.args[0]['token'], 't3')
            self.assertEqual(sample['images'].shape, (8, 3, 2, 2))
            self.assertEqual(sample['future_occupancy_gt'].shape, (8, 200, 200, 16))
            self.assertEqual(sample['future_occupancy_gt'][0, 0, 0, 0].item(), 4)
            self.assertEqual(sample['future_occupancy_gt'][-1, 0, 0, 0].item(), 0)
            dataset.include_camera_mask = False
            np.savez_compressed(root / 'labels/log/t4.npz', semantics=np.full((200, 200, 16), 255, np.uint8))
            with patch.object(dataset, '_inputs', return_value=inputs):
                sample = dataset[0]
            self.assertNotIn('future_mask_camera', sample)
            self.assertEqual(sample['future_occupancy_gt'][0, 0, 0, 0].item(), 255)
            with self.assertRaisesRegex(ValueError, 'Expected 2'):
                dataset.validate_coverage(expected_windows=2)
            (root / 'labels/log/t4.npz').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'Missing future occupancy GT'):
                dataset.validate_coverage()

    def test_synthetic_windows_never_reuse_original_gt(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = self.make_dataset(Path(directory))
            dataset.records[0]['is_synthetic'] = True
            with self.assertRaisesRegex(ValueError, 'Synthetic occupancy GT'):
                dataset.validate_coverage()


if __name__ == '__main__':
    unittest.main()
