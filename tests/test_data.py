import json
import pickle
import runpy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from galadrive.data.dataset import RawFrameDataset, RawWindowDataset
from galadrive.data.cameras import CAMERAS, agent_input_to_model_inputs, camera_projection, preprocess_cameras
from galadrive.data.conditioning import ConditioningStatistics, causal_features, relative_poses
from galadrive.data.map_labels import fuse_10class
from galadrive.data.occupancy import downsample_sparse, load_occupancy
from galadrive.data.photometric import distort_rgb
from galadrive.data.prepare import prepare_labels


class DataContracts(unittest.TestCase):
    def test_prepare_config_resolves_repo_paths_and_preserves_none(self):
        root = Path(__file__).resolve().parents[1]
        load_data_config = runpy.run_path(str(root / 'scripts/prepare_data.py'))['load_data_config']
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text('paths:\n  logs_root: data/logs\n  raw_occ_roots: [data/occ]\n'
                            '  navtrain_filter: null\nindices:\n  train_frames: data/index.jsonl\n')
            config = load_data_config(path)
            self.assertEqual(config['paths']['logs_root'], str(root / 'data/logs'))
            self.assertEqual(config['paths']['raw_occ_roots'], [str(root / 'data/occ')])
            self.assertIsNone(config['paths']['navtrain_filter'])
            self.assertEqual(config['indices']['train_frames'], str(root / 'data/index.jsonl'))

    def test_prepare_trainval_r400_and_preserve_precomputed_dense(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'raw').mkdir()
            (root / 'split.json').write_text(json.dumps({'train_logs': ['train'], 'val_logs': ['val']}))
            config = {'paths': {'logs_root': root, 'split_json': root / 'split.json',
                      'occupancy_root': root / 'dense', 'raw_occ_roots': [root / 'raw'],
                      'uniscene_root': root, 'dataset_root': root, 'maps_root': root}}
            for name in ('train', 'val'):
                frame = {'token': name, 'map_location': 'us-nv-las-vegas', 'timestamp': 0,
                         'ego2global': np.eye(4), 'lidar2ego': np.eye(4)}
                with (root / (name + '.pkl')).open('wb') as stream:
                    pickle.dump([frame], stream)
            # The bottom source pair ties; the top frame-boundary sample is clipped to index 399.
            sparse = np.array([[0, 0, 0, 2], [1, 0, 1, 1], [400, 399, 31, 3], [8, 8, 2, 0]])
            np.savez(root / 'raw/train.npz', occ=sparse)
            existing = root / 'dense/val/val.npz'
            existing.parent.mkdir(parents=True)
            np.savez_compressed(existing, semantics=np.full((200, 200, 16), 10, np.uint8),
                                mask_camera=np.zeros((200, 200, 16), bool))
            original = existing.read_bytes()
            bev = np.zeros((18, 400, 400), dtype=bool)
            bev[15, 8, 8] = True
            with patch('galadrive.data.map_labels.import_uniscene_dataset') as rasterizer, \
                    patch('galadrive.data.map_labels.build_log_bev_dataset',
                          return_value=[('train', {'gt_masks_bev': bev})]):
                prepare_labels(config)
                prepare_labels(config)
                rasterizer.assert_called_once()
            self.assertEqual(existing.read_bytes(), original)
            with np.load(root / 'dense/train/train.npz') as generated:
                dense = generated['semantics']
                self.assertEqual(dense.shape, (200, 200, 16))
                self.assertEqual((dense[0, 0, 0], dense[199, 199, 15], dense[4, 4, 1]), (1, 3, 9))
                self.assertEqual(np.count_nonzero(dense != 10), 3)
                self.assertTrue(generated['mask_camera'].all())
                metadata = json.loads(str(generated['recipe_metadata']))
                self.assertEqual(metadata['grid_bounds_m'], [-50, -50, -3, 50, 50, 5])

            receipt = json.loads((root / 'dense/label_recipe.json').read_text())
            self.assertEqual((receipt['generated_frames'], receipt['supplied_dense_frames']), (1, 1))

    def test_incompatible_dense_voting_rule_is_detected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'old.npz'
            metadata = {'label_reduction': 'occupied_majority_highest_label_tie'}
            np.savez_compressed(path, semantics=np.zeros((200, 200, 16), np.uint8),
                                recipe_metadata=json.dumps(metadata))
            with self.assertRaisesRegex(ValueError, 'voting rule'):
                load_occupancy(path, include_camera_mask=False)

    def test_only_coincident_frames_are_interchangeable_at_inference(self):
        from galadrive.config import inference_preprocessing_matches, load_config
        from copy import deepcopy

        ego = load_config('configs/data.yaml')['preprocessing']
        lidar = dict(ego, coordinate_frame='lidar')
        del lidar['lidar_to_ego']
        self.assertTrue(inference_preprocessing_matches(lidar, ego))
        self.assertTrue(inference_preprocessing_matches(ego, lidar))
        self.assertTrue(inference_preprocessing_matches(lidar, dict(lidar)))
        self.assertTrue(inference_preprocessing_matches(ego, deepcopy(ego)))
        shifted = deepcopy(ego)
        shifted['lidar_to_ego'][2][3] = 1e-9
        undeclared = dict(lidar, coordinate_frame='ego')
        for incompatible in (shifted, undeclared, dict(ego, undistort=False),
                             dict(ego, output_hw=[160, 304]), dict(ego, extra=True)):
            self.assertFalse(inference_preprocessing_matches(lidar, incompatible))
            self.assertFalse(inference_preprocessing_matches(incompatible, lidar))
        self.assertFalse(inference_preprocessing_matches(ego, shifted))
        self.assertFalse(inference_preprocessing_matches(ego, dict(shifted, coordinate_frame='lidar')))

    def test_mismatched_frame_calibration_is_rejected(self):
        recipe = {'coordinate_frame': 'ego', 'lidar_to_ego': np.eye(4),
                  'native_hw': None, 'undistort': False}
        shifted = np.eye(4)
        shifted[2, 3] = 2
        with self.assertRaisesRegex(ValueError, 'lidar_to_ego'):
            preprocess_cameras({}, recipe, lidar_to_ego_matrix=shifted)

    def test_future_poses_do_not_change_causal_state(self):
        times = np.arange(12) * 500000
        poses = np.column_stack([np.arange(12), np.zeros((12, 2))]).astype(float)
        values, valid = causal_features(times, poses, 4)
        altered = poses.copy()
        altered[5:] = 100000
        actual, actual_valid = causal_features(times, altered, 4)
        np.testing.assert_array_equal(actual, values)
        np.testing.assert_array_equal(actual_valid, valid)
        np.testing.assert_allclose(values[:5], [2, 0, 0, 0, 0])
        self.assertTrue(valid.all())

    def test_official_history_missing_slot_is_masked(self):
        times = np.arange(4) * 500000
        poses = np.column_stack([np.arange(4), np.zeros((4, 2))])
        values, valid = causal_features(times, poses, 3)
        self.assertFalse(valid[5:9].any())
        self.assertTrue(valid[9:].all())
        np.testing.assert_array_equal(values[5:9], np.zeros(4))

    def test_local_trajectory_rotates_and_wraps_heading(self):
        current = np.array([10, 20, np.pi / 2])
        future = np.array([[10, 22, -3 * np.pi / 2]])
        np.testing.assert_allclose(relative_poses(current, future), [[2, 0, 0]], atol=1e-10)

    def test_camera_projection_translation(self):
        intrinsic = np.diag([100., 100., 1.])
        projection = camera_projection(np.eye(3), [1, 0, 0], intrinsic)
        pixel = projection @ np.array([1, 0, 2, 1])
        np.testing.assert_allclose(pixel[:2] / pixel[2], [0, 0])

    def test_map_refinement_preserves_non_background(self):
        occupancy = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 1]])
        road, line = np.ones((2, 2), bool), np.eye(2, dtype=bool)
        result, _ = fuse_10class(occupancy, road, line)
        np.testing.assert_array_equal(result[:, 3], [9, 8, 1])
        np.testing.assert_array_equal(result[:, :3], occupancy[:, :3])

    def test_occupied_majority_is_order_invariant(self):
        occupancy = np.array([[0, 0, 0, 1], [1, 0, 0, 1], [0, 1, 0, 9]])
        dense = downsample_sparse(occupancy)
        np.testing.assert_array_equal(dense, downsample_sparse(occupancy[::-1]))
        self.assertEqual(dense[0, 0, 0], 1)
        self.assertEqual(dense[1, 1, 1], 10)

    def test_photometric_matches_pinned_reference_values(self):
        image = np.array([[[0, 64, 255], [255, 32, 80]]], dtype=np.float32)
        # Recorded from the pinned GaussianFormer transform, including BGR/RGB conversion.
        expected = [
            [[[-15.385387, 47.954659, 342.787750], [342.787750, 29.561850, 73.760544]]],
            [[[286.819824, 200.795837, 126.648087], [206.585709, 146.748077, 286.819824]]],
        ]
        original = image.copy()
        for seed, values in enumerate(expected):
            actual = distort_rgb(image, np.random.RandomState(seed))
            np.testing.assert_allclose(actual, values, rtol=1e-5, atol=1e-4)
        np.testing.assert_array_equal(image, original)

    def test_photometric_resume_uses_sample_epoch_not_access_order(self):
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / 'index.jsonl'
            index.write_text(json.dumps({'log_name': 'log', 'token': 't0'}) + '\n')
            data = RawFrameDataset(index, directory, directory, {}, augment_photometric=True)
            def random_probe(*args, photometric_rng=None, **kwargs):
                return photometric_rng.rand(8)
            with patch('galadrive.data.dataset.frame_camera_inputs', side_effect=random_probe):
                first = data._inputs({}, sample_index=0)
                data._inputs({}, sample_index=100)
                np.testing.assert_array_equal(first, data._inputs({}, sample_index=0))
                data.set_epoch(1)
                self.assertFalse(np.array_equal(first, data._inputs({}, sample_index=0)))
                data.set_epoch(0)
                np.testing.assert_array_equal(first, data._inputs({}, sample_index=0))

    def test_window_targets_do_not_decode_images(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            frames = [{'token': f't{i}', 'timestamp': i * 500000,
                       'ego2global_translation': [float(i), 0, 0],
                       'ego2global_rotation': [1, 0, 0, 0],
                       'driving_command': [1, 0, 0, 0]} for i in range(12)]
            with (root / 'log.pkl').open('wb') as stream:
                pickle.dump(frames, stream)
            row = {'log_name': 'log', 'token': 't3', 'timestamp': 1500000,
                   'frame_index': 3, 'future_tokens': [f't{i}' for i in range(4, 12)]}
            (root / 'index.jsonl').write_text(json.dumps(row) + '\n')
            statistics = {'feature_mean': [0.] * 21, 'feature_std': [1.] * 21,
                          'command_vocabulary_raw': {json.dumps([1, 0, 0, 0]): 1},
                          'available_history_frames': 4}
            data = RawWindowDataset(root / 'index.jsonl', root, root,
                    {'coordinate_frame': 'lidar', 'undistort': False, 'native_hw': None},
                    conditioning_stats=statistics)
            target = data.targets(0)
            np.testing.assert_allclose(target['future_trajectory'][:, 0], np.arange(1, 9))
            self.assertEqual(tuple(target['ego_state'].shape), (42,))
            self.assertTrue(target['valid_mask'].all())
            data.records[0]['future_tokens'][0] = 'changed'
            with self.assertRaisesRegex(ValueError, 'changed'):
                data.targets(0)

    def test_agent_and_raw_conditioning_agree(self):
        times = np.arange(4) * 500000
        poses = np.column_stack([np.arange(4), np.zeros((4, 2))])
        command = np.array([1, 0, 0, 0])
        values, valid = causal_features(times, poses, 3)
        fit = ConditioningStatistics()
        fit.update(values, valid, command)
        stats = fit.finalize()
        status = [SimpleNamespace(ego_pose=pose, driving_command=command) for pose in poses]
        camera = SimpleNamespace(image=np.zeros((16, 24, 3), np.uint8), intrinsics=np.eye(3),
                                 sensor2lidar_rotation=np.eye(3), sensor2lidar_translation=np.zeros(3),
                                 distortion=np.zeros(5))
        cameras = SimpleNamespace(**{name: camera for name in CAMERAS})
        inputs = agent_input_to_model_inputs(SimpleNamespace(ego_statuses=status, cameras=[cameras]),
                {'coordinate_frame': 'ego', 'lidar_to_ego': np.eye(4),
                 'undistort': False, 'native_hw': None}, stats)
        expected = np.diag([608 / 24, 320 / 16, 1, 1])
        np.testing.assert_allclose(inputs['lidar2img'][0], expected, rtol=1e-6)
        self.assertEqual(tuple(inputs['images'].shape), (8, 3, 320, 608))
        np.testing.assert_array_equal(inputs['ego_state'][:21], np.zeros(21))
        np.testing.assert_array_equal(inputs['ego_state'][21:], valid)
        self.assertEqual(inputs['command'].item(), 1)


if __name__ == '__main__':
    unittest.main()
