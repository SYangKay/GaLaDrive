"""Validation-set future occupancy evaluation for Gaussian and voxel scene models."""
from __future__ import annotations

import argparse
import json

import numpy as np

from .occupancy_metrics import FutureOccupancyMetrics, HORIZON_INDICES


class GaussianOccupancyDecoder:
    """Voxelize decoded attributes in their native future frame."""

    def __init__(self, config, device):
        from galadrive.models.perception import GaussianRenderer
        from galadrive.models.perception.losses import voxel_centers

        self.config = config
        self.renderer = GaussianRenderer(config).to(device).eval()
        self.points = voxel_centers(config, device)

    def __call__(self, attributes):
        import torch
        from galadrive.models.perception import prepare_render_inputs, joint_prediction

        with torch.inference_mode():
            layer = prepare_render_inputs(attributes, self.config)
            points = self.points.expand(layer["means"].shape[0], -1, -1)
            rendered = self.renderer(layer, points)
            return joint_prediction(rendered, grid=self.renderer.grid).to(torch.uint8)


def validate_dataset_recipe(model, dataset):
    from galadrive.config import inference_preprocessing_matches
    if not inference_preprocessing_matches(model.preprocessing, dataset.preprocessing):
        raise ValueError('Evaluation pixel preprocessing differs from the model checkpoint')
    trained, requested = model.conditioning_stats, dataset.conditioning_stats
    for key in ('feature_mean', 'feature_std'):
        if not np.array_equal(np.asarray(trained[key]), np.asarray(requested[key])):
            raise ValueError(f'Evaluation conditioning differs from the model checkpoint: {key}')
    if trained['command_vocabulary_raw'] != requested['command_vocabulary_raw']:
        raise ValueError('Evaluation navigation vocabulary differs from the model checkpoint')
    if int(trained.get('available_history_frames', 4)) != dataset.available_history_frames:
        raise ValueError('Evaluation history availability differs from the model checkpoint')


def evaluate(model, dataset, *, batch_size=1, workers=0, seed=1701,
             use_camera_mask=False, expected_windows=None, gaussian_decoder=None):
    import torch
    from torch.utils.data import DataLoader
    from .sampling import sample_key

    if batch_size < 1 or workers < 0:
        raise ValueError('batch_size must be positive and workers must be nonnegative')
    coverage = dataset.validate_coverage(expected_windows)
    validate_dataset_recipe(model, dataset)

    metric = FutureOccupancyMetrics(use_camera_mask=use_camera_mask)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False)
    frames = list(HORIZON_INDICES.values())
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            keys = [sample_key(log, token) for log, token in zip(batch['log_name'], batch['token'])]
            result = model.predict(images=batch['images'], projection_matrices=batch['lidar2img'],
                image_wh=batch['image_wh'], ego_state=batch['ego_state'],
                navigation_command=batch['command'], seed=seed, sample_keys=keys, decode_world=True)
            if gaussian_decoder is None:
                prediction = result['future_occupancy'][:, frames].cpu().numpy()
            else:
                gaussians = result['future_gaussians']
                decoded = []
                for index in frames:
                    attributes = {name: value[:, index] for name, value in gaussians.items()}
                    decoded.append(gaussian_decoder(attributes).cpu().numpy())
                prediction = np.stack(decoded, axis=1)
            target = batch['future_occupancy_gt'][:, frames].numpy()
            mask = batch['future_mask_camera'][:, frames].numpy() if use_camera_mask else None
            metric.update_reported(prediction, target, mask)

    report = metric.result()
    if report['evaluated_windows'] != coverage['requested_windows']:
        raise ValueError('Evaluated window count differs from the requested index')
    report.update(coverage=coverage, sampler={'world_steps': 1, 'action_steps': 2, 'seed': seed},
                  visual_conditioning='current_frame_eight_cameras')
    return report


def run_cli(load_pipeline, *, representation, default_model, default_output):
    from galadrive.config import load_config, load_data_config, project_path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-config', default=default_model)
    parser.add_argument('--data-config', help="Defaults to the model configuration's data_config")
    parser.add_argument('--index', default='val_windows', help='Named index in the data configuration')
    parser.add_argument('--output', default=default_output)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=1701)
    parser.add_argument('--expected-windows', type=int)
    visibility = parser.add_mutually_exclusive_group()
    visibility.add_argument('--camera-mask', dest='camera_mask', action='store_true',
                            help='Evaluate camera-visible voxels only (diagnostic)')
    visibility.add_argument('--no-camera-mask', dest='camera_mask', action='store_false',
                            help='Evaluate all voxels except ground-truth 255 (default)')
    parser.set_defaults(camera_mask=False)
    args = parser.parse_args()
    from galadrive.data.prepare import write_json
    from galadrive.data.future_occupancy import OccupancyEvaluationDataset, dataset_kwargs

    data_path = args.data_config or load_config(args.model_config)['data_config']
    dataset = OccupancyEvaluationDataset(**dataset_kwargs(load_data_config(data_path), args.index),
                                         include_camera_mask=args.camera_mask)
    model, gaussian_decoder = load_pipeline(args.model_config, args.device)
    report = evaluate(model, dataset, batch_size=args.batch_size, workers=args.workers,
                      seed=args.seed, use_camera_mask=args.camera_mask,
                      expected_windows=args.expected_windows, gaussian_decoder=gaussian_decoder)
    report.update(index=args.index, representation=representation,
                  model_config=args.model_config, data_config=data_path)
    output = project_path(args.output)
    fractions = {s: values['occupied_miou'] for s, values in report['horizons'].items()}
    report['occupied_miou_percent'] = {s: None if x is None else 100 * x for s, x in fractions.items()}
    write_json(output, report)
    print(json.dumps({'output': str(output), 'evaluated_windows': report['evaluated_windows'],
                      'occupied_miou_by_horizon': fractions,
                      'occupied_miou_percent': report['occupied_miou_percent']},
                     indent=2, allow_nan=False))
