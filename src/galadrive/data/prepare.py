"""Build reproducible indices and labels from trusted raw NAVSIM inputs."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from .cameras import CAMERAS, lidar_to_ego
from .conditioning import ConditioningStatistics, causal_features, pose_from_frame
from .dataset import load_log
from .occupancy import check_grid_recipe, downsample_sparse, load_occupancy


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def split_logs(config):
    split_path = config['paths'].get('split_json')
    if not split_path:
        raise ValueError('Set paths.split_json to explicit train_logs/val_logs; no random split is inferred')
    split = json.loads(Path(split_path).read_text())
    train, val = split['train_logs'], split['val_logs']
    if not train or not val or len(set(train)) != len(train) or len(set(val)) != len(val) or set(train) & set(val):
        raise ValueError('Train and validation log lists must be nonempty, unique and disjoint')
    for name in train + val:
        if Path(name).name != name or name.endswith('.pkl'):
            raise ValueError('Split log names must be bare log stems')
        if not (Path(config['paths']['logs_root']) / (name + '.pkl')).is_file():
            raise FileNotFoundError(f'Required split log is missing: {name}')
    return {'train': train, 'val': val}


def prepare_labels(config):
    from .map_labels import (adapt_navsim_frame_for_uniscene, build_log_bev_dataset, fuse_10class,
                             import_uniscene_dataset, make_masks, sanitize_raw_occ)
    paths = config['paths']
    nd = None
    raw_roots = [Path(path) for path in paths.get('raw_occ_roots', [])]
    output = Path(paths['occupancy_root'])
    split = split_logs(config)
    recipe = {'source': 'NuPlan-Occ trainval r400', 'grid_bounds_m': [-50, -50, -3, 50, 50, 5],
              'source_shape': [400, 400, 32], 'target_shape': [200, 200, 16],
              'coordinate_frame': 'local_ego', 'line_dilate': 2,
              'index_mapping': 'floor_divide_xyz_by_two',
              'label_reduction': 'occupied_majority_lowest_label_tie', 'supervision': 'full_grid'}
    recipe_hash = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    count = 0
    supplied = 0
    missing = []
    for name in split['train'] + split['val']:
        frames = load_log(Path(paths['logs_root']) / (name + '.pkl'))
        pending = []
        for index, frame in enumerate(frames):
            token = str(frame['token'])
            target = output / name / (token + '.npz')
            if target.exists():
                load_occupancy(target)
                with np.load(target, allow_pickle=False) as saved:
                    if 'recipe_hash' not in saved:
                        supplied += 1
                    elif str(saved['recipe_hash']) != recipe_hash:
                        raise ValueError(f'Existing generated-label recipe differs: {target}')
                count += 1
                continue
            matches = [root / (token + '.npz') for root in raw_roots if (root / (token + '.npz')).is_file()]
            if len(matches) != 1:
                missing.append({'log_name': name, 'token': token, 'matches': len(matches)})
                continue
            pending.append((frame, matches[0], target))
        if not pending:
            continue
        for frame, _, _ in pending:
            if not np.allclose(lidar_to_ego(frame), np.eye(4), rtol=0, atol=1e-6):
                raise ValueError(f"NuPlan-Occ trainval expects an ego-aligned merged cloud: {frame['token']}")
        if nd is None:
            nd = import_uniscene_dataset(Path(paths['uniscene_root']), Path(paths['maps_root']))
        with tempfile.TemporaryDirectory(prefix='galadrive_maps_') as directory:
            dataset = build_log_bev_dataset(nd, [adapt_navsim_frame_for_uniscene(x[0]) for x in pending],
                                           Path(paths['dataset_root']), Path(directory))
            for index, (frame, source, target) in enumerate(pending):
                sparse, _ = sanitize_raw_occ(source)
                token, bev = dataset[index]
                if str(token) != str(frame['token']):
                    raise ValueError('Map rasterizer token does not match raw occupancy')
                road, line, _, _ = make_masks(np.asarray(bev['gt_masks_bev']), 'official', 2)
                sparse, _ = fuse_10class(sparse, road, line)
                labels = downsample_sparse(sparse)
                mask = np.ones(labels.shape, dtype=bool)
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_suffix('.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, semantics=labels, mask_camera=mask, recipe_hash=recipe_hash,
                                        recipe_metadata=json.dumps(recipe, sort_keys=True))
                temporary.replace(target)
                count += 1
        print(json.dumps({'event': 'labels', 'log': name, 'written_or_validated': count}), flush=True)
    write_json(output / 'label_recipe.json', dict(recipe, recipe_hash=recipe_hash, frames=count,
                                                 generated_frames=count - supplied, supplied_dense_frames=supplied,
                                                 missing_raw=missing))
    if missing and not config.get('allow_missing_raw_occ', False):
        raise ValueError(f'{len(missing)} raw occupancy frames missing/ambiguous; see label_recipe.json')


def official_navtrain_tokens(config, train_logs, *, enforce_count=True):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from navsim.common.dataloader import filter_scenes
    import navsim
    path = config['paths'].get('navtrain_filter')
    if path is None:
        path = Path(navsim.__file__).parent / 'planning/script/config/common/train_test_split/scene_filter/navtrain.yaml'
    filt = instantiate(OmegaConf.load(path))
    if (filt.num_history_frames, filt.num_future_frames, filt.frame_interval, filt.has_route) != (4, 10, 1, True):
        raise ValueError('Unexpected official navtrain scene-filter contract')
    if filt.max_scenes is not None or getattr(filt, 'include_synthetic_scenes', False):
        raise ValueError('Navtrain must be complete and contain original scenes only')
    allowed = set(train_logs)
    filt.log_names = sorted(allowed if filt.log_names is None else allowed & set(filt.log_names))
    scenes = filter_scenes(Path(config['paths']['logs_root']), filt)
    if isinstance(scenes, tuple):
        scenes = scenes[0]
    tokens = set(scenes)
    expected = int(config.get('expected_navtrain_anchors', 85109))
    if enforce_count and len(tokens) != expected:
        raise ValueError(f'Official navtrain coverage {len(tokens)} != {expected}; no partial training index written')
    return tokens


def prepare_indices(config):
    paths, split = config['paths'], split_logs(config)
    receipt = Path(paths['occupancy_root']) / 'label_recipe.json'
    if receipt.is_file():
        check_grid_recipe(json.loads(receipt.read_text()), receipt)
    history_frames = int(config.get('available_history_frames', 4))
    statistics = ConditioningStatistics()
    role_frames, role_windows = {}, {}
    missing_labels = []
    for role, log_names in split.items():
        frame_rows, window_rows = [], []
        for name in log_names:
            frames = load_log(Path(paths['logs_root']) / (name + '.pkl'))
            times = np.asarray([int(f['timestamp']) for f in frames])
            poses = np.stack([pose_from_frame(f) for f in frames])
            present = set()
            for index, frame in enumerate(frames):
                token = str(frame['token'])
                occ_relative = str(Path(name) / (token + '.npz'))
                label_path = Path(paths['occupancy_root']) / occ_relative
                if not label_path.is_file():
                    missing_labels.append({'log_name': name, 'token': token})
                    continue
                raw_cameras = {key.lower(): value for key, value in frame['cams'].items()}
                if set(CAMERAS) - raw_cameras.keys():
                    raise ValueError(f'Missing cameras: {name}/{token}')
                if config.get('check_images', True):
                    for camera in raw_cameras.values():
                        if not (Path(paths['sensor_root']) / camera['data_path']).is_file():
                            raise FileNotFoundError(f'Missing image: {camera["data_path"]}')
                row = {'log_name': name, 'token': token, 'frame_index': index,
                       'timestamp': int(frame['timestamp']), 'occupancy_path': occ_relative}
                frame_rows.append(row)
                present.add(index)
                if role == 'train':
                    start = max(0, index + 1 - history_frames)
                    values, valid = causal_features(times[start:index + 1], poses[start:index + 1], index - start)
                    statistics.update(values, valid, frame.get('driving_command'))
            for row in frame_rows[-len(present):] if present else []:
                index = row['frame_index']
                if index + 8 >= len(frames) or not all(i in present for i in range(index, index + 9)):
                    continue
                if np.any(np.abs(np.diff(times[index:index + 9]) - 500000) > 100000):
                    continue
                window_rows.append(dict(row, future_tokens=[str(f['token']) for f in frames[index + 1:index + 9]]))
        if not frame_rows or not window_rows:
            raise ValueError(f'No complete {role} frames/windows')
        expected = config.get('expected_' + role + '_frames')
        if expected is not None and len(frame_rows) != int(expected):
            raise ValueError(f'{role} frame coverage {len(frame_rows)} != {expected}')
        role_frames[role], role_windows[role] = frame_rows, window_rows
    if missing_labels and not config.get('allow_missing_raw_occ', False):
        raise ValueError(f'{len(missing_labels)} requested frames lack generated labels; run labels first')
    tokens = official_navtrain_tokens(config, split['train'])
    navtrain = [row for row in role_windows['train'] if row['token'] in tokens]
    if {row['token'] for row in navtrain} != tokens:
        raise ValueError('Official navtrain anchors are missing full current+future8 image/label windows')
    indices = config['indices']
    for role in ('train', 'val'):
        write_rows(indices[role + '_frames'], role_frames[role])
        write_rows(indices[role + '_windows'], role_windows[role])
    write_rows(indices['navtrain'], navtrain)
    if indices.get('navval'):
        validation_tokens = official_navtrain_tokens(config, split['val'], enforce_count=False)
        navval = [row for row in role_windows['val'] if row['token'] in validation_tokens]
        if not navval or {row['token'] for row in navval} != validation_tokens:
            raise ValueError('Official validation anchors are missing complete image/label windows')
        write_rows(indices['navval'], navval)
    stats = statistics.finalize(available_history_frames=history_frames)
    write_json(paths['conditioning_stats'], stats)
    report = {'frames': {role: len(rows) for role, rows in role_frames.items()},
              'total_frames': sum(len(rows) for rows in role_frames.values()),
              'logs': {role: len(names) for role, names in split.items()},
              'split_sha256': hashlib.sha256(Path(paths['split_json']).read_bytes()).hexdigest(),
              'windows': {role: len(rows) for role, rows in role_windows.items()},
              'navtrain_anchors': len(navtrain), 'missing_labels': missing_labels,
              'available_history_frames': history_frames}
    write_json(Path(indices['navtrain']).parent / 'preparation_report.json', report)
    return report
