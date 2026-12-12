"""Calibrated camera processing shared by raw training data and NAVSIM agents."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image
import torch.nn.functional as F

CAMERAS = ('cam_f0', 'cam_l0', 'cam_l1', 'cam_l2', 'cam_r0', 'cam_r1', 'cam_r2', 'cam_b0')
MEAN = (123.675, 116.280, 103.530)
STD = (58.395, 57.120, 57.375)


def quaternion_matrix(quaternion, translation):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError('Invalid wxyz quaternion')
    w, x, y, z = q / np.linalg.norm(q)
    result = np.eye(4)
    result[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                      [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                      [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
    result[:3, 3] = np.asarray(translation, dtype=np.float64)
    return result


def lidar_to_ego(frame):
    if frame.get('lidar2ego') is not None:
        matrix = np.asarray(frame['lidar2ego'], dtype=np.float64)
    else:
        matrix = quaternion_matrix(frame['lidar2ego_rotation'], frame['lidar2ego_translation'])
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError('Invalid lidar-to-ego calibration')
    return matrix


def camera_projection(rotation, translation, intrinsic):
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    if rotation.shape != (3, 3) or translation.shape != (3,) or intrinsic.shape != (3, 3):
        raise ValueError('Expected camera-to-lidar rotation[3,3], translation[3], intrinsics[3,3]')
    sensor_to_lidar = np.eye(4)
    sensor_to_lidar[:3, :3], sensor_to_lidar[:3, 3] = rotation, translation
    projection = np.eye(4)
    projection[:3, :3] = intrinsic
    return projection @ np.linalg.inv(sensor_to_lidar)


def preprocess_cameras(cameras, recipe, *, lidar_to_ego_matrix=None, photometric_rng=None):
    """Apply an explicit pixel recipe; never substitute missing calibration."""
    if recipe.get('coordinate_frame') not in ('ego', 'lidar'):
        raise ValueError('Set preprocessing.coordinate_frame to the training recipe (ego or lidar)')
    if 'undistort' not in recipe or 'native_hw' not in recipe:
        raise ValueError('The checkpoint pixel recipe must specify undistort and native_hw')
    output_hw = tuple(recipe.get('output_hw', (320, 608)))
    if output_hw != (320, 608):
        raise ValueError('The released mainline uses 320x608 images')
    if recipe['coordinate_frame'] == 'ego':
        declared = recipe.get('lidar_to_ego')
        if lidar_to_ego_matrix is None:
            lidar_to_ego_matrix = declared
        if lidar_to_ego_matrix is None:
            raise ValueError('Ego-frame projection requires lidar_to_ego calibration')
        if declared is not None and not np.allclose(lidar_to_ego_matrix, declared, rtol=0, atol=1e-6):
            raise ValueError('Frame lidar_to_ego differs from the configured camera calibration')
        ego_to_lidar = np.linalg.inv(np.asarray(lidar_to_ego_matrix, dtype=np.float64))
    images, projections = [], []
    for name in CAMERAS:
        camera = cameras[name]
        image = np.asarray(camera['image'])
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f'{name}: expected RGB image[H,W,3]')
        intrinsic = np.asarray(camera['intrinsics'], dtype=np.float64)
        projection = camera_projection(camera['sensor2lidar_rotation'], camera['sensor2lidar_translation'], intrinsic)
        if recipe['coordinate_frame'] == 'ego':
            projection = projection @ ego_to_lidar
        if recipe['undistort']:
            import cv2
            distortion = camera.get('distortion')
            if distortion is None:
                raise ValueError(f'{name}: distortion coefficients are missing')
            image = cv2.undistort(image, intrinsic, np.asarray(distortion), None, intrinsic)
        image = Image.fromarray(image.astype(np.uint8))
        native_hw = recipe['native_hw']
        if native_hw is not None:
            target_h, target_w = map(int, native_hw)
            width, height = image.size
            scale = max(target_h / height, target_w / width)
            new_w, new_h = int(width * scale), int(height * scale)
            image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
            crop_y = int((1 - float(recipe.get('bottom_crop_fraction', 0))) * new_h) - target_h
            crop_x = int(max(0, new_w - target_w) / 2)
            image = image.crop((crop_x, crop_y, crop_x + target_w, crop_y + target_h))
            augmentation = np.eye(4)
            augmentation[0, 0], augmentation[1, 1] = scale, scale
            augmentation[0, 2], augmentation[1, 2] = -crop_x, -crop_y
            projection = augmentation @ projection
        pixels = np.asarray(image, dtype=np.float32).copy()
        if photometric_rng is not None:
            from .photometric import distort_rgb
            pixels = distort_rgb(pixels, photometric_rng)
        array = torch.from_numpy(pixels).permute(2, 0, 1)
        array = (array - array.new_tensor(MEAN)[:, None, None]) / array.new_tensor(STD)[:, None, None]
        old_h, old_w = array.shape[-2:]
        array = F.interpolate(array[None], size=output_hw, mode='bilinear', align_corners=False, antialias=True)[0]
        projection[0] *= output_hw[1] / old_w
        projection[1] *= output_hw[0] / old_h
        images.append(array)
        projections.append(torch.from_numpy(projection.astype(np.float32)))
    return {'images': torch.stack(images), 'lidar2img': torch.stack(projections),
            'image_wh': torch.tensor([output_hw[1], output_hw[0]], dtype=torch.float32).repeat(8, 1)}


def frame_camera_inputs(frame, sensor_root, recipe, *, photometric_rng=None):
    from pathlib import Path
    cameras = {}
    raw = {key.lower(): value for key, value in frame['cams'].items()}
    for name in CAMERAS:
        camera = raw[name]
        with Image.open(Path(sensor_root) / camera['data_path']) as image:
            pixels = np.array(image.convert('RGB'))
        cameras[name] = {'image': pixels, 'intrinsics': camera['cam_intrinsic'],
                         'sensor2lidar_rotation': camera['sensor2lidar_rotation'],
                         'sensor2lidar_translation': camera['sensor2lidar_translation'],
                         'distortion': camera.get('distortion')}
    matrix = lidar_to_ego(frame) if recipe['coordinate_frame'] == 'ego' else None
    return preprocess_cameras(cameras, recipe, lidar_to_ego_matrix=matrix, photometric_rng=photometric_rng)


def agent_input_to_model_inputs(agent_input, preprocessing, conditioning_stats):
    from .conditioning import encode_conditioning
    cameras = {}
    for name in CAMERAS:
        camera = getattr(agent_input.cameras[-1], name)
        cameras[name] = {key: getattr(camera, key) for key in
                         ('image', 'intrinsics', 'sensor2lidar_rotation', 'sensor2lidar_translation', 'distortion')}
    result = preprocess_cameras(cameras, preprocessing)
    history = agent_input.ego_statuses
    poses = np.stack([status.ego_pose for status in history])
    times = np.arange(len(history), dtype=np.int64) * 500000
    state, command = encode_conditioning(times, poses, len(history) - 1,
                                        history[-1].driving_command, conditioning_stats)
    result['ego_state'] = torch.from_numpy(state)
    result['command'] = torch.tensor(command, dtype=torch.long)
    return result
