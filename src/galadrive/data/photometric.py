"""GaussianFormer photometric recipe with an explicit per-sample random stream.

Reference: huang-yh/GaussianFormer, dataset/transform_3d.py,
commit b7e22bfc04cd6360cdee74be5af7fdace102f0a3.
The float32 BGR operations and random draw order follow
PhotoMetricDistortionMultiViewImage; OpenCV supplies MMCV's color conversions.
"""
from __future__ import annotations

import numpy as np


def distort_rgb(image, rng):
    """Distort one RGB view without changing geometry or clipping float values."""
    import cv2

    image = np.asarray(image, dtype=np.float32)[..., ::-1].copy()
    if rng.randint(2):
        image += rng.uniform(-32, 32)
    mode = rng.randint(2)
    if mode == 1 and rng.randint(2):
        image *= rng.uniform(0.5, 1.5)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if rng.randint(2):
        image[..., 1] *= rng.uniform(0.5, 1.5)
    if rng.randint(2):
        image[..., 0] += rng.uniform(-18, 18)
        image[..., 0][image[..., 0] > 360] -= 360
        image[..., 0][image[..., 0] < 0] += 360
    image = cv2.cvtColor(image, cv2.COLOR_HSV2BGR)
    if mode == 0 and rng.randint(2):
        image *= rng.uniform(0.5, 1.5)
    if rng.randint(2):
        image = image[..., rng.permutation(3)]
    return image[..., ::-1].copy()
