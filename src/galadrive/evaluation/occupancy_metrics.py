"""Pooled semantic occupancy IoU at one-, two-, three-, and four-second horizons."""
from __future__ import annotations

import numpy as np

from galadrive.data.occupancy import OCCUPIED_CLASSES

HORIZON_INDICES = {1: 1, 2: 3, 3: 5, 4: 7}


def _integer_labels(value, name, allowed):
    value = np.asarray(value)
    if not np.isfinite(value).all() or not np.array_equal(value, np.round(value)):
        raise ValueError(f'{name} must contain finite integer class IDs')
    if not np.isin(value, allowed).all():
        raise ValueError(f'{name} contains an invalid semantic class')
    return value.astype(np.int64, copy=False)


def summarize_confusion(confusion):
    confusion = np.asarray(confusion, dtype=np.int64)
    intersection = np.diag(confusion)
    union = confusion.sum(0) + confusion.sum(1) - intersection
    present = union[:10] > 0
    iou = np.divide(intersection, union, out=np.zeros(11, dtype=np.float64), where=union > 0)
    names = (*OCCUPIED_CLASSES, 'empty')
    return {'occupied_miou': float(iou[:10][present].mean()) if present.any() else None,
            'per_class_iou': {name: float(iou[i]) if union[i] > 0 else None for i, name in enumerate(names)},
            'occupied_classes_with_nonzero_union': int(present.sum()),
            'evaluated_voxels': int(confusion.sum()), 'confusion_gt_rows_prediction_columns': confusion.tolist()}


class FutureOccupancyMetrics:
    def __init__(self, *, use_camera_mask=False):
        self.use_camera_mask = bool(use_camera_mask)
        self.confusions = {seconds: np.zeros((11, 11), dtype=np.int64) for seconds in HORIZON_INDICES}
        self.windows = 0

    def update(self, prediction, target, mask_camera=None):
        prediction, target = np.asarray(prediction), np.asarray(target)
        if prediction.shape != target.shape or target.ndim < 3 or target.shape[1] != 8:
            raise ValueError('Prediction and GT must have identical [B,8,...] shape')
        frames = list(HORIZON_INDICES.values())
        mask = None
        if self.use_camera_mask and mask_camera is not None:
            mask = np.asarray(mask_camera)
            if mask.shape != target.shape:
                raise ValueError('GT camera mask must have the label shape')
            mask = mask[:, frames]
        self.update_reported(prediction[:, frames], target[:, frames], mask)

    def update_reported(self, prediction, target, mask_camera=None):
        """Accumulate the four reported frames supplied in 1, 2, 3, 4 second order."""
        prediction = _integer_labels(prediction, 'prediction', np.arange(11))
        target = _integer_labels(target, 'target', [*range(11), 255])
        if prediction.shape != target.shape or target.ndim < 3 or target.shape[1] != len(HORIZON_INDICES):
            raise ValueError('Reported prediction and GT must have identical [B,4,...] shape')
        if self.use_camera_mask:
            if mask_camera is None:
                raise ValueError('Camera-mask evaluation requires an explicit GT visibility mask')
            mask_camera = np.asarray(mask_camera)
            if mask_camera.shape != target.shape or not np.isin(mask_camera, [0, 1]).all():
                raise ValueError('GT camera mask must be boolean and have the label shape')
        for frame, seconds in enumerate(HORIZON_INDICES):
            gt, pred = target[:, frame], prediction[:, frame]
            valid = gt != 255
            if self.use_camera_mask:
                valid &= mask_camera[:, frame].astype(bool)
            counts = np.bincount(gt[valid] * 11 + pred[valid], minlength=121)
            self.confusions[seconds] += counts.reshape(11, 11)
        self.windows += target.shape[0]

    def result(self):
        return {'evaluated_windows': self.windows, 'horizon_seconds': list(HORIZON_INDICES),
                'empty_class': 10, 'ignore_label': 255, 'camera_mask': self.use_camera_mask,
                'averaging': 'pooled confusion per horizon; occupied classes 0-9 with nonzero union',
                'zero_union_policy': 'excluded from occupied mIoU; per-class IoU is null',
                'horizons': {str(seconds): summarize_confusion(confusion)
                             for seconds, confusion in self.confusions.items()},
                'pooled_reported_horizons': summarize_confusion(sum(self.confusions.values()))}
