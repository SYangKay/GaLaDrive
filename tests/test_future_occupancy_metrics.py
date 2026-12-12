from __future__ import annotations

import numpy as np

from galadrive.evaluation.occupancy_metrics import FutureOccupancyMetrics


def test_reported_horizons_full_grid_default_and_visible_diagnostic():
    gt = np.broadcast_to([1, 1, 255], (2, 8, 3))
    pred = np.broadcast_to([1, 10, 7], gt.shape).copy()
    pred[:, 3] = [10, 10, 1]
    pred[:, 5] = [1, 1, 8]
    mask = np.broadcast_to([1, 0, 1], gt.shape)
    full = FutureOccupancyMetrics()
    full.update(pred, gt, mask)
    stats = full.result()
    assert stats["evaluated_windows"] == 2
    assert [v["occupied_miou"] for v in stats["horizons"].values()] == [.5, 0, 1, .5]
    assert stats["horizons"]["1"]["evaluated_voxels"] == 4
    assert stats["horizons"]["1"]["per_class_iou"]["generic_object"] is None

    compact = FutureOccupancyMetrics()
    compact.update_reported(pred[:, 1::2], gt[:, 1::2])
    assert compact.result() == stats

    visible = FutureOccupancyMetrics(use_camera_mask=True)
    visible.update(pred, gt, mask)
    assert visible.result()["horizons"]["1"]["occupied_miou"] == 1
    assert visible.result()["horizons"]["1"]["evaluated_voxels"] == 2


def test_window_confusions_are_summed_before_class_iou():
    first_gt = np.broadcast_to([1, 255, 255], (1, 8, 3))
    next_gt = np.broadcast_to([1, 1, 10], first_gt.shape)
    metric = FutureOccupancyMetrics()
    metric.update(np.broadcast_to([1, 9, 9], first_gt.shape), first_gt)
    metric.update(np.broadcast_to([10, 10, 2], first_gt.shape), next_gt)
    for horizon in metric.result()["horizons"].values():
        matrix = np.asarray(horizon["confusion_gt_rows_prediction_columns"])
        assert matrix.sum() == 4
        assert (matrix[1, 1], matrix[1, 10], matrix[10, 2]) == (1, 2, 1)
        assert horizon["occupied_classes_with_nonzero_union"] == 2
        assert horizon["per_class_iou"]["vehicle"] == 1 / 3
        assert horizon["per_class_iou"]["bicycle"] == 0
        assert horizon["occupied_miou"] == 1 / 6
