"""Regression tests for Figure 4 horizon selection, registration and composition."""
import json

import numpy as np
import pytest

from galadrive.visualization.figure4 import (
    CASES, OFFSETS, SCENE_IDS, Case, Horizon, anchor_to_future_ego, check_window, clipped_path,
    figure_windows, native_path, render_comparison,
)


def records(prefix):
    return [dict(log_name="log", token=f"{prefix}-{offset}", timestamp=100000 + offset * 500000)
            for offset in range(9)]


def test_figure4_resolves_manifest_and_checks_real_time(tmp_path):
    windows = [records(i) for i in range(3)]
    scenes = [dict(scene_id=sid, identity=dict(window=window)) for sid, window in zip(SCENE_IDS, windows)]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(scenes=scenes[::-1])))
    index = [w[0] for w in windows[::-1]]
    selection = figure_windows(index, manifest_path=manifest)
    assert [n for n, _ in selection] == [2, 1, 0]
    for i, (_, reference) in enumerate(selection):
        lags = check_window(windows[i], reference)
        np.testing.assert_array_equal(lags[list(OFFSETS)], [1, 2, 3])
    assert figure_windows(index, tokens=["0-0", "1-0", "2-0"]) == [(2, None), (1, None), (0, None)]
    shifted = [dict(frame) for frame in windows[0]]
    shifted[2]["timestamp"] -= 500000
    with pytest.raises(ValueError, match="horizons"):
        check_window(shifted)
    shifted[2] = dict(windows[0][2], token="unrelated")
    with pytest.raises(ValueError, match="raw log"):
        check_window(shifted, windows[0])


def test_future_registration_moves_current_ego_and_centers_logged_waypoint():
    path = np.zeros((8, 3))
    path[1] = [10, 2, np.pi / 2]
    path[2] = [11, 5, np.pi / 2]
    native = native_path(path, anchor_to_future_ego(path[1]))
    np.testing.assert_allclose(native[[0, 2, 3]], [[-2, 10, 0], [0, 0, 0], [3, -1, 0]], atol=1e-10)


def test_plot_three_cases_with_one_shared_legend_region(tmp_path):
    from PIL import Image

    labels = np.full((5, 4, 3), 10, dtype=np.uint8)
    labels[:, 1, 0] = 8
    labels[2, 2, 1] = 1
    path = np.zeros((8, 3), dtype=float)
    path[:, 0] = np.arange(1, 9)
    case = Case([Horizon(labels, labels, anchor_to_future_ego(path[t-1])) for t in OFFSETS],
                path, path, None)
    seen = []

    def map_drawer(ax, row):
        assert row is case
        ax.plot(row.predicted_path[:, 1], row.predicted_path[:, 0])
        seen.append(ax)

    render_comparison([case] * len(CASES), [-10, -10, -3, 10, 10, 5], tmp_path, map_drawer=map_drawer)
    assert len(seen) == 3
    figure = seen[0].get_figure()
    assert len([ax for ax in figure.axes if ax.name == "3d"]) == 18
    assert [text.get_text() for ax in figure.axes for text in ax.texts if text.get_text() in CASES] == list(CASES)
    assert (tmp_path / "figure4.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(tmp_path / "figure4.png") as image:
        assert image.width > image.height > 1000

def test_clips_plan_crossing_a_native_volume_edge():
    lower, upper = np.array([-2., -2., -1.]), np.array([2., 2., 1.])
    path = np.array([[-3., 0, 0], [1., 0, 0], [3., 0, 0], [3., 3, 0]])
    visible = clipped_path(path, lower, upper)
    np.testing.assert_allclose(visible[np.isfinite(visible).all(axis=1)],
                               [[-2, 0, 0], [1, 0, 0], [2, 0, 0]])
