"""Pair native-frame occupancy and anchor-frame plans for the Figure 4 comparison."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .render import AZIMUTH, CLASS_NAMES, COLORS, EGO_COLOR, ELEVATION, GT_COLOR, PRED_COLOR


CASES = ("Turning", "Constant-speed straight driving", "Slowing down for an obstacle")
SCENE_IDS = ("scene_00023_3ee54b0d11e2", "scene_00033_5a5841bd7c7d", "scene_00079_8ffb54c943e9")
OFFSETS = (2, 4, 6)  # At 2 Hz; offset zero is the current observation.
NAV_PRED_COLOR, NAV_GT_COLOR = "#de7061", "#278345"


def figure_windows(records, tokens=None, manifest_path=None):
    """Resolve exact raw anchor tokens or replay the published scene selection."""
    if (tokens is None) == (manifest_path is None):
        raise ValueError("Select three tokens or one original scene manifest")
    windows = [None] * len(CASES)
    if manifest_path is not None:
        with Path(manifest_path).open() as stream:
            scenes = json.load(stream)["scenes"]
        windows = []
        for scene_id in SCENE_IDS:
            matches = [s["identity"]["window"] for s in scenes if s["scene_id"] == scene_id]
            if len(matches) != 1 or len(matches[0]) != 9:
                raise ValueError(f"Expected a unique nine-frame window for {scene_id}")
            windows.append(matches[0])
        tokens = [str(window[0]["token"]) for window in windows]
    if len(tokens) != 3 or len(set(tokens)) != 3:
        raise ValueError("The three scenarios require three distinct anchor tokens")
    selected = []
    for token, window in zip(tokens, windows):
        matches = [i for i, row in enumerate(records) if row["token"] == token
                   and (window is None or row["log_name"] == window[0]["log_name"])]
        if len(matches) != 1:
            raise ValueError(f"Expected one validation window with anchor token {token}; found {len(matches)}")
        selected.append((matches[0], window))
    return selected


def check_window(frames, reference=None):
    """Validate real target timestamps, and every raw identity on manifest replay."""
    if len(frames) != 9:
        raise ValueError("Figure 4 requires the current frame and eight consecutive future frames")
    times = np.asarray([int(frame["timestamp"]) for frame in frames], dtype=np.int64)
    lags = (times - times[0]) / 1e6
    if np.any(np.abs(lags[list(OFFSETS)] - np.asarray(OFFSETS) * .5) > .10):
        raise ValueError(f"Selected timestamps differ from Figure 4 horizons: {lags[list(OFFSETS)]}")
    if reference is not None:
        for frame, ref in zip(frames, reference):
            if any(str(frame[key]) != str(ref[key]) for key in ("log_name", "token", "timestamp")):
                raise ValueError("Scene manifest does not match the raw log window")
    return lags


def anchor_to_future_ego(future_pose):
    """Invert a logged planar NAVSIM pose (x, y, heading) expressed at the anchor."""
    x, y, yaw = future_pose
    c, s = np.cos(yaw), np.sin(yaw)
    transform = np.eye(4)
    transform[:2, :2] = [[c, s], [-s, c]]
    transform[:2, 3] = -transform[:2, :2] @ [x, y]
    return transform


def native_path(trajectory, anchor_to_native):
    """Transform the current ego origin and metric plan to one future grid."""
    poses = np.asarray(trajectory)
    transform = np.asarray(anchor_to_native)
    if poses.shape != (8, 3) or transform.shape != (4, 4):
        raise ValueError("Expected eight (x,y,heading) poses and a 4x4 rigid transform")
    if not np.isfinite(poses).all() or not np.isfinite(transform).all():
        raise ValueError("Plan and coordinate transform must be finite")
    points = np.zeros((9, 4))
    points[1:, :2] = poses[:, :2]
    points[:, 3] = 1
    return (points @ transform.T)[:, :3]


@dataclass
class Horizon:
    target: np.ndarray
    forecast: np.ndarray
    anchor_to_native: np.ndarray


@dataclass
class Case:
    horizons: list[Horizon]
    target_path: np.ndarray
    predicted_path: np.ndarray
    scene: object


def clipped_path(points, lower, upper):
    """Clip each line segment to the grid before the 3-D camera projection."""
    pieces = []
    for start, end in zip(points, points[1:]):
        delta = end - start
        moving = np.abs(delta) > 1e-10
        if np.any((~moving) & ((start < lower) | (start > upper))):
            continue
        crossings = np.stack((lower[moving] - start[moving], upper[moving] - start[moving])) / delta[moving]
        enter = max(0., crossings.min(axis=0).max(initial=0.))
        leave = min(1., crossings.max(axis=0).min(initial=1.))
        if enter <= leave:
            a, b = start + enter * delta, start + leave * delta
            if not pieces or not np.allclose(pieces[-1], a):
                pieces.extend(([np.nan] * 3, a))
            pieces.append(b)
    return np.asarray(pieces).reshape(-1, 3)


def draw_native(ax, labels, bounds, gt, prediction=None):
    labels = np.asarray(labels)
    lower, upper = np.asarray(bounds[:3]), np.asarray(bounds[3:])
    occupied = np.argwhere((labels >= 0) & (labels < len(COLORS)))
    if len(occupied):
        xyz = lower + (occupied + .5) * (upper - lower) / labels.shape
        ax.scatter(*xyz.T, c=COLORS[labels[tuple(occupied.T)].astype(int)],
                   marker="s", s=0.48, linewidths=0, depthshade=False, rasterized=True, zorder=1)
    if prediction is not None:
        ax.plot(*clipped_path(prediction, lower, upper).T, color=PRED_COLOR, lw=1.3, zorder=2)
    ax.plot(*clipped_path(gt, lower, upper).T, color=GT_COLOR, ls="--", lw=1, zorder=3)
    if np.all((lower <= gt[0]) & (gt[0] <= upper)):
        ax.plot(*gt[:1].T, marker="D", color=EGO_COLOR, markersize=2.7, zorder=4)
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(lower[2], upper[2]))
    ax.set_box_aspect(upper - lower, zoom=1.18)
    ax.view_init(elev=ELEVATION, azim=AZIMUTH)
    ax.set_axis_off()


def draw_navsim(ax, case):
    from navsim.common.dataclasses import Trajectory
    from navsim.visualization.bev import add_configured_bev_on_ax, add_trajectory_to_bev_ax
    from navsim.visualization.config import TRAJECTORY_CONFIG
    from navsim.visualization.plots import configure_ax, configure_bev_ax

    scene = case.scene
    current = scene.frames[scene.scene_metadata.num_history_frames - 1]
    add_configured_bev_on_ax(ax, scene.map_api, current)
    for poses, kind, color in ((case.target_path, "human", NAV_GT_COLOR),
                               (case.predicted_path, "agent", NAV_PRED_COLOR)):
        style = dict(TRAJECTORY_CONFIG[kind], line_color=color, line_width=1.3, marker_size=2.8)
        add_trajectory_to_bev_ax(ax, Trajectory(poses=poses), style)
    configure_bev_ax(ax)
    xy = np.vstack(([0, 0], case.target_path[:, :2], case.predicted_path[:, :2]))
    center = (xy.max(axis=0) + xy.min(axis=0)) * .5
    half_width = max(13., np.ptp(xy, axis=0).max() * .5 + 6.)
    # NAVSIM plots (left, forward) with the first axis inverted.
    ax.set_xlim(center[1] + half_width, center[1] - half_width)
    ax.set_ylim(center[0] - half_width, center[0] + half_width)
    configure_ax(ax)


def render_comparison(cases, bounds, output, *, map_drawer=draw_navsim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if len(cases) != len(CASES) or any(len(row.horizons) != len(OFFSETS) for row in cases):
        raise ValueError("Figure 4 requires three cases with three GT/forecast pairs each")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    text_style = {"fontfamily": "serif"}
    legend_style = {"frameon": False, "prop": {"family": "serif", "size": 9}}
    fig = plt.figure(figsize=(14, 7.8), facecolor="white")
    try:
        grid = fig.add_gridspec(8, 7, height_ratios=[.27, .19, 1, .19, 1, .19, 1, .62],
            width_ratios=[1] * 6 + [1.07], left=.015, right=.985, top=.99, bottom=.01, wspace=.015, hspace=.015)
        for j, offset in enumerate(OFFSETS):
            header = fig.add_subplot(grid[0, j * 2:j * 2 + 2])
            header.set_axis_off()
            header.text(.5, .82, f"{offset // 2} s", ha="center", va="center", weight="bold", **text_style)
            for x, title in ((.25, "GT"), (.75, "WAM Forecast")):
                header.text(x, .23, title, ha="center", va="center", fontsize=9, **text_style)
        header = fig.add_subplot(grid[0, 6])
        header.set_axis_off()
        header.text(.5, .5, "NAVSIM\ntrajectory", ha="center", va="center", weight="bold", **text_style)
        for row, case in enumerate(cases):
            title_ax = fig.add_subplot(grid[2 * row + 1, :])
            title_ax.set_axis_off()
            title_ax.text(0, .4, CASES[row], va="center", weight="bold", **text_style)
            for j, horizon in enumerate(case.horizons):
                gt = native_path(case.target_path, horizon.anchor_to_native)
                prediction = native_path(case.predicted_path, horizon.anchor_to_native)
                for side, labels in enumerate((horizon.target, horizon.forecast)):
                    ax = fig.add_subplot(grid[2 * row + 2, 2 * j + side], projection="3d", computed_zorder=False)
                    draw_native(ax, labels, bounds, gt, prediction if side else None)
            map_drawer(fig.add_subplot(grid[2 * row + 2, 6]), case)
        legend_ax = fig.add_subplot(grid[-1, :])
        legend_ax.set_axis_off()
        # Matplotlib fills columns first. Transpose the paper's two displayed rows.
        class_order = np.array([0, 1, 8, 9, 3, 2, 4, 5, 6, 7]).reshape(2, 5).T.ravel()
        semantic = [Patch(color=COLORS[i], label=CLASS_NAMES[i]) for i in class_order]
        legend_ax.add_artist(legend_ax.legend(handles=semantic, ncol=5, loc="upper center",
                                              columnspacing=2.8, **legend_style))
        paths = [Line2D([], [], ls="", label="3D views"),
                 Line2D([], [], color=PRED_COLOR, label="Prediction (W1/A2)"),
                 Line2D([], [], color=GT_COLOR, ls="--", label="GT trajectory"),
                 Line2D([], [], color=EGO_COLOR, marker="D", ls="", label="Current ego position")]
        legend_ax.add_artist(legend_ax.legend(handles=paths, ncol=4, loc="center",
                                              bbox_to_anchor=(.5, .32), **legend_style))
        nav_paths = [Line2D([], [], ls="", label="NAVSIM"),
                     Line2D([], [], color=NAV_GT_COLOR, marker="o", label="GT trajectory"),
                     Line2D([], [], color=NAV_PRED_COLOR, marker="o", label="GaLaDrive")]
        legend_ax.legend(handles=nav_paths, ncol=3, loc="center", bbox_to_anchor=(.5, .06), **legend_style)
        for ext in ("png", "pdf"):
            fig.savefig(output / f"figure4.{ext}", dpi=200)
    finally:
        plt.close(fig)


def build_case(dataset, index, reference, model, decoder, seed):
    import torch
    from navsim.common.dataclasses import Scene, SensorConfig
    from galadrive.data.cameras import lidar_to_ego
    from galadrive.evaluation.sampling import sample_key

    row, all_frames, anchor, frames = dataset._window(index)
    lags = check_window(frames, reference)
    batch = dataset[index]
    with torch.inference_mode():
        result = model.predict(
            images=batch["images"][None], projection_matrices=batch["lidar2img"][None],
            image_wh=batch["image_wh"][None], ego_state=batch["ego_state"][None],
            navigation_command=batch["command"][None], seed=seed,
            sample_keys=[sample_key(row["log_name"], row["token"])], decode_world=True,
        )
    predicted_path = result["trajectory"][0].detach().float().cpu().numpy()
    gt_path = batch["future_trajectory"].numpy()
    gaussians = result["future_gaussians"]
    horizons, metadata = [], []
    for offset in OFFSETS:
        frame = frames[offset]
        transform = anchor_to_future_ego(gt_path[offset - 1])
        if dataset.preprocessing["coordinate_frame"] == "lidar":
            transform = np.linalg.solve(lidar_to_ego(frame), transform)
        attrs = {key: value[:, offset - 1] for key, value in gaussians.items()}
        forecast = decoder(attrs)[0].cpu().numpy()
        gt = batch["future_occupancy_gt"][offset - 1].numpy()
        if forecast.shape != gt.shape:
            raise ValueError(f"Prediction and GT grids differ for {frame['token']}")
        horizons.append(Horizon(gt, forecast, transform))
        metadata.append(dict(offset=offset, token=str(frame["token"]), elapsed_s=float(lags[offset]),
                             anchor_to_native=transform.tolist()))
    first = max(0, anchor + 1 - dataset.available_history_frames)
    scene = Scene.from_scene_dict_list(all_frames[first:anchor + 9], dataset.sensor_root,
                                        anchor + 1 - first, 8, SensorConfig.build_no_sensors())
    return Case(horizons, gt_path, predicted_path, scene), dict(
        log_name=row["log_name"], token=row["token"], timestamp_us=int(frames[0]["timestamp"]),
        horizons=metadata,
    )


def generate_figure4(options, *, tokens, manifest_path, output):
    import torch
    from galadrive.config import load_config, load_data_config
    from galadrive.data.future_occupancy import dataset_kwargs, OccupancyEvaluationDataset
    from galadrive.evaluation.occupancy import GaussianOccupancyDecoder, validate_dataset_recipe
    from galadrive.models.galadrive import GaLaDrive

    model_config = load_config(options["model_config"])
    data = load_data_config(options.get("data_config") or model_config["data_config"])
    dataset = OccupancyEvaluationDataset(**dataset_kwargs(data, "val_windows"), include_camera_mask=False)
    selected = figure_windows(dataset.records, tokens=tokens, manifest_path=manifest_path)
    device = torch.device(options.get("device", "cuda"))
    model = GaLaDrive.from_config(options["model_config"], device=device, planning_only=False)
    model.eval()
    validate_dataset_recipe(model, dataset)
    decoder = GaussianOccupancyDecoder(model_config["renderer"], device)
    cases, records = [], []
    seed = int(options.get("seed", 1701))
    for label, (index, reference) in zip(CASES, selected):
        case, record = build_case(dataset, index, reference, model, decoder, seed)
        cases.append(case)
        records.append(dict(scenario=label, **record))
    bounds = model_config["renderer"]["pc_range"]
    render_comparison(cases, bounds, output)
    metadata = dict(world_steps=1, action_steps=2, seed=seed, coordinate_frame=dataset.preprocessing["coordinate_frame"],
                    pc_range=bounds, cases=records)
    (Path(output) / "figure4.json").write_text(json.dumps(metadata, indent=2) + "\n")
