"""Render decoded geometry without changing model outputs."""

from __future__ import annotations

import numpy as np


CLASS_NAMES = ("Other ground/static", "Vehicle", "Bicycle", "Pedestrian", "Traffic cone",
               "Barrier", "Construction-zone/sign", "Generic object", "Road", "Road line")
COLORS = np.array([
    [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40], [148, 103, 189],
    [140, 86, 75], [227, 119, 194], [127, 127, 127], [188, 189, 34], [23, 190, 207],
], dtype=float) / 255
PRED_COLOR, GT_COLOR, EGO_COLOR = "#e65412", "#009e91", "#555555"
ELEVATION, AZIMUTH = 35, -150


def as_numpy(value):
    return value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def unpack_frame(value):
    if isinstance(value, dict):
        return {key: as_numpy(value[key]) for key in ("means", "scales", "rotations", "opacities", "semantics")}
    value = as_numpy(value)
    if value.ndim != 2 or value.shape[1] != 21:
        raise ValueError("Expected one Gaussian frame with shape [N, 21]")
    return dict(means=value[:, :3], scales=value[:, 3:6], rotations=value[:, 6:10],
                opacities=value[:, 10:11], semantics=value[:, 11:21])


def quaternion_matrices(quaternions):
    q = np.asarray(quaternions, dtype=float)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Cannot render a zero quaternion")
    w, x, y, z = (q / norm).T
    return np.stack([
        1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y),
    ], axis=-1).reshape(-1, 3, 3)


def figure_3d(title, pc_range=(-50, -50, -3, 50, 50, 5), *, elevation=ELEVATION, azimuth=AZIMUTH):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(pc_range[0], pc_range[3])
    ax.set_ylim(pc_range[1], pc_range[4])
    ax.set_zlim(pc_range[2], pc_range[5])
    ax.set_box_aspect((pc_range[3]-pc_range[0], pc_range[4]-pc_range[1], pc_range[5]-pc_range[2]))
    ax.view_init(elev=elevation, azim=azimuth)
    ax.set_axis_off()
    ax.set_title(title)
    return fig, ax


def save_figure(fig, path):
    import matplotlib.pyplot as plt
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_gaussians(value, path, *, title="Semantic Gaussians", max_gaussians=4000,
                     opacity_threshold=0.1, radius=1.0, pc_range=(-50, -50, -3, 50, 50, 5)):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    attrs = unpack_frame(value)
    if max_gaussians < 0 or not 0 <= opacity_threshold <= 1 or radius <= 0:
        raise ValueError("Invalid Gaussian display settings")
    if any(not np.isfinite(value).all() for value in attrs.values()) or np.any(attrs["scales"] <= 0):
        raise ValueError("Gaussian attributes must be finite with positive scales")
    opacity = attrs["opacities"].reshape(-1)
    selected = np.flatnonzero(opacity >= opacity_threshold)
    if max_gaussians and len(selected) > max_gaussians:
        selected = selected[np.argsort(opacity[selected], kind="stable")[-max_gaussians:]]
    fig, ax = figure_3d(title, pc_range)
    if len(selected):
        # Shared low-resolution ellipsoid mesh keeps rendering practical at 28,800 slots.
        latitude = np.linspace(-np.pi / 2, np.pi / 2, 6)
        longitude = np.linspace(0, 2 * np.pi, 9)
        lat, lon = np.meshgrid(latitude, longitude, indexing="ij")
        unit = np.stack((np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)), axis=-1)
        faces = []
        for i in range(len(latitude)-1):
            for j in range(len(longitude)-1):
                faces.append([unit[i,j], unit[i+1,j], unit[i+1,j+1], unit[i,j+1]])
        faces = np.asarray(faces)
        local = faces[None] * attrs["scales"][selected, None, None, :] * radius
        rotation = quaternion_matrices(attrs["rotations"][selected])
        vertices = np.einsum("nfcj,nij->nfci", local, rotation) + attrs["means"][selected, None, None, :]
        labels = attrs["semantics"][selected].argmax(axis=-1)
        rgba = np.column_stack((COLORS[labels], opacity[selected]))
        collection = Poly3DCollection(vertices.reshape(-1,4,3), linewidths=0,
                                      facecolors=np.repeat(rgba, len(faces), axis=0))
        ax.add_collection3d(collection)
    save_figure(fig, path)
    return {"total_gaussians": len(opacity), "displayed_gaussians": len(selected),
            "opacity_threshold": opacity_threshold, "radius_standard_deviations": radius}


def occupancy_surface(labels, *, pc_range=(-50, -50, -3, 50, 50, 5)):
    labels = as_numpy(labels)
    if labels.ndim != 3:
        raise ValueError("Occupancy labels must have shape [X, Y, Z]")
    occupied = (labels >= 0) & (labels < 10)
    spacing = (np.asarray(pc_range[3:]) - np.asarray(pc_range[:3])) / labels.shape
    corners = np.array([
        [[0,0,0],[0,1,0],[0,1,1],[0,0,1]], [[1,0,0],[1,0,1],[1,1,1],[1,1,0]],
        [[0,0,0],[0,0,1],[1,0,1],[1,0,0]], [[0,1,0],[1,1,0],[1,1,1],[0,1,1]],
        [[0,0,0],[1,0,0],[1,1,0],[0,1,0]], [[0,0,1],[0,1,1],[1,1,1],[1,0,1]],
    ])
    vertices, classes = [], []
    for axis in range(3):
        for direction in (-1, 1):
            neighbor = np.roll(occupied, -direction, axis=axis)
            boundary = [slice(None)] * 3
            boundary[axis] = -1 if direction > 0 else 0
            neighbor[tuple(boundary)] = False
            cells = np.argwhere(occupied & ~neighbor)
            if len(cells):
                face = axis * 2 + (direction > 0)
                vertices.append((cells[:,None,:] + corners[face]) * spacing + np.asarray(pc_range[:3]))
                classes.append(labels[tuple(cells.T)].astype(int))
    if not vertices:
        return np.empty((0,4,3)), np.empty(0, dtype=int)
    return np.concatenate(vertices), np.concatenate(classes)


def render_occupancy(labels, path, *, title="Semantic occupancy", pc_range=(-50, -50, -3, 50, 50, 5)):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    vertices, classes = occupancy_surface(labels, pc_range=pc_range)
    fig, ax = figure_3d(title, pc_range)
    if len(vertices):
        ax.add_collection3d(Poly3DCollection(vertices, facecolors=COLORS[classes], linewidths=0))
    save_figure(fig, path)


def save_gif(paths, destination, duration_ms=500):
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as source:
            images.append(source.convert("RGB"))
    if not images:
        raise ValueError("No rendered frames to animate")
    images[0].save(destination, save_all=True, append_images=images[1:], duration=duration_ms, loop=0)


def render_trajectory(prediction, target, path, *, prediction_label="GaLaDrive W1/A2"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    trajectories = [(as_numpy(prediction), prediction_label, PRED_COLOR, "-")]
    if target is not None:
        trajectories.append((as_numpy(target), "GT trajectory", GT_COLOR, "--"))
    fig, ax = plt.subplots(figsize=(7, 7))
    for trajectory, label, color, style in trajectories:
        xy = np.vstack((np.zeros((1, 2)), trajectory[:, :2]))
        ax.plot(-xy[:, 1], xy[:, 0], style, color=color, label=label)
    ax.scatter([0], [0], marker="D", s=30, color=EGO_COLOR, label="Current ego position", zorder=3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("Right (m)")
    ax.set_ylabel("Forward (m)")
    ax.legend()
    save_figure(fig, path)
