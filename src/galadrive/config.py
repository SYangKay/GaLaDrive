"""Explicit YAML configuration and repository-relative paths."""
from pathlib import Path
import os
import yaml


def project_path(value):
    path = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if "$" in str(path):
        raise ValueError(f"Unresolved environment variable in path: {value}")
    return path if path.is_absolute() else Path(__file__).resolve().parents[2] / path


def load_config(path):
    with project_path(path).open(encoding="utf-8") as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError("Configuration must be a YAML mapping")

    def expand(item):
        if isinstance(item, str):
            return os.path.expandvars(item)
        if isinstance(item, dict):
            return {key: expand(child) for key, child in item.items()}
        if isinstance(item, list):
            return [expand(child) for child in item]
        return item
    return expand(value)


def load_data_config(path):
    config = load_config(path)
    config = config.get('data', config)

    def resolve(value):
        if value is None:
            return None
        if isinstance(value, list):
            return [resolve(item) for item in value]
        return str(project_path(value))

    for section in ('paths', 'indices'):
        config[section] = {key: resolve(value) for key, value in config[section].items()}
    return config


def inference_preprocessing_matches(saved, requested):
    """A merged-cloud projection is identical in LiDAR and explicitly coincident ego frames."""
    if saved == requested:
        return True
    if not isinstance(saved, dict) or not isinstance(requested, dict):
        return False
    ego, lidar = (saved, requested) if saved.get("coordinate_frame") == "ego" else (requested, saved)
    if ego.get("coordinate_frame") != "ego" or lidar.get("coordinate_frame") != "lidar":
        return False
    identity = [[int(row == col) for col in range(4)] for row in range(4)]
    if ego.get("lidar_to_ego") != identity:
        return False
    as_lidar = dict(ego, coordinate_frame="lidar")
    if "lidar_to_ego" not in lidar:
        del as_lidar["lidar_to_ego"]
    return as_lidar == lidar
