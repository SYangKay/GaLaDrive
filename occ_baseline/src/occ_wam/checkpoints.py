"""Verify occupancy artifact architecture, preprocessing, and source weights."""
from collections.abc import Mapping

from galadrive.config import project_path
from galadrive.training.runtime import file_sha256


def validate_component_metadata(payload, model_config, component, data_config=None):
    """Require compatible metadata before loading tensors into a component.

    ``component`` is perception, autoencoder, world_action, or world_pretrain.
    Data checks are optional for metadata-only inspection; real loaders supply
    the actual data configuration used for training, statistics, or inference.
    """
    stages = {"perception": "perception", "autoencoder": "autoencoder",
              "world_action": "joint_finetune", "world_pretrain": "world_pretrain"}
    if component not in stages:
        raise ValueError(f"Unknown occupancy checkpoint component: {component}")
    if not isinstance(payload, Mapping) or payload.get("stage") != stages[component]:
        raise ValueError(f"Expected a {stages[component]} training checkpoint for {component}")
    architecture = payload.get("model_config")
    if not isinstance(architecture, Mapping) or architecture.get("representation") != "occupancy":
        raise ValueError(f"{component} requires occupancy checkpoint metadata")
    for key in ("perception", "autoencoder"):
        if key not in architecture or key not in model_config or architecture[key] != model_config[key]:
            raise ValueError(f"Checkpoint {component} has different {key} settings")
    if data_config is not None:
        saved_data = payload.get("data_config")
        if not isinstance(saved_data, Mapping):
            raise ValueError(f"Checkpoint {component} is missing data configuration metadata")
        for key in ("preprocessing", "available_history_frames"):
            if saved_data.get(key) != data_config.get(key):
                raise ValueError(f"Checkpoint {component} has different data setting: {key}")


def validate_source_weights(identity, model_config, keys=("perception", "autoencoder"), context="checkpoint"):
    """Reject missing or stale source hashes, even for shape-compatible weights."""
    if not isinstance(identity, Mapping):
        raise ValueError(f"{context} requires source_identity metadata")
    for key in keys:
        saved = identity.get(key)
        if not isinstance(saved, str) or not saved:
            raise ValueError(f"{context} is missing the {key} source hash")
        path = model_config.get("checkpoints", {}).get(key)
        if not path:
            raise ValueError(f"Cannot validate {context}: checkpoints.{key} is missing")
        if file_sha256(project_path(path)) != saved:
            raise ValueError(f"{context} was produced with different {key} weights; use matching artifacts")
