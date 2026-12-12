"""Shared raw-image dataset selection for the four training stages."""
from galadrive.config import project_path


def dataset_from_config(data, stage, *, split="train", frame_only=False, label_autoencoder=False):
    from galadrive.data import RawFrameDataset, RawWindowDataset
    paths = data["paths"]
    if split not in ("train", "val"):
        raise ValueError("Training accepts only train/val indices")
    window = not frame_only and stage in ("world_pretrain", "joint_finetune")
    key = ("navtrain" if split == "train" else "navval" if data["indices"].get("navval") else "val_windows") if stage == "joint_finetune" and window else f"{split}_{'windows' if window else 'frames'}"
    index = data["indices"].get(key)
    if not index:
        raise ValueError(f"Missing data.indices.{key}")
    kwargs = dict(index_path=project_path(index), logs_root=project_path(paths["logs_root"]),
                  sensor_root=project_path(paths["sensor_root"]), preprocessing=data["preprocessing"])
    if paths.get("occupancy_root"):
        kwargs["occupancy_root"] = project_path(paths["occupancy_root"])
    if window:
        kwargs.update(conditioning_stats=project_path(data["paths"]["conditioning_stats"]),
                      available_history_frames=data.get("available_history_frames", 4))
        dataset = RawWindowDataset(**kwargs)
    else:
        kwargs["require_occupancy"] = not frame_only and (
            stage == "perception" or (stage == "autoencoder" and label_autoencoder)
        )
        kwargs["include_camera_mask"] = stage == "perception"
        kwargs["augment_photometric"] = stage == "perception" and split == "train" and not frame_only
        kwargs["augmentation_seed"] = int(data.get("augmentation_seed", 1701))
        dataset = RawFrameDataset(**kwargs)
    if split == "train" and stage == "joint_finetune" and window:
        expected = data.get("expected_navtrain_anchors", 85109)
        if len(dataset) != expected:
            raise ValueError(f"Official navtrain expected {expected} anchors, found {len(dataset)}")
    return dataset
