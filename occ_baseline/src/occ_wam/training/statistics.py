"""Training-only WAM normalization from raw-image occupancy posterior means."""
from __future__ import annotations

import json

import torch
from torch.utils.data import DataLoader

from galadrive.config import project_path
from galadrive.statistics import RunningMoments
from galadrive.training.data import dataset_from_config
from galadrive.training.runtime import atomic_save, autocast, file_sha256, fingerprint

from .components import frozen_autoencoder, frozen_perception


@torch.no_grad()
def prepare_statistics(config, model_config, data_config, kind, device):
    if kind != "wam":
        raise ValueError("The occupancy VAE does not require Gaussian attribute statistics; use wam")
    if model_config.get("representation") != "occupancy":
        raise ValueError("OCC statistics require model_config.representation: occupancy")
    settings = config["training"]
    frames = dataset_from_config(data_config, "world_pretrain", frame_only=True)
    loader = DataLoader(frames, batch_size=int(settings.get("statistics_batch_size", 1)),
                        num_workers=int(settings.get("workers", 0)), shuffle=False)
    perception = frozen_perception(model_config, device, data_config)
    autoencoder = frozen_autoencoder(model_config, device, data_config)
    latent = RunningMoments(int(model_config["autoencoder"]["latent_channels"]))
    count = 0
    for batch in loader:
        with torch.autocast(device_type=device.type, enabled=False):
            labels = perception.predict_labels(batch["images"].to(device).float(),
                batch["lidar2img"].to(device).float(), batch["image_wh"].to(device))
        with autocast(device, settings.get("encoding_precision", "bf16")):
            latent.update(autoencoder.encode(labels, sample=False))
        count += len(batch["images"])
        if count % 100 == 0 or count == len(frames):
            print(json.dumps({"event": "statistics", "kind": kind, "frames": count, "total_frames": len(frames)}), flush=True)
    # Read action targets independently: neither image windows nor private caches
    # are needed to compute the official navtrain action moments.
    anchors = dataset_from_config(data_config, "joint_finetune")
    action = RunningMoments(3)
    for index in range(len(anchors)):
        target = anchors.targets(index)
        if not bool(torch.as_tensor(target["valid_mask"]).all()):
            raise ValueError("Action statistics cannot include incomplete future windows")
        action.update(torch.as_tensor(target["future_trajectory"]))
    latent_mean, latent_std = latent.result()
    action_mean, action_std = action.result()
    condition_path = project_path(data_config["paths"]["conditioning_stats"])
    conditioning = json.loads(condition_path.read_text())
    sources = {"train_frames": data_config["indices"]["train_frames"],
               "navtrain": data_config["indices"]["navtrain"],
               "conditioning_stats": condition_path,
               "perception": model_config["checkpoints"]["perception"],
               "autoencoder": model_config["checkpoints"]["autoencoder"]}
    identity = {"data_config": fingerprint(data_config),
                **{name: file_sha256(project_path(path)) for name, path in sources.items()}}
    result = dict(representation="occupancy", posterior="mean", latent_mean=latent_mean,
                  latent_std=latent_std, action_mean=action_mean, action_std=action_std,
                  conditioning_stats=conditioning, ego_mean=torch.tensor(conditioning["feature_mean"]),
                  ego_std=torch.tensor(conditioning["feature_std"]), source_identity=identity,
                  num_frames=count, action_anchors=len(anchors))
    path = project_path(model_config["checkpoints"]["wam_stats"])
    atomic_save(result, path)
    print(json.dumps({"event": "statistics_complete", "kind": kind, "output": str(path)}), flush=True)
