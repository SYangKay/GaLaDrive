"""Training-only normalization computed from raw images and target windows."""
from __future__ import annotations

import json

import torch
from torch.utils.data import DataLoader

from galadrive.config import project_path
from galadrive.models.gaussian_ae import GaussianStatsAccumulator, GaussianSchema
from galadrive.statistics import RunningMoments
from .components import autocast, dataset_from_config, frozen_autoencoder, frozen_perception
from .runtime import atomic_save, file_sha256


@torch.no_grad()
def prepare_statistics(config, model_config, data_config, kind, device):
    if kind not in ("gaussian", "wam"):
        raise ValueError("Statistics kind must be gaussian or wam")
    stage = "autoencoder" if kind == "gaussian" else "world_pretrain"
    data = dataset_from_config(data_config, stage, frame_only=True)
    settings = config["training"]
    loader = DataLoader(data, batch_size=int(settings.get("statistics_batch_size", 1)),
                        num_workers=int(settings.get("workers", 0)), shuffle=False)
    perception = frozen_perception(model_config, device)
    autoencoder = frozen_autoencoder(model_config, device) if kind == "wam" else None
    gaussian = GaussianStatsAccumulator(GaussianSchema(num_gaussians=model_config["autoencoder"]["num_gaussians"]))
    latent = RunningMoments(model_config["autoencoder"]["latent_dim"])
    frames = 0
    for batch in loader:
        attrs = perception.encode(batch["images"].to(device), batch["lidar2img"].to(device), batch["image_wh"].to(device))
        if kind == "gaussian":
            gaussian.update(attrs)
        else:
            with autocast(device, settings.get("encoding_precision", "bf16")):
                latent.update(autoencoder.encode(attrs))
        frames += len(batch["images"])
        if frames % 100 == 0 or frames == len(data):
            print(json.dumps({"event": "statistics", "kind": kind, "frames": frames, "total_frames": len(data)}), flush=True)
    identity = {"train_frames": file_sha256(project_path(data_config["indices"]["train_frames"])),
                "perception": file_sha256(project_path(model_config["checkpoints"]["perception"]))}
    if kind == "gaussian":
        result = gaussian.state_dict()
        result.update(num_frames=frames, source_identity=identity)
        path = model_config["checkpoints"]["gaussian_stats"]
    else:
        # Action moments use only official navtrain targets, independently of world windows.
        action_data = dataset_from_config(data_config, "joint_finetune")
        action = RunningMoments(3)
        for index in range(len(action_data)):
            if not hasattr(action_data, "targets"):
                raise RuntimeError("RawWindowDataset must expose targets(index) for image-free target statistics")
            target = action_data.targets(index)
            if not bool(torch.as_tensor(target["valid_mask"]).all()):
                raise ValueError("Action statistics cannot include incomplete target windows")
            action.update(torch.as_tensor(target["future_trajectory"]))
        latent_mean, latent_std = latent.result()
        action_mean, action_std = action.result()
        condition = json.loads(project_path(data_config["paths"]["conditioning_stats"]).read_text())
        identity.update(autoencoder=file_sha256(project_path(model_config["checkpoints"]["autoencoder"])),
                        navtrain=file_sha256(project_path(data_config["indices"]["navtrain"])),
                        conditioning_stats=file_sha256(project_path(data_config["paths"]["conditioning_stats"])))
        result = dict(latent_mean=latent_mean, latent_std=latent_std, action_mean=action_mean,
                      action_std=action_std, conditioning_stats=condition,
                      ego_mean=torch.tensor(condition["feature_mean"]),
                      ego_std=torch.tensor(condition["feature_std"]),
                      source_identity=identity, num_frames=frames, action_anchors=len(action_data))
        path = model_config["checkpoints"]["wam_stats"]
    atomic_save(result, project_path(path))
    print(json.dumps({"event": "statistics_complete", "kind": kind, "output": str(path)}), flush=True)
