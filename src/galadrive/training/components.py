"""Build the four stages from explicit weights and raw-data contracts."""
from __future__ import annotations

import json

import torch
from torch import nn

from .runtime import autocast, build_optimizer
from .data import dataset_from_config
from galadrive.config import project_path
from galadrive.checkpoints import load_state, validate_normalization_state
from galadrive.models.gaussian_ae import GaussianAE, GaussianAELoss
from galadrive.models.perception import GaussianPerception, GaussianRenderer, build_loss, load_opus_r50_fpn
from galadrive.models.world_dit import build_world_model
from galadrive.models.world_action import build_world_action_model
from galadrive.models.wam_contract import validate_wam_checkpoint


def load_statistics(path):
    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}; run the documented train --prepare-stats command")
    return json.loads(path.read_text()) if path.suffix == ".json" else torch.load(path, map_location="cpu", weights_only=False)


def frozen_perception(model_config, device):
    model = GaussianPerception(model_config["perception"])
    state, _ = load_state(model_config["checkpoints"]["perception"], prefer_ema=False)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


def frozen_autoencoder(model_config, device):
    statistics = load_statistics(model_config["checkpoints"]["gaussian_stats"])
    model = GaussianAE(model_config["autoencoder"], statistics)
    state, _ = load_state(model_config["checkpoints"]["autoencoder"], prefer_ema=False)
    validate_normalization_state(model, state)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)


class Stage:
    def __init__(self, config, model_config, device, *, resume=False):
        self.config, self.model_config, self.device = config, model_config, device
        self.kind = config["stage"]
        self.perception = self.autoencoder = self.renderer = self.criterion = None
        self.statistics = None
        if self.kind == "perception":
            self.model = GaussianPerception(model_config["perception"]).to(device)
            if not resume:
                opus = config.get("opus_checkpoint")
                if not opus:
                    raise ValueError("Perception training requires the documented OPUS R50-FPN initialization")
                load_opus_r50_fpn(self.model, project_path(opus))
            self.renderer = GaussianRenderer(model_config["renderer"]).to(device)
            self.set_loss(config.get("loss", {}))
        elif self.kind == "autoencoder":
            self.perception = frozen_perception(model_config, device)
            self.statistics = load_statistics(model_config["checkpoints"]["gaussian_stats"])
            self.model = GaussianAE(model_config["autoencoder"], self.statistics).to(device)
            self.criterion = GaussianAELoss(config.get("loss"), self.model.schema).to(device)
        elif self.kind in ("world_pretrain", "joint_finetune"):
            self.perception = frozen_perception(model_config, device)
            self.autoencoder = frozen_autoencoder(model_config, device)
            self.statistics = load_statistics(model_config["checkpoints"]["wam_stats"])
            factory = build_world_model if self.kind == "world_pretrain" else build_world_action_model
            self.model = factory(model_config["wam"], self.statistics).to(device)
            if self.kind == "joint_finetune" and not resume:
                state, saved = load_state(config["init_checkpoint"], prefer_ema=True)
                validate_wam_checkpoint(saved, model_config["wam"], world_only=True,
                                        completed_epochs=int(config.get("expected_world_epochs", 100)))
                self.model.initialize_from_world(state)
        else:
            raise ValueError(f"Unknown training stage {self.kind}")

    def set_loss(self, overrides):
        settings = {**self.model_config["renderer"], **self.model_config.get("perception_loss", {}), **overrides}
        self.criterion, _ = build_loss(settings)
        self.criterion.to(self.device)

    @torch.no_grad()
    def encode_images(self, batch):
        images, cameras, wh = batch["images"], batch["lidar2img"], batch["image_wh"]
        shape = images.shape[:2]
        if images.ndim != 6:
            raise ValueError("WAM training requires [B,9,V,C,H,W] images")
        if shape[1] != 9:
            raise ValueError("WAM training requires current plus eight future frames")
        images = images.flatten(0, 1)
        cameras, wh = cameras.flatten(0, 1), wh.flatten(0, 1)
        chunk = int(self.config["training"].get("encoder_chunk_size", 1))
        output = []
        for start in range(0, len(images), chunk):
            attrs = self.perception.encode(images[start:start+chunk].float(), cameras[start:start+chunk].float(), wh[start:start+chunk])
            with autocast(self.device, self.config["training"].get("encoding_precision", "bf16")):
                output.append(self.autoencoder.encode(attrs).float())
        return torch.cat(output).unflatten(0, shape)

    def loss(self, train_model, batch):
        if self.kind == "perception":
            prediction = train_model(batch["images"], batch["lidar2img"], batch["image_wh"])
            total, terms, _ = self.criterion(prediction, batch["occ_label"], batch["occ_cam_mask"], self.renderer)
            return {"loss_total": total, **{f"loss_{key}": value for key, value in terms.items()}}
        if self.kind == "autoencoder":
            with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
                target = self.perception.encode(batch["images"].float(), batch["lidar2img"].float(), batch["image_wh"])
            prediction = train_model(target)["reconstruction"]
            values = self.criterion(prediction, target)
            return {"loss_total": values["total"], **{f"loss_{k}": v for k, v in values.items() if k != "total"}}
        if not bool(batch["valid_mask"].all()):
            raise ValueError("The mainline requires eight valid future targets; padded windows are not accepted")
        # The frozen representation is always computed outside the DiT autocast scope.
        with torch.autocast(device_type=self.device.type, enabled=False):
            latents = self.encode_images(batch)
        payload = {"current_latent": latents[:, 0], "future_latents": latents[:, 1:],
                   "ego_state": batch["ego_state"], "driving_command": batch["command"]}
        loss = dict(self.config.get("loss", {}))
        if self.kind == "joint_finetune":
            payload["future_trajectory"] = batch["future_trajectory"]
        return train_model(payload, **loss)
