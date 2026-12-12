"""OCC-specific stages using the shared raw-data and training interfaces."""
from __future__ import annotations

import json
from functools import partial

import torch

from galadrive.checkpoints import load_state
from galadrive.config import load_config, project_path
from galadrive.models.wam_contract import validate_wam_checkpoint
from galadrive.models.world_action import build_world_action_model
from galadrive.models.world_dit import build_world_model
from galadrive.training.data import dataset_from_config
from galadrive.training.runtime import autocast, build_optimizer, file_sha256, fingerprint

from occ_wam.checkpoints import validate_component_metadata, validate_source_weights
from occ_wam.models.frontend import OCCPerception, load_backbone_weights
from occ_wam.models.vae import OccupancyVAE
from occ_wam.models.losses import OccupancyVAELoss, occupancy_reconstruction_loss


def load_statistics(path, model_config=None):
    path = project_path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}; run train.py --prepare-stats wam")
    result = json.loads(path.read_text()) if path.suffix == ".json" else torch.load(path, map_location="cpu", weights_only=False)
    if result.get("representation") != "occupancy" or result.get("posterior") != "mean":
        raise ValueError("OCC training requires statistics generated from occupancy posterior means")
    if model_config is not None:
        validate_source_weights(result.get("source_identity"), model_config, context="WAM statistics")
    return result


def component_state(model_config, component, data_config=None):
    state, saved = load_state(model_config["checkpoints"][component], prefer_ema=False)
    validate_component_metadata(saved, model_config, component, data_config)
    if component == "autoencoder":
        validate_source_weights(saved.get("source_identity"), model_config, keys=("perception",),
                                context="Autoencoder checkpoint")
    return state


def frozen_perception(model_config, device, data_config=None):
    model = OCCPerception(model_config["perception"])
    model.load_state_dict(component_state(model_config, "perception", data_config), strict=True)
    return model.to(device).eval().requires_grad_(False)


def frozen_autoencoder(model_config, device, data_config=None):
    model = OccupancyVAE(model_config["autoencoder"])
    model.load_state_dict(component_state(model_config, "autoencoder", data_config), strict=True)
    model.drop_decoder()
    return model.to(device).eval().requires_grad_(False)


def source_identity(config, model_config, data_config):
    """Bind a resumed run to data/preprocessing and exact frozen source weights."""
    stage, indices = config["stage"], data_config["indices"]
    index = "navtrain" if stage == "joint_finetune" else "train_windows" if stage == "world_pretrain" else "train_frames"
    sources = {index: indices[index], "conditioning_stats": data_config["paths"].get("conditioning_stats")}
    if int(config["training"].get("validation_every", 0)):
        validation = ("navval" if indices.get("navval") else "val_windows") if stage == "joint_finetune" else "val_windows" if stage == "world_pretrain" else "val_frames"
        sources[validation] = indices[validation]
    if stage == "perception":
        sources["backbone_initialization"] = config.get("backbone_checkpoint")
    else:
        sources["perception"] = model_config["checkpoints"]["perception"]
    if stage in ("world_pretrain", "joint_finetune"):
        sources.update(autoencoder=model_config["checkpoints"]["autoencoder"],
                       wam_stats=model_config["checkpoints"]["wam_stats"])
    if stage == "joint_finetune":
        sources["world_initialization"] = config["init_checkpoint"]
    return {"data_config": fingerprint(data_config),
            **{key: file_sha256(project_path(path)) for key, path in sources.items() if path}}


class Stage:
    """FlashOCC -> framewise VAE -> shared world/action flow matching."""

    def __init__(self, config, model_config, device, *, resume=False):
        if model_config.get("representation") != "occupancy":
            raise ValueError("OCC training requires model_config.representation: occupancy")
        self.config, self.model_config, self.device = config, model_config, device
        self.data_config = load_config(config["data_config"])
        self.kind = config["stage"]
        self.statistics = None
        self.perception = self.autoencoder = self.criterion = None
        if self.kind == "perception":
            self.model = OCCPerception(model_config["perception"]).to(device)
            if not resume and config.get("backbone_checkpoint"):
                load_backbone_weights(self.model, project_path(config["backbone_checkpoint"]))
            self.set_loss(config.get("loss", {}))
        elif self.kind == "autoencoder":
            self.perception = frozen_perception(model_config, device, self.data_config)
            self.model = OccupancyVAE(model_config["autoencoder"]).to(device)
            self.criterion = OccupancyVAELoss(config.get("loss", {})).to(device)
        elif self.kind in ("world_pretrain", "joint_finetune"):
            self.perception = frozen_perception(model_config, device, self.data_config)
            self.autoencoder = frozen_autoencoder(model_config, device, self.data_config)
            self.statistics = load_statistics(model_config["checkpoints"]["wam_stats"], model_config)
            factory = build_world_model if self.kind == "world_pretrain" else build_world_action_model
            self.model = factory(model_config["wam"], self.statistics).to(device)
            if self.kind == "joint_finetune" and not resume:
                state, saved = load_state(config["init_checkpoint"], prefer_ema=True)
                validate_wam_checkpoint(saved, model_config["wam"], world_only=True,
                                        completed_epochs=int(config.get("expected_world_epochs", 100)))
                validate_component_metadata(saved, model_config, "world_pretrain", self.data_config)
                validate_source_weights(saved.get("source_identity"), model_config,
                    keys=("perception", "autoencoder", "wam_stats"), context="World initialization checkpoint")
                self.model.initialize_from_world(state)
        else:
            raise ValueError(f"Unknown training stage {self.kind}")

    def set_loss(self, overrides):
        self.loss_config = {**self.model_config.get("perception_loss", {}), **overrides}
        allowed = {"ce_weight", "lovasz_weight", "ignore_label", "use_camera_mask"}
        if set(self.loss_config) - allowed:
            raise ValueError(f"Unknown occupancy perception loss settings: {sorted(set(self.loss_config) - allowed)}")

    @torch.no_grad()
    def encode_images(self, batch):
        images, cameras, wh = batch["images"], batch["lidar2img"], batch["image_wh"]
        if images.ndim != 6 or images.shape[1] != 9:
            raise ValueError("World training requires raw images [B,9,V,3,H,W]")
        shape = images.shape[:2]
        images, cameras, wh = images.flatten(0, 1), cameras.flatten(0, 1), wh.flatten(0, 1)
        chunk = int(self.config["training"].get("encoder_chunk_size", 1))
        if chunk < 1:
            raise ValueError("encoder_chunk_size must be positive")
        tokens = []
        for start in range(0, len(images), chunk):
            with torch.autocast(device_type=self.device.type, enabled=False):
                labels = self.perception.predict_labels(images[start:start+chunk].float(), cameras[start:start+chunk].float(), wh[start:start+chunk])
            with autocast(self.device, self.config["training"].get("encoding_precision", "bf16")):
                tokens.append(self.autoencoder.encode(labels, sample=False).float())
        return torch.cat(tokens).unflatten(0, shape)

    def loss(self, train_model, batch):
        if self.kind == "perception":
            logits = train_model(batch["images"], batch["lidar2img"], batch["image_wh"])
            settings = self.loss_config
            mask = batch["occ_cam_mask"] if settings.get("use_camera_mask", True) else None
            values = occupancy_reconstruction_loss(logits, batch["occ_label"], mask=mask,
                                                   ignore_label=int(settings.get("ignore_label", 255)))
            total = float(settings.get("ce_weight", 1.)) * values["ce"] + float(settings.get("lovasz_weight", 1.)) * values["lovasz"]
            return {"loss_total": total, "loss_ce": values["ce"], "loss_lovasz": values["lovasz"]}
        if self.kind == "autoencoder":
            with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=False):
                target = self.perception.predict_labels(batch["images"].float(), batch["lidar2img"].float(), batch["image_wh"])
            # Training samples the framewise posterior; WAM uses its mean.
            valid = batch["occ_label"] != self.criterion.config.ignore_label
            values = self.criterion(train_model(target, sample=True), target, mask=valid)
            return {"loss_total": values["total"], **{f"loss_{key}": value for key, value in values.items() if key != "total"}}
        if not bool(batch["valid_mask"].all()):
            raise ValueError("World/action training requires all eight future targets")
        latents = self.encode_images(batch)
        payload = {"current_latent": latents[:, 0], "future_latents": latents[:, 1:],
                   "ego_state": batch["ego_state"], "driving_command": batch["command"]}
        if self.kind == "joint_finetune":
            payload["future_trajectory"] = batch["future_trajectory"]
        return train_model(payload, **self.config.get("loss", {}))


def training_backend():
    from galadrive.training.engine import TrainingBackend
    from .statistics import prepare_statistics
    return TrainingBackend(Stage, partial(dataset_from_config, label_autoencoder=True), source_identity, build_optimizer,
                           prepare_statistics, ("wam",))
