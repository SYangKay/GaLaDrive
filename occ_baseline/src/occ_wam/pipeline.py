"""Current images to occupancy latents and a planned trajectory."""
from contextlib import nullcontext

import torch
from torch import nn

from galadrive.checkpoints import load_payload, load_state, validate_normalization_state
from galadrive.config import inference_preprocessing_matches, load_config
from galadrive.evaluation.sampling import fixed_gaussian_noise
from galadrive.models.world_action import build_world_action_model
from galadrive.models.wam_contract import validate_wam_checkpoint
from .checkpoints import validate_source_weights


class OCCWAM(nn.Module):
    def __init__(self, perception, autoencoder, world_action, *, preprocessing=None,
                 conditioning_stats=None, precision="bf16", world_horizon=8):
        super().__init__()
        if precision not in ("fp32", "bf16"):
            raise ValueError("precision must be fp32 or bf16")
        self.perception = perception
        self.autoencoder = autoencoder
        self.world_action = world_action
        self.preprocessing = preprocessing or {}
        self.conditioning_stats = conditioning_stats
        self.precision = precision
        self.world_horizon = int(world_horizon)
        self.supports_scene_decode = True

    @classmethod
    def from_config(cls, config_path, device="cuda", planning_only=False):
        config = load_config(config_path)
        if config.get("representation") != "occupancy":
            raise ValueError("OCCWAM requires representation: occupancy")
        paths = config["checkpoints"]
        loaded = {key: load_state(paths[key], prefer_ema=key == "world_action") for key in
                  ("perception", "autoencoder", "world_action")}
        for key, stage in (("perception", "perception"), ("autoencoder", "autoencoder"),
                           ("world_action", "joint_finetune")):
            payload = loaded[key][1]
            if payload.get("stage") != stage:
                raise ValueError(f"Expected {stage} checkpoint for {key}")
            saved = payload.get("model_config", {})
            if saved.get("representation") != "occupancy":
                raise ValueError(f"Checkpoint {key} must use occupancy representation")
            for component in ("perception", "autoencoder"):
                if saved.get(component) != config[component]:
                    raise ValueError(f"Checkpoint {key} has different {component} configuration")
        validate_wam_checkpoint(loaded["world_action"][1], config["wam"])
        stats = load_payload(paths["wam_stats"])
        if stats.get("representation") != "occupancy":
            raise ValueError("WAM statistics must belong to the occupancy representation")
        if stats.get("posterior") != "mean":
            raise ValueError("WAM statistics must use the occupancy VAE posterior mean")
        validate_source_weights(stats.get("source_identity"), config, context="WAM statistics")
        validate_source_weights(loaded["autoencoder"][1].get("source_identity"), config,
                                keys=("perception",), context="occupancy VAE")
        validate_source_weights(loaded["world_action"][1].get("source_identity"), config,
                                keys=("perception", "autoencoder", "wam_stats"), context="joint WAM")
        data = load_config(config["data_config"])
        for component in ("perception", "autoencoder", "world_action"):
            saved_data = loaded[component][1].get("data_config", {})
            if not inference_preprocessing_matches(saved_data.get("preprocessing"), data.get("preprocessing")):
                raise ValueError(f"Checkpoint {component} data configuration differs: preprocessing")
            if saved_data.get("available_history_frames") != data.get("available_history_frames"):
                raise ValueError(f"Checkpoint {component} data configuration differs: available_history_frames")
        conditioning = stats.get("conditioning_stats")
        if conditioning is None:
            raise ValueError("OCC WAM statistics require training conditioning statistics")
        from .models.frontend import OCCPerception
        from .models.vae import OccupancyVAE

        perception = OCCPerception(config["perception"])
        autoencoder = OccupancyVAE(config["autoencoder"])
        world_action = build_world_action_model(config["wam"], stats)
        for key, module in (("perception", perception), ("autoencoder", autoencoder),
                            ("world_action", world_action)):
            state = loaded[key][0]
            validate_normalization_state(module, state)
            module.load_state_dict(state, strict=True)
        if planning_only:
            autoencoder.drop_decoder()
        model = cls(perception, autoencoder, world_action, preprocessing=data["preprocessing"],
                    conditioning_stats=conditioning, precision=config.get("precision", "bf16"),
                    world_horizon=config["wam"]["world_horizon"]).to(device).eval()
        model.supports_scene_decode = not planning_only
        return model

    def online_modules(self):
        return (self.perception, *self.autoencoder.online_modules(), self.world_action)

    @torch.inference_mode()
    def predict(self, images, projection_matrices, ego_state, navigation_command, *,
                image_wh=None, seed=1701, sample_keys=None, decode_world=False):
        if self.training:
            raise RuntimeError("Call eval() before inference")
        if decode_world and not self.supports_scene_decode:
            raise RuntimeError("Load with planning_only=False for occupancy decoding")
        if images.ndim != 5 or images.shape[1:3] != (8, 3):
            raise ValueError("Expected current images [B,8,3,H,W]")
        batch = images.shape[0]
        if projection_matrices.shape != (batch, 8, 4, 4):
            raise ValueError("Expected calibrated projections [B,8,4,4]")
        if sample_keys is not None and len(sample_keys) != batch:
            raise ValueError("One sample key is required per input scene")
        device = next(self.parameters()).device
        images, projections = images.to(device), projection_matrices.to(device)
        ego_state, command = ego_state.to(device), navigation_command.to(device)
        if image_wh is None:
            image_wh = images.new_tensor([images.shape[-1], images.shape[-2]]).expand(batch, 8, 2)
        else:
            image_wh = image_wh.to(device)
        with torch.autocast(device_type=device.type, enabled=False):
            occupancy = self.perception.predict_labels(images.float(), projections.float(), image_wh.float())
        context = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if device.type == "cuda" and self.precision == "bf16" else nullcontext())
        with context:
            latent = self.autoencoder.encode(occupancy, sample=False).float()
            world_ref = latent.new_empty((batch, self.world_horizon, *latent.shape[1:]))
            action_ref = latent.new_empty((batch, 8, 3))
            if sample_keys is not None:
                world_noise = fixed_gaussian_noise(world_ref, sample_keys, seed=seed, stream="world")
                action_noise = fixed_gaussian_noise(action_ref, sample_keys, seed=seed, stream="action")
            else:
                generator = torch.Generator(device="cpu").manual_seed(seed)
                world_noise = torch.randn(world_ref.shape, generator=generator).to(device)
                action_noise = torch.randn(action_ref.shape, generator=generator).to(device)
            result = self.world_action.infer(latent, ego_state, command,
                num_world_steps=1, num_action_steps=2, initial_world_noise=world_noise,
                initial_action_noise=action_noise, return_future=decode_world)
            if decode_world:
                result["current_occupancy"] = occupancy
                future = result["future_latents"]
                # Decode one frame at a time to avoid retaining full-horizon class logits.
                labels = [self.autoencoder.decode(frame[None]).argmax(1)[0]
                          for frame in future.flatten(0, 1)]
                result["future_occupancy"] = torch.stack(labels).unflatten(0, future.shape[:2])
        return result
