"""Image-to-trajectory pipeline; decoding is optional for scene visualization."""
from contextlib import nullcontext
import torch
from torch import nn
from galadrive.config import inference_preprocessing_matches, load_config
from galadrive.checkpoints import load_payload, load_state, validate_normalization_state
from .perception import GaussianPerception
from .gaussian_ae import GaussianAE
from .world_action import build_world_action_model
from .wam_contract import validate_wam_checkpoint


class GaLaDrive(nn.Module):
    def __init__(self, perception, autoencoder, world_action, *, preprocessing=None,
                 conditioning_stats=None, precision="bf16"):
        super().__init__()
        self.perception = perception
        self.autoencoder = autoencoder
        self.world_action = world_action
        self.preprocessing = preprocessing or {}
        self.conditioning_stats = conditioning_stats
        self.precision = precision
        self.supports_scene_decode = True

    @classmethod
    def from_config(cls, config_path, device="cuda", planning_only=False):
        config = load_config(config_path)
        paths = config["checkpoints"]
        # Read every required asset before allocating the production model.
        loaded = {key: load_state(paths[key]) for key in
                  ("perception", "autoencoder", "world_action")}
        states = {key: value[0] for key, value in loaded.items()}
        validate_wam_checkpoint(loaded["world_action"][1], config["wam"])
        gaussian_stats = load_payload(paths["gaussian_stats"])
        wam_stats = load_payload(paths["wam_stats"])
        data = load_config(config.get("data_config", "configs/data.yaml"))
        saved_data = loaded["world_action"][1].get("data_config", {})
        if not inference_preprocessing_matches(saved_data.get("preprocessing"), data.get("preprocessing")):
            raise ValueError("Checkpoint data configuration differs: preprocessing")
        if saved_data.get("available_history_frames") != data.get("available_history_frames"):
            raise ValueError("Checkpoint data configuration differs: available_history_frames")
        conditioning = wam_stats.get("conditioning_stats")
        if conditioning is None:
            conditioning = load_payload(data["paths"]["conditioning_stats"])
        perception = GaussianPerception(config["perception"])
        autoencoder = GaussianAE(config["autoencoder"], stats=gaussian_stats)
        world_action = build_world_action_model(config["wam"], wam_stats)
        for key, module in (("perception", perception), ("autoencoder", autoencoder),
                            ("world_action", world_action)):
            validate_normalization_state(module, states[key])
            module.load_state_dict(states[key], strict=True)
        if planning_only:
            for name in ("decoder", "heads", "from_latent"):
                setattr(autoencoder, name, None)
        result = cls(perception, autoencoder, world_action, preprocessing=data["preprocessing"],
                   conditioning_stats=conditioning, precision=config.get("precision", "bf16")).to(device).eval()
        result.supports_scene_decode = not planning_only
        return result

    @torch.inference_mode()
    def predict(self, images, projection_matrices, ego_state, navigation_command, *,
                image_wh=None, seed=1701, sample_keys=None, decode_world=False):
        if self.training:
            raise RuntimeError("Call eval() before inference")
        if decode_world and not self.supports_scene_decode:
            raise RuntimeError("Load the model with planning_only=False for scene decoding")
        if images.ndim != 5 or images.shape[1] != 8:
            raise ValueError("Expected current images [B,8,3,H,W]")
        device = next(self.parameters()).device
        images = images.to(device)
        projection_matrices = projection_matrices.to(device)
        ego_state, navigation_command = ego_state.to(device), navigation_command.to(device)
        if image_wh is None:
            image_wh = images.new_tensor([images.shape[-1], images.shape[-2]]).expand(images.shape[0], 8, 2)
        else:
            image_wh = image_wh.to(device)
        if sample_keys is not None and len(sample_keys) != images.shape[0]:
            raise ValueError("One sample key is required per input scene")
        context = (torch.autocast("cuda", dtype=torch.bfloat16)
                   if device.type == "cuda" and self.precision == "bf16" else nullcontext())
        with torch.autocast(device_type=device.type, enabled=False):
            attributes = self.perception.encode(images.float(), projection_matrices.float(), image_wh.float())
        with context:
            latent = self.autoencoder.encode(attributes).float()
            world_ref = latent.new_empty((images.shape[0], 8, 512, 32))
            action_ref = latent.new_empty((images.shape[0], 8, 3))
            if sample_keys is not None:
                from galadrive.evaluation.sampling import fixed_gaussian_noise
                world_noise = fixed_gaussian_noise(world_ref, sample_keys, seed=seed, stream="world")
                action_noise = fixed_gaussian_noise(action_ref, sample_keys, seed=seed, stream="action")
            else:
                generator = torch.Generator(device="cpu").manual_seed(seed)
                world_noise = torch.randn(world_ref.shape, generator=generator).to(device)
                action_noise = torch.randn(action_ref.shape, generator=generator).to(device)
            result = self.world_action.infer(latent, ego_state, navigation_command,
                num_world_steps=1, num_action_steps=2, initial_world_noise=world_noise,
                initial_action_noise=action_noise, return_future=decode_world)
            if decode_world:
                result["current_gaussians"] = attributes
                future = result["future_latents"]
                decoded = self.autoencoder.decode(future.flatten(0, 1))
                result["future_gaussians"] = {key: value.reshape(future.shape[0], future.shape[1],
                                                                 *value.shape[1:])
                                             for key, value in decoded.items()}
        return result
