"""Image-path integration and representation-boundary checks."""
import pytest
import torch
from torch import nn
import yaml

from occ_wam.pipeline import OCCWAM


class Perception(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))

    def predict_labels(self, images, projection, image_wh):
        assert projection.shape == (len(images), 8, 4, 4)
        return images[:, 0, 0, 0, 0].long()[:, None, None, None].expand(-1, 2, 2, 2)


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode_calls = 0

    def encode(self, labels, sample):
        assert sample is False
        return labels[:, 0, 0, 0].float()[:, None, None].expand(-1, 4, 8)

    def decode(self, latent):
        self.decode_calls += 1
        return torch.zeros(len(latent), 11, 2, 2, 2)

    def online_modules(self):
        return ()


class WAM(nn.Module):
    def infer(self, latent, ego_state, command, *, num_world_steps, num_action_steps,
              initial_world_noise, initial_action_noise, return_future):
        assert (num_world_steps, num_action_steps) == (1, 2)
        assert initial_world_noise.shape == (len(latent), 8, 4, 8)
        output = {"trajectory": initial_action_noise + latent[:, :1, :1]}
        if return_future:
            output["future_latents"] = initial_world_noise + latent[:, None]
        return output


def inputs():
    image = torch.arange(2).float()[:, None, None, None, None].expand(-1, 8, 3, 4, 4)
    return image, torch.eye(4).repeat(2, 8, 1, 1), torch.zeros(2, 42), torch.zeros(2).long()


def test_current_images_and_mean_latents_without_decoder_on_planning_path():
    model = OCCWAM(Perception(), VAE(), WAM(), precision="fp32").eval()
    args = inputs()
    result = model.predict(*args, sample_keys=["first", "second"])
    assert model.autoencoder.decode_calls == 0
    decoded = model.predict(*args, sample_keys=["first", "second"], decode_world=True)
    torch.testing.assert_close(result["trajectory"], decoded["trajectory"], rtol=0, atol=0)
    assert decoded["future_occupancy"].shape == (2, 8, 2, 2, 2)
    assert model.autoencoder.decode_calls == 16
    single = model.predict(*(a[1:] for a in args), sample_keys=["second"])
    torch.testing.assert_close(result["trajectory"][1:], single["trajectory"], rtol=0, atol=0)
    model.supports_scene_decode = False
    with pytest.raises(RuntimeError, match="planning_only"):
        model.predict(*args, decode_world=True)


def test_gaussian_weights_cannot_enter_occupancy_pipeline(tmp_path):
    checkpoint = tmp_path / "gaussian.pt"
    torch.save({"model": {"weight": torch.zeros(1)}, "stage": "perception",
                "model_config": {"representation": "gaussian"}}, checkpoint)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"representation": "occupancy", "checkpoints":
        {key: str(checkpoint) for key in ("perception", "autoencoder", "world_action")}}))
    with pytest.raises(ValueError, match="must use occupancy"):
        OCCWAM.from_config(config, device="cpu")


def test_actual_frontend_vae_and_shared_wam_connect_end_to_end():
    from torch.nn import functional as F
    from occ_wam.models.frontend import OCCPerception
    from occ_wam.models.vae import OccupancyVAE
    from galadrive.models.world_action import build_world_action_model

    class ImageFeatures(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3, 4, 1)

        def forward(self, image):
            feature = self.conv(image)
            return [F.avg_pool2d(feature, 16), F.avg_pool2d(feature, 32)]

    perception = OCCPerception(dict(image_hw=[32, 64], num_cams=8,
        image_feature_channels=[4, 4], image_channels=4, context_channels=2,
        bev_channels=4, head_channels=4, depth_bounds=[1, 5, 1],
        pc_range=[0, 0, 0, 8, 8, 6], grid_shape=[16, 16, 2]), backbone=ImageFeatures())
    vae = OccupancyVAE(dict(grid_shape=[16, 16, 2], embedding_dim=2,
        base_channels=8, channel_multipliers=[1, 2, 4, 8], num_res_blocks=1,
        latent_channels=4, attention_resolutions=[]))
    wam_config = dict(latent_dim=4, num_latents=4, world_horizon=8,
        action_horizon=8, action_dim=3, world_hidden_dim=16, action_hidden_dim=16,
        num_layers=1, num_heads=2, head_dim=8, ego_input_dim=42,
        ego_context_dim=8, ego_context_tokens=2, driving_command_classes=5,
        history_frames=0, gradient_checkpointing=False)
    stats = dict(latent_mean=torch.zeros(4), latent_std=torch.ones(4),
                 action_mean=torch.zeros(3), action_std=torch.ones(3))
    wam = build_world_action_model(wam_config, stats)
    model = OCCWAM(perception, vae, wam, precision="fp32").eval()
    images = torch.randn(1, 8, 3, 32, 64)
    projections = torch.eye(4).repeat(1, 8, 1, 1)
    projections[:, :, 0, 0] = projections[:, :, 1, 1] = 32
    result = model.predict(images, projections, torch.zeros(1, 42),
                           torch.zeros(1, dtype=torch.long), sample_keys=["scene"], decode_world=True)
    assert result["trajectory"].shape == (1, 8, 3)
    assert torch.isfinite(result["trajectory"]).all()
    assert result["future_latents"].shape == (1, 8, 4, 4)
    assert result["future_occupancy"].shape == (1, 8, 16, 16, 2)
    assert result["future_occupancy"].min() >= 0 and result["future_occupancy"].max() < 11
