"""Image-path integration tests without production weights or MMSegmentation."""
import pytest

torch = pytest.importorskip("torch")
from torch import nn
import yaml

from galadrive.models.galadrive import GaLaDrive


class Perception(nn.Module):
    def __init__(self):
        super().__init__()
        self.marker = nn.Parameter(torch.zeros(()))
        self.calls = 0

    def encode(self, images, projection, image_wh):
        self.calls += 1
        assert projection.shape == (images.shape[0], 8, 4, 4)
        assert image_wh.shape == (images.shape[0], 8, 2)
        return {"means": images.mean((1, 2, 3, 4))[:, None, None].expand(-1, 2, 3)}


class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decode_calls = 0

    def encode(self, attributes):
        value = attributes["means"][:, :1, :1]
        return value.expand(-1, 512, 32)

    def decode(self, latent):
        self.decode_calls += 1
        return {"means": latent[:, :2, :3]}


class WorldAction(nn.Module):
    def infer(self, latent, ego_state, command, *, num_world_steps, num_action_steps,
              initial_world_noise, initial_action_noise, return_future):
        assert (num_world_steps, num_action_steps) == (1, 2)
        assert ego_state.shape == (latent.shape[0], 42)
        assert command.shape == (latent.shape[0],)
        result = {"trajectory": initial_action_noise + latent[:, :1, :1]}
        if return_future:
            result["future_latents"] = initial_world_noise + latent[:, None]
        return result


def pipeline():
    return GaLaDrive(Perception(), Autoencoder(), WorldAction(), precision="fp32").eval()


def inputs(batch=2):
    images = torch.arange(batch, dtype=torch.float32)[:, None, None, None, None]
    return (images.expand(-1, 8, 3, 4, 4), torch.eye(4).repeat(batch, 8, 1, 1),
            torch.zeros(batch, 42), torch.zeros(batch, dtype=torch.long))


def test_planning_and_optional_decoding_share_the_same_trajectory():
    model = pipeline()
    args = inputs()
    planning = model.predict(*args, sample_keys=["a", "b"])
    assert model.autoencoder.decode_calls == 0
    assert "future_gaussians" not in planning
    visualization = model.predict(*args, sample_keys=["a", "b"], decode_world=True)
    torch.testing.assert_close(planning["trajectory"], visualization["trajectory"], rtol=0, atol=0)
    assert model.perception.calls == 2
    assert model.autoencoder.decode_calls == 1
    assert visualization["future_gaussians"]["means"].shape == (2, 8, 2, 3)


def test_scene_noise_does_not_depend_on_batch_order():
    model = pipeline()
    args = inputs()
    original = model.predict(*args, sample_keys=["a", "b"])["trajectory"]
    permuted = model.predict(*(value.flip(0) for value in args), sample_keys=["b", "a"])["trajectory"]
    single = model.predict(*(value[1:] for value in args), sample_keys=["b"])["trajectory"]
    torch.testing.assert_close(original, permuted.flip(0), rtol=0, atol=0)
    torch.testing.assert_close(original[1:], single, rtol=0, atol=0)


def test_invalid_checkpoint_fails_before_model_allocation(tmp_path, monkeypatch):
    valid = tmp_path / "valid.pt"
    invalid = tmp_path / "invalid.pt"
    torch.save({"model": {"weight": torch.ones(1)}}, valid)
    torch.save({"notes": "not a model"}, invalid)
    config = tmp_path / "model.yaml"
    config.write_text(yaml.safe_dump({"checkpoints": {
        "perception": str(valid), "autoencoder": str(valid), "world_action": str(invalid)}}))

    def unexpected_allocation(*args, **kwargs):
        raise AssertionError("Invalid model assets must be rejected before allocating the model")

    monkeypatch.setattr("galadrive.models.galadrive.GaussianPerception", unexpected_allocation)
    with pytest.raises(ValueError, match="state_dict"):
        GaLaDrive.from_config(config, device="cpu")
