"""Contracts at the raw images / stochastic VAE / shared WAM boundaries."""
import json

import pytest
import torch

from galadrive.training import engine
from galadrive.training.runtime import file_sha256
from occ_wam.checkpoints import validate_component_metadata, validate_source_weights
from occ_wam.training import components, statistics


class TinyPerception(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.))
        self.seen = 0

    def predict_labels(self, images, cameras, wh):
        self.seen += len(images)
        return images[:, 0, 0, 0, 0].long()[:, None, None, None].expand(-1, 2, 2, 1)


class TinyVAE(torch.nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.))
        self.samples = []

    def encode(self, labels, sample=False):
        self.samples.append(sample)
        values = labels.float().flatten(1).mean(1)[:, None, None].expand(-1, 2, 2)
        return values * self.scale

    def forward(self, labels, sample=True):
        self.samples.append(sample)
        return {"value": labels.float() * self.scale}


class TinyLoss(torch.nn.Module):
    def __init__(self, config=None):
        super().__init__()
        from types import SimpleNamespace
        self.config = SimpleNamespace(ignore_label=255)

    def forward(self, prediction, target, mask):
        self.target, self.mask = target, mask
        return {"total": prediction["value"][mask].square().mean()}


class TinyWorld(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.))
        self.payload = None

    def forward(self, payload, **loss):
        self.payload = payload
        return {"loss_total": payload["future_latents"].square().mean() * self.scale}


def window_batch():
    values = torch.arange(1., 19.).reshape(2, 9, 1, 1, 1, 1)
    return {"images": values.expand(2, 9, 1, 3, 2, 2),
            "lidar2img": torch.eye(4).expand(2, 9, 1, 4, 4),
            "image_wh": torch.tensor([2, 2]).expand(2, 9, 1, 2),
            "ego_state": torch.zeros(2, 42), "command": torch.zeros(2, dtype=torch.long),
            "future_trajectory": torch.zeros(2, 8, 3), "valid_mask": torch.ones(2, 8, dtype=torch.bool)}


def test_world_targets_encode_each_raw_frame_using_posterior_mean(monkeypatch):
    perception, vae, world = TinyPerception(), TinyVAE(), TinyWorld()
    perception.requires_grad_(False).eval()
    vae.requires_grad_(False).eval()
    monkeypatch.setattr(components, "frozen_perception", lambda *a: perception)
    monkeypatch.setattr(components, "frozen_autoencoder", lambda *a: vae)
    monkeypatch.setattr(components, "load_statistics", lambda *a: {})
    monkeypatch.setattr(components, "build_world_model", lambda *a: world)
    monkeypatch.setattr(components, "load_config", lambda path: {})
    config = {"stage": "world_pretrain", "data_config": "unused", "training": {"encoder_chunk_size": 5, "encoding_precision": "fp32"}}
    model_config = {"representation": "occupancy", "checkpoints": {"wam_stats": "unused"}, "wam": {}}
    stage = components.Stage(config, model_config, torch.device("cpu"))
    batch = window_batch()
    losses = stage.loss(world, batch)
    losses["loss_total"].backward()
    assert perception.seen == 18
    assert vae.samples == [False] * 4
    torch.testing.assert_close(world.payload["current_latent"][:, 0, 0], torch.tensor([1., 10.]))
    torch.testing.assert_close(world.payload["future_latents"][:, :, 0, 0], torch.tensor([[2., 3., 4., 5., 6., 7., 8., 9.], [11., 12., 13., 14., 15., 16., 17., 18.]]))
    assert world.scale.grad is not None
    assert perception.scale.grad is vae.scale.grad is None
    assert not world.payload["future_latents"].requires_grad
    batch["valid_mask"][0, -1] = False
    with pytest.raises(ValueError, match="eight future"):
        stage.loss(world, batch)


def test_vae_training_samples_posterior_against_frozen_prediction(monkeypatch):
    perception = TinyPerception().requires_grad_(False).eval()
    monkeypatch.setattr(components, "frozen_perception", lambda *a: perception)
    monkeypatch.setattr(components, "OccupancyVAE", TinyVAE)
    monkeypatch.setattr(components, "OccupancyVAELoss", TinyLoss)
    monkeypatch.setattr(components, "load_config", lambda path: {})
    stage = components.Stage({"stage": "autoencoder", "data_config": "unused", "training": {}},
        {"representation": "occupancy", "autoencoder": {}}, torch.device("cpu"))
    batch = {key: value[:, 0] for key, value in window_batch().items() if key in ("images", "lidar2img", "image_wh")}
    batch["occ_label"] = torch.tensor([0, 255, 10, 1]).reshape(1, 2, 2, 1).repeat(2, 1, 1, 1)
    stage.loss(stage.model, batch)["loss_total"].backward()
    torch.testing.assert_close(stage.criterion.mask, batch["occ_label"] != 255)
    assert stage.criterion.target[0].eq(1).all()
    assert stage.model.samples == [True]
    assert stage.model.scale.grad is not None
    assert perception.scale.grad is None


def test_source_identity_changes_with_data_and_preprocessing(tmp_path):
    index = tmp_path / "frames.jsonl"
    index.write_text("first")
    data = {"paths": {}, "indices": {"train_frames": str(index)}, "preprocessing": {"height": 320}}
    config = {"stage": "perception", "training": {}}
    original = components.source_identity(config, {}, data)
    data["preprocessing"]["height"] = 352
    changed_config = components.source_identity(config, {}, data)
    assert original["data_config"] != changed_config["data_config"]
    assert original["train_frames"] == changed_config["train_frames"]
    index.write_text("second")
    assert components.source_identity(config, {}, data)["train_frames"] != original["train_frames"]


def test_frozen_weights_reject_other_representation_or_encoder_settings(monkeypatch):
    config = {"representation": "occupancy", "perception": {"grid_shape": [200, 200, 16]},
              "autoencoder": {"latent_channels": 64}, "checkpoints": {"perception": "unused"}}
    saved = {"stage": "perception", "model_config": dict(config)}
    calls = []
    def load(path, prefer_ema):
        calls.append(prefer_ema)
        return {"test": torch.zeros(1)}, saved
    monkeypatch.setattr(components, "load_state", load)
    assert "test" in components.component_state(config, "perception")
    assert calls == [False]
    saved["model_config"]["representation"] = "gaussian"
    with pytest.raises(ValueError, match="occupancy checkpoint metadata"):
        components.component_state(config, "perception")
    saved["model_config"] = {**config, "autoencoder": {"latent_channels": 32}}
    with pytest.raises(ValueError, match="different autoencoder"):
        components.component_state(config, "perception")


def test_statistics_reject_stochastic_posterior_artifact(tmp_path):
    path = tmp_path / "stats.pt"
    torch.save({"representation": "occupancy", "posterior": "sample"}, path)
    with pytest.raises(ValueError, match="posterior means"):
        components.load_statistics(path)


@pytest.mark.parametrize("changed", ["perception", "autoencoder"])
def test_statistics_reject_stale_shape_compatible_source_weights(tmp_path, changed):
    paths = {key: tmp_path / f"{key}.pt" for key in ("perception", "autoencoder")}
    for path in paths.values():
        torch.save({"weight": torch.ones(2, 2)}, path)
    model = {"checkpoints": {key: str(path) for key, path in paths.items()}}
    artifact = {"representation": "occupancy", "posterior": "mean",
                "source_identity": {key: file_sha256(path) for key, path in paths.items()}}
    path = tmp_path / "stats.pt"
    torch.save(artifact, path)
    assert components.load_statistics(path, model)["source_identity"] == artifact["source_identity"]
    # Tensor shapes and architecture have not changed, but these statistics
    # describe a different encoder. Loading must fail before WAM construction.
    torch.save({"weight": torch.full((2, 2), 2.)}, paths[changed])
    with pytest.raises(ValueError, match=f"WAM statistics.*different {changed} weights"):
        components.load_statistics(path, model)


@pytest.mark.parametrize("key", ["preprocessing", "available_history_frames"])
def test_frozen_component_rejects_preprocessing_and_history_drift(monkeypatch, key):
    model = {"representation": "occupancy", "perception": {"name": "same"},
             "autoencoder": {"latent_channels": 64}, "checkpoints": {"perception": "unused"}}
    data = {"preprocessing": {"coordinate_frame": "lidar", "image_hw": [320, 608]},
            "available_history_frames": 4}
    payload = {"stage": "perception", "model_config": model, "data_config": data}
    monkeypatch.setattr(components, "load_state", lambda *a, **k: ({}, payload))
    components.component_state(model, "perception", data)
    changed = {**data, key: 3 if key == "available_history_frames" else {"coordinate_frame": "ego", "image_hw": [320, 608]}}
    with pytest.raises(ValueError, match=key):
        components.component_state(model, "perception", changed)
    # Inspection without expected data remains supported by the public helper.
    validate_component_metadata(payload, model, "perception")


def test_source_validation_requires_hash_and_checks_world_statistics(tmp_path):
    path = tmp_path / "wam.pt"
    path.write_bytes(b"original statistics")
    model = {"checkpoints": {"wam_stats": str(path)}}
    identity = {"wam_stats": file_sha256(path)}
    validate_source_weights(identity, model, keys=("wam_stats",), context="World initialization checkpoint")
    with pytest.raises(ValueError, match="missing the wam_stats source hash"):
        validate_source_weights({}, model, keys=("wam_stats",))
    path.write_bytes(b"different statistics")
    with pytest.raises(ValueError, match="World initialization checkpoint.*different wam_stats weights"):
        validate_source_weights(identity, model, keys=("wam_stats",), context="World initialization checkpoint")


def test_autoencoder_checkpoint_rejects_replaced_perception(tmp_path, monkeypatch):
    perception = tmp_path / "perception.pt"
    perception.write_bytes(b"trained frontend A")
    model = {"representation": "occupancy", "perception": {"name": "same architecture"},
             "autoencoder": {"latent_channels": 64},
             "checkpoints": {"perception": str(perception), "autoencoder": "unused"}}
    data = {"preprocessing": {"image_hw": [320, 608]}, "available_history_frames": 4}
    saved = {"stage": "autoencoder", "model_config": model, "data_config": data,
             "source_identity": {"perception": file_sha256(perception)}}
    monkeypatch.setattr(components, "load_state", lambda *a, **k: ({}, saved))
    components.component_state(model, "autoencoder", data)
    perception.write_bytes(b"trained frontend B")
    with pytest.raises(ValueError, match="Autoencoder checkpoint.*different perception weights"):
        components.component_state(model, "autoencoder", data)


def test_running_moments_reexport_preserves_streaming_result():
    from galadrive.statistics import RunningMoments
    from galadrive.models.autoencoder.normalization import RunningMoments as LegacyMoments
    assert RunningMoments is LegacyMoments
    values = torch.tensor([[1., 3.], [4., 5.], [2., 8.], [9., 7.]])
    accumulator = RunningMoments(2)
    accumulator.update(values[:1])
    accumulator.update(values[1:])
    mean, std = accumulator.result()
    torch.testing.assert_close(mean, values.mean(0))
    torch.testing.assert_close(std, values.std(0))


def test_statistics_use_frame_means_and_image_free_navtrain_targets(tmp_path, monkeypatch):
    class Frames(torch.utils.data.Dataset):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            return {"images": torch.full((1, 3, 2, 2), float(index + 1)),
                    "lidar2img": torch.eye(4)[None], "image_wh": torch.tensor([[2, 2]])}

    class Anchors:
        calls = 0

        def __len__(self):
            return 2

        def __getitem__(self, index):
            raise AssertionError("Statistics must not load action-window images")

        def targets(self, index):
            self.calls += 1
            return {"future_trajectory": torch.full((8, 3), float(index)), "valid_mask": torch.ones(8, dtype=torch.bool)}

    anchors, perception, vae = Anchors(), TinyPerception(), TinyVAE()
    calls = []
    def dataset_factory(data, stage, **kwargs):
        calls.append((stage, kwargs))
        return Frames() if kwargs.get("frame_only") else anchors
    monkeypatch.setattr(statistics, "dataset_from_config", dataset_factory)
    monkeypatch.setattr(statistics, "frozen_perception", lambda *a: perception)
    monkeypatch.setattr(statistics, "frozen_autoencoder", lambda *a: vae)
    paths = {}
    for name in ("train_frames", "navtrain", "perception", "autoencoder"):
        path = tmp_path / name
        path.write_text(name)
        paths[name] = str(path)
    condition = tmp_path / "condition.json"
    condition.write_text(json.dumps({"feature_mean": [0.] * 21, "feature_std": [1.] * 21}))
    output = tmp_path / "stats.pt"
    data = {"paths": {"conditioning_stats": str(condition)}, "indices": {key: paths[key] for key in ("train_frames", "navtrain")}}
    model = {"representation": "occupancy", "autoencoder": {"latent_channels": 2},
             "checkpoints": {**{key: paths[key] for key in ("perception", "autoencoder")}, "wam_stats": str(output)}}
    statistics.prepare_statistics({"training": {"statistics_batch_size": 2, "encoding_precision": "fp32"}}, model, data, "wam", torch.device("cpu"))
    saved = torch.load(output, weights_only=False)
    assert saved["representation"] == "occupancy" and saved["posterior"] == "mean"
    assert saved["num_frames"] == perception.seen == 3
    assert saved["action_anchors"] == anchors.calls == 2
    assert vae.samples == [False, False]
    torch.testing.assert_close(saved["latent_mean"], torch.tensor([2., 2.]))
    torch.testing.assert_close(saved["latent_std"], torch.full((2,), (4. / 5.) ** .5))
    torch.testing.assert_close(saved["action_mean"], torch.full((3,), .5))
    assert "conditioning_stats" in saved
    assert calls == [("world_pretrain", {"frame_only": True}), ("joint_finetune", {})]


def test_cli_uses_injected_backend_statistics_without_default_construction(monkeypatch):
    calls = []
    backend = engine.TrainingBackend(None, None, None, None,
        lambda *args: calls.append(args), ("wam",))
    configs = {"run": {"model_config": "model", "data_config": "data", "training": {"device": "cpu"}}, "model": {}, "data": {}}
    monkeypatch.setattr(engine, "load_config", configs.__getitem__)
    monkeypatch.setattr(engine, "default_backend", lambda: pytest.fail("Unexpected default backend construction"))
    engine.main(["--config", "run", "--prepare-stats", "wam"], backend=backend)
    assert len(calls) == 1 and calls[0][3] == "wam"
