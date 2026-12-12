"""OCC entry-point contracts and preservation of official evaluation splits."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from galadrive.evaluation.runner import compose_official, mapping_tokens


def script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"occ_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_occupancy_visualization_rejects_logits_and_invalid_classes():
    frames = script("visualize").occupancy_frames
    result = {"current_occupancy": np.full((1, 200, 200, 16), 10, dtype=np.uint8),
              "future_occupancy": np.zeros((1, 8, 200, 200, 16), dtype=np.uint8)}
    current, future = frames(result)
    assert current.shape == (200, 200, 16) and future.shape == (8, 200, 200, 16)
    result["current_occupancy"][0, 0, 0, 0] = 255
    with pytest.raises(ValueError, match="labels must be"):
        frames(result)
    result["current_occupancy"] = np.zeros((1, 11, 200, 200, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="integer labels"):
        frames(result)


def test_online_parameters_exclude_decoder_and_deduplicate_shared_weights():
    class Pipeline(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Linear(3, 4)
            self.decoder = torch.nn.Linear(4, 20)
            self.wam = torch.nn.Sequential(self.encoder, torch.nn.Linear(4, 3))

        def online_modules(self):
            return self.encoder, self.wam

    pipeline = Pipeline()
    assert script("benchmark").online_parameter_count(pipeline) == 3*4 + 4 + 4*3 + 3
    assert sum(parameter.numel() for parameter in pipeline.parameters()) > 31


@pytest.mark.parametrize("benchmark", ("navtest", "navhard"))
@pytest.mark.parametrize("custom_agent", (False, True))
def test_official_runner_agent_selection_preserves_protocol(benchmark, custom_agent, tmp_path, monkeypatch):
    navsim = pytest.importorskip("navsim")
    repo = Path(__file__).resolve().parents[2]
    config_root = repo / "occ_baseline" if custom_agent else repo
    config = yaml.safe_load((config_root / "configs/eval" / f"{benchmark}.yaml").read_text())
    config.update(navsim_root=str(Path(navsim.__file__).resolve().parents[1]),
                  model_config=str(config_root / "configs/model.yaml"),
                  data_config=str(config_root / "configs/data.yaml"),
                  output_dir=str(tmp_path / "output"))
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump(config))
    for name in ("NAVSIM_EXP_ROOT", "OPENSCENE_DATA_ROOT", "NUPLAN_MAPS_ROOT"):
        monkeypatch.setenv(name, str(tmp_path))
    _, cfg = compose_official(path)
    assert cfg.agent._target_ == ("occ_wam.evaluation.navsim_agent.OCCWAMAgent" if custom_agent
                                  else "galadrive.evaluation.navsim_agent.GaLaDriveAgent")
    assert cfg.experiment_name == f"{'occ_wam' if custom_agent else 'galadrive'}_{benchmark}"
    assert cfg.agent.model_config == str(Path(config["model_config"]).resolve())
    if benchmark == "navtest":
        assert cfg.traffic_agents == "non_reactive"
        assert len(cfg.train_test_split.scene_filter.tokens) == 12146
    else:
        original, synthetic = mapping_tokens(cfg.train_test_split.reactive_all_mapping)
        assert cfg.traffic_agents == "reactive"
        assert (len(original), len(synthetic)) == (450, 5462)
        assert set(cfg.train_test_split.scene_filter.tokens) == original
        assert set(cfg.train_test_split.scene_filter.synthetic_scene_tokens) == synthetic
        assert set(cfg.train_test_split.scene_filter.reactive_synthetic_initial_tokens) == synthetic
