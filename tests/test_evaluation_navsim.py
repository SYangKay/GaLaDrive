"""Optional integration checks against the installed, pinned official checkout."""

from pathlib import Path

import pytest
import yaml

from galadrive.evaluation.runner import compose_official, mapping_tokens


@pytest.mark.parametrize("benchmark", ("navtest", "navhard"))
@pytest.mark.parametrize("cache_metrics", (False, True))
def test_official_hydra_composition(benchmark, cache_metrics, tmp_path, monkeypatch):
    navsim = pytest.importorskip("navsim")
    root = Path(__file__).resolve().parents[1]
    navsim_root = Path(navsim.__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/eval" / f"{benchmark}.yaml").read_text())
    config.update(navsim_root=str(navsim_root), data_config=str(root / "configs/data.yaml"),
                  model_config=str(root / "configs/model.yaml"), output_dir=str(tmp_path / "out"),
                  metric_cache_path=str(tmp_path / "metric_cache"))
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump(config))
    for name in ("NAVSIM_EXP_ROOT", "OPENSCENE_DATA_ROOT", "NUPLAN_MAPS_ROOT"):
        monkeypatch.setenv(name, str(tmp_path))
    _, cfg = compose_official(path, cache_metrics=cache_metrics)
    if benchmark == "navtest":
        assert cfg.traffic_agents == "non_reactive"
        assert len(cfg.train_test_split.scene_filter.tokens) == 12146
    else:
        first, second = mapping_tokens(cfg.train_test_split.reactive_all_mapping)
        assert cfg.traffic_agents == "reactive"
        assert len(first) == 450 and len(second) == 5462
        assert set(cfg.train_test_split.scene_filter.tokens) == first
        assert set(cfg.train_test_split.scene_filter.reactive_synthetic_initial_tokens) == second
        assert set(cfg.train_test_split.scene_filter.synthetic_scene_tokens) == second
    if not cache_metrics:
        assert cfg.agent._target_ == "galadrive.evaluation.navsim_agent.GaLaDriveAgent"
