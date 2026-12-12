"""Compose official NAVSIM configurations and preserve their scoring logic."""

from __future__ import annotations

import csv
import importlib
import json
import os
import subprocess
from pathlib import Path


NAVSIM_COMMIT = "0a380a9063d7162ec93d0f51e9990ebac585f720"
SUMMARY_TOKENS = {
    "average_all_frames", "extended_pdm_score_stage_one", "extended_pdm_score_stage_two",
    "extended_pdm_score_combined",
}
PATH_KEYS = ("navsim_log_path", "original_sensor_path", "synthetic_sensor_path",
             "synthetic_scenes_path", "metric_cache_path")


def read_config(path):
    import yaml

    with Path(path).open() as handle:
        value = yaml.safe_load(os.path.expandvars(handle.read()))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a configuration mapping: {path}")
    return value


def validate_navsim_checkout(root):
    root = Path(root).resolve()
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                            check=True, text=True, capture_output=True)
    if result.stdout.strip() != NAVSIM_COMMIT:
        raise ValueError(f"NAVSIM must be checked out at {NAVSIM_COMMIT}")
    dirty = subprocess.run(["git", "-C", str(root), "diff", "--name-only", "HEAD"],
                           check=True, text=True, capture_output=True)
    if dirty.stdout.strip():
        raise ValueError("NAVSIM has tracked local changes; use an unchanged official checkout")
    return root


def mapping_tokens(mapping):
    original, synthetic = set(), set()
    for now, previous, pairs in mapping:
        original.update((str(now), str(previous)))
        for first, second in pairs:
            synthetic.update((str(first), str(second)))
    if not original or not synthetic:
        raise ValueError("Official Navhard mapping is empty")
    return original, synthetic


def compose_official(config_path, *, cache_metrics=False):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    options = read_config(config_path)
    benchmark = options.get("benchmark")
    if benchmark not in ("navtest", "navhard"):
        raise ValueError("benchmark must be navtest or navhard")
    root = validate_navsim_checkout(options["navsim_root"])
    import navsim

    if root not in Path(navsim.__file__).resolve().parents:
        raise ValueError("Imported NAVSIM does not come from navsim_root")
    data = read_config(options["data_config"]) if options.get("data_config") else {}
    paths = {**data, **data.get("paths", {}), **data.get("evaluation", {}).get(benchmark, {}),
             **options.get("paths", {}), **{key: options[key] for key in PATH_KEYS if key in options}}
    for key, env in (("maps_root", "NUPLAN_MAPS_ROOT"), ("maps_version", "NUPLAN_MAP_VERSION")):
        if key in paths:
            os.environ[env] = str(paths[key])
    output = Path(options.get("output_dir", f"outputs/{benchmark}")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("NAVSIM_EXP_ROOT", str(output.parent))
    os.environ.setdefault("OPENSCENE_DATA_ROOT", str(Path(paths.get("openscene_root", "data")).resolve()))
    split = "navtest" if benchmark == "navtest" else "navhard_two_stage"
    kind = "metric_caching" if cache_metrics else "pdm_scoring"
    name = "default_metric_caching" if cache_metrics else "default_run_pdm_score"
    overrides = [f"train_test_split={split}", f"worker={options.get('worker', 'sequential')}"]
    with initialize_config_dir(config_dir=str(root / "navsim/planning/script/config" / kind), version_base=None):
        cfg = compose(config_name=name, overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.experiment_name = options.get("experiment_name", f"galadrive_{benchmark}")
    cfg.output_dir = str(output)
    for key in PATH_KEYS:
        if key in paths:
            cfg[key] = str(Path(paths[key]).resolve())
    cfg.traffic_agents = "non_reactive" if benchmark == "navtest" else "reactive"
    if benchmark == "navhard":
        originals, synthetic = mapping_tokens(cfg.train_test_split.reactive_all_mapping)
        cfg.train_test_split.scene_filter.tokens = sorted(originals)
        cfg.train_test_split.scene_filter.synthetic_scene_tokens = sorted(synthetic)
        cfg.train_test_split.scene_filter.reactive_synthetic_initial_tokens = sorted(synthetic)
    if cache_metrics:
        cfg.output_dir = str(Path(cfg.metric_cache_path) / "metadata")
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    else:
        cfg.agent = {
            "_target_": options.get("agent_target", "galadrive.evaluation.navsim_agent.GaLaDriveAgent"),
            "model_config": str(Path(options["model_config"]).resolve()),
            "device": options.get("device", "cuda"), "seed": int(options.get("seed", 1701)),
        }
    return options, cfg


def build_scene_loader(cfg, *, sensors=False):
    from hydra.utils import instantiate
    from navsim.common.dataclasses import SensorConfig
    from galadrive.evaluation.navsim_agent import CAMERAS, TokenAwareSceneLoader

    sensor_config = (SensorConfig(**{name: [3] for name in CAMERAS}, lidar_pc=False)
                     if sensors else SensorConfig.build_no_sensors())
    kwargs = dict(data_path=Path(cfg.navsim_log_path), original_sensor_path=Path(cfg.original_sensor_path),
                  scene_filter=instantiate(cfg.train_test_split.scene_filter), sensor_config=sensor_config)
    if cfg.train_test_split.scene_filter.get("include_synthetic_scenes", False):
        kwargs.update(synthetic_sensor_path=Path(cfg.synthetic_sensor_path),
                      synthetic_scenes_path=Path(cfg.synthetic_scenes_path))
    return TokenAwareSceneLoader(**kwargs)


def check_coverage(expected, present, label):
    expected, present = set(expected), set(present)
    missing = expected - present
    if missing:
        raise ValueError(f"{label}: missing {len(missing)} / {len(expected)} required scenes; "
                         f"first tokens: {sorted(missing)[:5]}")


def preflight(options, cfg):
    from navsim.common.dataloader import MetricCacheLoader

    if options["benchmark"] == "navhard":
        first, second = mapping_tokens(cfg.train_test_split.reactive_all_mapping)
        expected = first | second
    else:
        expected = set(cfg.train_test_split.scene_filter.tokens)
    loader = build_scene_loader(cfg)
    check_coverage(expected, loader.tokens, "Raw scene data")
    cache = MetricCacheLoader(Path(cfg.metric_cache_path))
    check_coverage(expected, cache.tokens, "Official metric cache")
    return expected


def summarize_csv(path, expected, benchmark):
    with Path(path).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    scenes = [row for row in rows if row["token"] not in SUMMARY_TOKENS]
    tokens = [row["token"] for row in scenes]
    if len(tokens) != len(set(tokens)):
        raise ValueError("Official result contains duplicate scene tokens")
    check_coverage(expected, tokens, "Official results")
    if set(tokens) - set(expected):
        raise ValueError("Official results contain scenes outside the configured benchmark")
    failed = [row["token"] for row in scenes if row.get("valid", "").lower() != "true"]
    if failed:
        raise ValueError(f"Official evaluation failed for {len(failed)} scenes: {failed[:5]}")
    selected = [row for row in rows if row["token"] in SUMMARY_TOKENS]
    wanted = ({"average_all_frames"} if benchmark == "navtest" else SUMMARY_TOKENS - {"average_all_frames"})
    check_coverage(wanted, [row["token"] for row in selected], "Official summary rows")
    for row in selected:
        if row.get("valid", "").lower() != "true":
            raise ValueError(f"Official aggregation invalid: {row['token']}")
        import math
        if not math.isfinite(float(row["score"])):
            raise ValueError(f"Non-finite official score: {row['token']}")
    return {"benchmark": benchmark, "expected": len(set(expected)), "evaluated": len(scenes),
            "failed": 0, "navsim_commit": NAVSIM_COMMIT, "official_csv": str(Path(path).resolve()),
            "official_summary": selected}


def run(config_path, *, cache_metrics=False):
    from omegaconf import OmegaConf

    options, cfg = compose_official(config_path, cache_metrics=cache_metrics)
    if cache_metrics:
        module = importlib.import_module("navsim.planning.script.run_metric_caching")
        module.main.__wrapped__(cfg)
        return
    expected = preflight(options, cfg)
    output = Path(cfg.output_dir)
    OmegaConf.save(cfg, output / "resolved_navsim_config.yaml")
    previous = set(output.glob("*.csv"))
    module_name = ("run_pdm_score_one_stage" if options["benchmark"] == "navtest" else "run_pdm_score")
    module = importlib.import_module(f"navsim.planning.script.{module_name}")
    from galadrive.evaluation.navsim_agent import install_token_context
    install_token_context()
    module.main.__wrapped__(cfg)
    new_files = set(output.glob("*.csv")) - previous
    if len(new_files) != 1:
        raise RuntimeError(f"Expected one new official result CSV, found {len(new_files)}")
    summary = summarize_csv(new_files.pop(), expected, options["benchmark"])
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
