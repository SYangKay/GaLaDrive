"""Measure OCC-WAM camera-to-trajectory latency and memory on CUDA."""

import argparse
import json
import time
from pathlib import Path


def online_parameter_count(pipeline):
    """Count parameters used online once, even when modules share weights."""
    active = {}
    for module in pipeline.online_modules():
        active.update({id(parameter): parameter.numel() for parameter in module.parameters()})
    return sum(active.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="OCC Navtest or Navhard evaluation YAML")
    parser.add_argument("--token", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--output", default="occ_baseline/outputs/benchmark.json")
    args = parser.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        raise ValueError("Invalid benchmark iteration counts")
    import numpy as np
    import torch
    from hydra.utils import instantiate
    from galadrive.evaluation.runner import compose_official, build_scene_loader
    from galadrive.data.cameras import agent_input_to_model_inputs

    options, cfg = compose_official(args.config)
    if cfg.agent._target_ != "occ_wam.evaluation.navsim_agent.OCCWAMAgent":
        raise ValueError("Use an OCC evaluation config with the OCCWAMAgent target")
    device = torch.device(options.get("device", "cuda"))
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Latency and peak-memory measurement require CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    loader = build_scene_loader(cfg, sensors=True)
    if args.token not in loader.tokens:
        raise ValueError("Requested token is not in the configured official split")
    observation = loader.get_agent_input_from_token(args.token)
    agent = instantiate(cfg.agent, device=str(device), load_decoder=False)
    agent.initialize()
    if agent.pipeline.supports_scene_decode:
        raise RuntimeError("Planning benchmark requires the VAE decoder to be removed")
    inputs = agent_input_to_model_inputs(observation, agent.pipeline.preprocessing, agent.pipeline.conditioning_stats)
    inputs["projection_matrices"] = inputs.pop("lidar2img")
    inputs["navigation_command"] = inputs.pop("command")
    inputs = {name: value[None].to(device) for name, value in inputs.items()}

    def network():
        return agent.pipeline.predict(**inputs, seed=agent.seed,
                                      sample_keys=[observation.galadrive_sample_key], decode_world=False)

    def pipeline():
        return agent.predict_scene(observation)

    measurements = {}
    with torch.inference_mode():
        for name, callback in (("network", network), ("with_preprocessing", pipeline)):
            if name == "with_preprocessing":
                inputs.clear()
                torch.cuda.empty_cache()
            for _ in range(args.warmup):
                callback()
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            times = []
            for _ in range(args.iterations):
                torch.cuda.synchronize(device)
                start = time.perf_counter()
                callback()
                torch.cuda.synchronize(device)
                times.append((time.perf_counter() - start) * 1000)
            measurements[name] = {
                "mean_ms": float(np.mean(times)), "median_ms": float(np.median(times)),
                "p95_ms": float(np.percentile(times, 95)),
                "peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
                "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9,
            }
    report = {
        "model": "OCC-WAM", "gpu": torch.cuda.get_device_name(device), "batch_size": 1,
        "scene_token": args.token, "seed": agent.seed,
        "model_config": str(Path(cfg.agent.model_config).resolve()),
        "precision": agent.pipeline.precision, "perception_precision": "fp32",
        "pytorch_version": torch.__version__, "world_steps": 1, "action_steps": 2,
        "iterations": args.iterations, "warmup": args.warmup, "measurements": measurements,
        "network_scope": "Preprocessed images on GPU through perception, VAE encoder, and WAM",
        "with_preprocessing_scope": "Decoded RGB images on CPU through preprocessing, transfer, and full model",
        "excluded": ["disk I/O", "weight loading", "VAE decoding", "official scoring"],
        "online_parameter_count": online_parameter_count(agent.pipeline),
        "resident_parameter_count": sum(parameter.numel() for parameter in agent.pipeline.parameters()),
        "vae_decoder_loaded": agent.pipeline.supports_scene_decode,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
