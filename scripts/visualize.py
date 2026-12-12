"""Render Figure 4 or inspect one raw-image NAVSIM scene."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Navtest or Navhard evaluation YAML")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--token", help="One scene from the official evaluation split")
    selection.add_argument("--figure4", nargs=3, metavar=("TURN_TOKEN", "STRAIGHT_TOKEN", "SLOW_TOKEN"),
                           help="Three real anchor tokens in the configured validation window index")
    selection.add_argument("--figure4-manifest", metavar="PATH",
                           help="Replay the three selected case identities from an original scene manifest")
    parser.add_argument("--output", required=True)
    parser.add_argument("--representation", choices=("gaussian", "occupancy"), default="gaussian")
    parser.add_argument("--max-gaussians", type=int, default=4000, help="Display-only limit; 0 renders every slot")
    parser.add_argument("--opacity-threshold", type=float, default=0.1)
    parser.add_argument("--official-bev", action="store_true", help="Also call NAVSIM's trajectory plotter")
    args = parser.parse_args()
    from galadrive.evaluation.runner import compose_official, build_scene_loader
    from galadrive.visualization.render import render_gaussians, render_occupancy, render_trajectory, save_gif, save_figure

    options, cfg = compose_official(args.config)
    if args.figure4 is not None or args.figure4_manifest is not None:
        from galadrive.visualization.figure4 import generate_figure4
        generate_figure4(options, tokens=args.figure4, manifest_path=args.figure4_manifest, output=args.output)
        print(f"Saved Figure 4 to {Path(args.output).resolve()}")
        return

    from galadrive.evaluation.navsim_agent import GaLaDriveAgent
    loader = build_scene_loader(cfg, sensors=True)
    if args.token not in loader.tokens:
        raise ValueError("Requested token is not in the configured official split")
    agent = GaLaDriveAgent(cfg.agent.model_config, options.get("device", "cuda"),
                          options.get("seed", 1701), load_decoder=True)
    agent.initialize()
    inputs = loader.get_agent_input_from_token(args.token)
    result = agent.predict_scene(inputs, decode_world=True)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    sequence = result["future_gaussians"]
    if isinstance(sequence, dict):
        frames = [{key: value[0, t] for key, value in sequence.items()} for t in range(8)]
    else:
        frames = [sequence[0, t] for t in range(8)]
    if args.representation == "occupancy":
        from galadrive.config import load_config
        from galadrive.evaluation.occupancy import GaussianOccupancyDecoder
        from galadrive.models.gaussian_ae import unpack_gaussians

        renderer_config = load_config(cfg.agent.model_config)["renderer"]
        decoder = GaussianOccupancyDecoder(renderer_config, agent.device_name)

        def render_frame(frame, path, title):
            attrs = ({key: value[None] for key, value in frame.items()} if isinstance(frame, dict)
                     else unpack_gaussians(frame[None]))
            render_occupancy(decoder(attrs)[0], path, title=title, pc_range=renderer_config["pc_range"])
    else:
        def render_frame(frame, path, title):
            render_gaussians(frame, path, title=title, max_gaussians=args.max_gaussians,
                             opacity_threshold=args.opacity_threshold)
    paths = []
    for i, frame in enumerate(frames):
        path = out / f"future_{i+1:02d}.png"
        render_frame(frame, path, f"Predicted scene at {(i+1)*0.5:.1f} s (native future frame)")
        paths.append(path)
    save_gif(paths, out / "future.gif")
    if "current_gaussians" in result:
        current = result["current_gaussians"]
        frame = {key: value[0] for key, value in current.items()} if isinstance(current, dict) else current[0]
        render_frame(frame, out / "current.png", "Current semantic scene")
    scene = loader.get_scene_from_token(args.token)
    if args.token not in loader.synthetic_scenes:
        target = scene.get_future_trajectory(num_trajectory_frames=8).poses
        render_trajectory(result["trajectory"][0], target, out / "trajectory.png")
    if args.official_bev and args.token not in loader.synthetic_scenes:
        from navsim.visualization.plots import plot_bev_with_agent
        # Use the same token-aware input when the official plotter asks for a prediction.
        class FixedPrediction:
            def compute_trajectory(self, _):
                from navsim.common.dataclasses import Trajectory
                return Trajectory(result["trajectory"][0].detach().float().cpu().numpy())
        fig, _ = plot_bev_with_agent(scene, FixedPrediction())
        save_figure(fig, out / "navsim_trajectory.png")
    print(f"Saved visualizations to {out.resolve()}")


if __name__ == "__main__":
    main()
