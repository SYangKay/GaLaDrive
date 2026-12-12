"""Render OCC-WAM occupancy predictions and trajectories from camera images."""

import argparse
from pathlib import Path


def occupancy_frames(result):
    """Validate decoded class labels before applying the shared semantic palette."""
    import numpy as np

    frames = {}
    for key, shape in (("current_occupancy", (1, 200, 200, 16)),
                       ("future_occupancy", (1, 8, 200, 200, 16))):
        value = result[key]
        value = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
        if value.shape != shape or not np.issubdtype(value.dtype, np.integer):
            raise ValueError(f"{key} must contain integer labels with shape {shape}")
        if np.any((value < 0) | (value > 10)):
            raise ValueError(f"{key} labels must be in [0, 10], with 10 denoting empty")
        frames[key] = value[0]
    return frames["current_occupancy"], frames["future_occupancy"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="OCC Navtest or Navhard evaluation YAML")
    parser.add_argument("--token", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--official-bev", action="store_true", help="Also use NAVSIM's trajectory plotter")
    args = parser.parse_args()
    from hydra.utils import instantiate
    from galadrive.evaluation.runner import compose_official, build_scene_loader
    from galadrive.visualization.render import render_occupancy, render_trajectory, save_gif, save_figure

    _, cfg = compose_official(args.config)
    if cfg.agent._target_ != "occ_wam.evaluation.navsim_agent.OCCWAMAgent":
        raise ValueError("Use an OCC evaluation config with the OCCWAMAgent target")
    loader = build_scene_loader(cfg, sensors=True)
    if args.token not in loader.tokens:
        raise ValueError("Requested token is not in the configured official split")
    agent = instantiate(cfg.agent, load_decoder=True)
    agent.initialize()
    result = agent.predict_scene(loader.get_agent_input_from_token(args.token), decode_world=True)
    current, future = occupancy_frames(result)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    render_occupancy(current, out / "current.png", title="Current predicted occupancy")
    paths = []
    for index, frame in enumerate(future):
        path = out / f"future_{index+1:02d}.png"
        render_occupancy(frame, path,
                         title=f"Predicted occupancy at {(index+1)*0.5:.1f} s (native future frame)")
        paths.append(path)
    save_gif(paths, out / "future.gif")
    scene = None
    target = None
    if args.token not in loader.synthetic_scenes:
        scene = loader.get_scene_from_token(args.token)
        target = scene.get_future_trajectory(num_trajectory_frames=8).poses
    render_trajectory(result["trajectory"][0], target, out / "trajectory.png",
                      prediction_label="OCC-WAM W1/A2")
    if args.official_bev and scene is not None:
        from navsim.visualization.plots import plot_bev_with_agent

        class FixedPrediction:
            def compute_trajectory(self, _):
                from navsim.common.dataclasses import Trajectory
                return Trajectory(result["trajectory"][0].detach().float().cpu().numpy())

        fig, _ = plot_bev_with_agent(scene, FixedPrediction())
        save_figure(fig, out / "navsim_trajectory.png")
    print(f"Saved visualizations to {out.resolve()}")


if __name__ == "__main__":
    main()
