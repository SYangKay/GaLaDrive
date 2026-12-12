"""Raw-image agent for the official NAVSIM v2 runners."""

from __future__ import annotations

import sys

import numpy as np
import torch
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import SensorConfig, Trajectory
from navsim.common.dataloader import SceneLoader

from .sampling import sample_key


CAMERAS = ("cam_f0", "cam_l0", "cam_l1", "cam_l2", "cam_r0", "cam_r1", "cam_r2", "cam_b0")


class TokenAwareSceneLoader(SceneLoader):
    """Attach sample identity without exposing privileged Scene fields to the model."""

    def get_agent_input_from_token(self, token):
        agent_input = super().get_agent_input_from_token(token)
        if token in self.synthetic_scenes:
            log_name = self.synthetic_scenes[token][1]
        else:
            log_name = self.scene_frames_dicts[token][0]["log_name"]
        agent_input.galadrive_sample_key = sample_key(log_name, token)
        return agent_input


def install_token_context():
    # Each official worker initializes its agent before constructing its loader.
    for name in (
        "navsim.planning.script.run_pdm_score",
        "navsim.planning.script.run_pdm_score_one_stage",
    ):
        module = sys.modules.get(name)
        if module is not None:
            module.SceneLoader = TokenAwareSceneLoader


class GaLaDriveAgent(AbstractAgent):
    def __init__(self, model_config: str, device: str = "cuda", seed: int = 1701, load_decoder: bool = False):
        super().__init__(TrajectorySampling(num_poses=8, interval_length=0.5), requires_scene=False)
        self.model_config = model_config
        self.device_name = device
        self.seed = int(seed)
        self.load_decoder = bool(load_decoder)
        self.pipeline = None

    def name(self):
        return "GaLaDrive"

    def get_sensor_config(self):
        return SensorConfig(**{name: [3] for name in CAMERAS}, lidar_pc=False)

    def initialize(self):
        from galadrive.models.galadrive import GaLaDrive

        install_token_context()
        if self.pipeline is None:
            self.pipeline = GaLaDrive.from_config(
                self.model_config, device=self.device_name, planning_only=not self.load_decoder,
            )
        self.eval()

    def predict_scene(self, agent_input, *, decode_world=False):
        from galadrive.data.cameras import agent_input_to_model_inputs

        if self.pipeline is None:
            self.initialize()
        if not hasattr(agent_input, "galadrive_sample_key"):
            raise ValueError("Scene identity missing; load inputs with TokenAwareSceneLoader")
        inputs = agent_input_to_model_inputs(
            agent_input, self.pipeline.preprocessing, self.pipeline.conditioning_stats,
        )
        inputs["projection_matrices"] = inputs.pop("lidar2img")
        inputs["navigation_command"] = inputs.pop("command")
        device = torch.device(self.device_name)
        inputs = {name: value.unsqueeze(0).to(device) if isinstance(value, torch.Tensor) else value
                  for name, value in inputs.items()}
        with torch.inference_mode():
            return self.pipeline.predict(
                **inputs, seed=self.seed, sample_keys=[agent_input.galadrive_sample_key],
                decode_world=decode_world,
            )

    def compute_trajectory(self, agent_input):
        result = self.predict_scene(agent_input)
        poses = result["trajectory"][0].detach().float().cpu().numpy()
        if poses.shape != (8, 3) or not np.isfinite(poses).all():
            raise ValueError("Expected a finite 8 x 3 trajectory in the current ego frame")
        return Trajectory(poses=poses, trajectory_sampling=self._trajectory_sampling)
