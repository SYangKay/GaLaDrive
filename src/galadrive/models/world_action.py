"""Joint Gaussian world/action flow matching with one cached world evaluation."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .action_dit import ActionDiTIO
from .flow_matching import make_flow_batch
from .mot import ScaledTimestepEmbedding
from .wam_normalization import ActionNormalizer
from .world_dit import WorldDiT


class WorldActionModel(WorldDiT):
    def __init__(self, *, action_hidden_dim=768, action_horizon=8, action_dim=3,
                 action_mean=None, action_std=None, action_std_floor=(0.1, 0.1, 0.01), **kwargs):
        if action_dim != 3 or action_horizon <= 0:
            raise ValueError("Expected a positive trajectory horizon and (x,y,heading) actions")
        super().__init__(_action_hidden_dim=action_hidden_dim, **kwargs)
        self.action_dim, self.action_horizon = action_dim, action_horizon
        self.action_io = ActionDiTIO(action_dim, action_hidden_dim)
        self.action_time = ScaledTimestepEmbedding(action_hidden_dim, kwargs.get("time_embedding_scale", 1000.0))
        self.action_normalizer = ActionNormalizer(
            torch.zeros(action_dim) if action_mean is None else action_mean,
            torch.ones(action_dim) if action_std is None else action_std, floor=action_std_floor,
        )
        self._initialize()

    def forward_velocity(self, *, current_latent, noisy_future_latents, noisy_trajectory,
                         world_timestep, action_timestep, ego_state=None, driving_command=None):
        world, condition, ego, positions, clean, expected = self._world_inputs(
            current_latent, noisy_future_latents, world_timestep, ego_state, driving_command,
        )
        batch = world.shape[0]
        if tuple(noisy_trajectory.shape) != (batch, self.action_horizon, self.action_dim):
            raise ValueError("Invalid trajectory shape")
        if tuple(action_timestep.shape) != (batch,):
            raise ValueError("action_timestep must be [B]")
        action = self.action_io.embed(noisy_trajectory)
        action_condition = self.action_time(action_timestep)[:, None]
        action_positions = torch.arange(1, self.action_horizon + 1, device=world.device)
        for block in self.blocks:
            kw = dict(world_condition=condition, action_condition=action_condition,
                      ego_context=ego, clean_tokens=clean, world_positions=positions,
                      action_positions=action_positions)
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                world, action = checkpoint(block, world, action, use_reentrant=False, **kw)
            else:
                world, action = block(world, action, **kw)
        return self.world_io.velocity(world[:, clean:]).reshape(expected), self.action_io.velocity(action)

    def forward(self, batch, *, lambda_world=1.0, lambda_action=1.0):
        return self.compute_loss(batch, lambda_world=lambda_world, lambda_action=lambda_action)

    def compute_loss(self, batch, *, lambda_world=1.0, lambda_action=1.0):
        current = self.latent_normalizer.normalize(batch["current_latent"])
        world_flow = make_flow_batch(self.latent_normalizer.normalize(batch["future_latents"]))
        action_flow = make_flow_batch(self.action_normalizer.normalize(batch["future_trajectory"]))
        world_velocity, action_velocity = self.forward_velocity(
            current_latent=current, noisy_future_latents=world_flow.noisy,
            noisy_trajectory=action_flow.noisy, world_timestep=world_flow.timestep,
            action_timestep=action_flow.timestep, ego_state=batch.get("ego_state"),
            driving_command=batch.get("driving_command"),
        )
        world_loss = F.mse_loss(world_velocity.float(), world_flow.target_velocity.float())
        action_loss = F.mse_loss(action_velocity.float(), action_flow.target_velocity.float())
        return {"loss_total": lambda_world * world_loss + lambda_action * action_loss,
                "loss_world": world_loss, "loss_action": action_loss}

    def prefill_future_world(self, *, current_latent, noisy_future_latents, world_timestep,
                             ego_state=None, driving_command=None):
        world, condition, ego, positions, clean, expected = self._world_inputs(
            current_latent, noisy_future_latents, world_timestep, ego_state, driving_command,
        )
        cache = []
        for block in self.blocks:
            hidden, modulation = block.before(world, condition, "world")
            delta, kv = block.mixed_attention.prefill_world(hidden, clean_tokens=clean, positions=positions)
            world = block.after(world, delta, modulation, ego, "world")
            cache.append(kv)
        return self.world_io.velocity(world[:, clean:]).reshape(expected), cache, ego

    def forward_action_velocity_cached(self, *, noisy_trajectory, action_timestep, world_cache, ego_context):
        if len(world_cache) != len(self.blocks):
            raise ValueError("Incorrect world cache depth")
        action = self.action_io.embed(noisy_trajectory)
        condition = self.action_time(action_timestep)[:, None]
        positions = torch.arange(1, self.action_horizon + 1, device=action.device)
        for block, kv in zip(self.blocks, world_cache):
            action = block.forward_action_cached(action, action_condition=condition,
                                                  world_kv=kv, ego_context=ego_context, positions=positions)
        return self.action_io.velocity(action)

    @torch.no_grad()
    def infer(self, current_latent, ego_state=None, driving_command=None, *, num_world_steps=1,
              num_action_steps=2, initial_world_noise=None, initial_action_noise=None,
              return_future=True, generator=None):
        if self.training:
            raise ValueError("Call model.eval() before inference")
        if num_world_steps != 1:
            raise ValueError("The released mainline uses exactly one world evaluation")
        if not isinstance(num_action_steps, int) or isinstance(num_action_steps, bool) or num_action_steps < 1:
            raise ValueError("num_action_steps must be a positive integer")
        current = self.latent_normalizer.normalize(current_latent)
        self.clean_tokens(current)
        batch = current.shape[0]

        def noise(value, shape):
            if value is None:
                return torch.randn(shape, device=current.device, dtype=current.dtype, generator=generator)
            if tuple(value.shape) != shape or value.device != current.device or value.dtype != current.dtype:
                raise ValueError("Initial noise must match the expected shape, device and dtype")
            if not torch.isfinite(value).all():
                raise ValueError("Initial noise is not finite")
            return value

        world = noise(initial_world_noise, (batch, self.world_horizon, self.num_latents, self.latent_dim))
        action = noise(initial_action_noise, (batch, self.action_horizon, self.action_dim))
        velocity, cache, ego = self.prefill_future_world(
            current_latent=current, noisy_future_latents=world, world_timestep=current.new_zeros(batch),
            ego_state=ego_state, driving_command=driving_command,
        )
        # Every action update reads K/V from this tau_w=0 pass, not a re-encoding of z_1.
        for step in range(num_action_steps):
            action_velocity = self.forward_action_velocity_cached(
                noisy_trajectory=action, action_timestep=current.new_full((batch,), step / num_action_steps),
                world_cache=cache, ego_context=ego,
            )
            action = action + action_velocity / num_action_steps
        result = {"trajectory": self.action_normalizer.denormalize(action)}
        if return_future:
            result["future_latents"] = self.latent_normalizer.denormalize(world + velocity)
        return result

    def initialize_from_world(self, world_state):
        """Copy world/shared state and the compatible action backbone, leaving action I/O fresh."""
        if isinstance(world_state, WorldDiT):
            world_state = world_state.state_dict()
        target = self.state_dict()
        expected = {name for name in target if "action" not in name}
        if set(world_state) != expected:
            raise ValueError(f"World state mismatch: missing={sorted(expected-set(world_state))}, "
                             f"unexpected={sorted(set(world_state)-expected)}")
        for name in ("latent_normalizer.mean", "latent_normalizer.std"):
            if not torch.equal(target[name].detach().cpu(), world_state[name].detach().cpu()):
                raise ValueError(f"Joint training must preserve world-pretraining statistics: {name}")
        copied = {}
        for name, value in target.items():
            if name.startswith(("action_io.", "action_normalizer.")):
                copied[name] = value
                continue
            source = name.replace("action_", "world_")
            if source not in world_state or world_state[source].shape != value.shape:
                raise ValueError(f"Incompatible world-to-action transfer: {source} -> {name}")
            copied[name] = world_state[source]
        self.load_state_dict(copied, strict=True)


def build_world_action_model(model_config, stats):
    """Build the joint model; normalization is never inferred from evaluation data."""
    for name in ("latent_mean", "latent_std", "action_mean", "action_std"):
        if name not in stats:
            raise ValueError(f"Missing WAM statistic: {name}")
    return WorldActionModel(**dict(model_config), **{
        name: stats[name] for name in ("latent_mean", "latent_std", "action_mean", "action_std")
    })
