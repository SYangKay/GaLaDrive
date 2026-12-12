"""Trajectory-free future-scene flow model and shared world backbone."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .conditioning import EgoStateEncoder
from .flow_matching import make_flow_batch
from .mot import MoTBlock, ScaledTimestepEmbedding
from .wam_normalization import TensorNormalizer


class GaussianDiTIO(nn.Module):
    def __init__(self, latent_dim, hidden_dim):
        super().__init__()
        self.input_projection = nn.Linear(latent_dim, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.velocity_head = nn.Linear(hidden_dim, latent_dim)

    def embed(self, latent):
        return self.input_projection(latent)

    def velocity(self, hidden):
        return self.velocity_head(self.output_norm(hidden))


class WorldDiT(nn.Module):
    """Pretrain the world expert without constructing action parameters or targets."""
    def __init__(self, *, latent_dim=32, num_latents=512, world_horizon=8,
                 world_hidden_dim=768, num_layers=12, num_heads=12, head_dim=64,
                 ego_input_dim=42, ego_context_dim=256, ego_context_tokens=4,
                 driving_command_classes=5, history_frames=0, time_embedding_scale=1000.0,
                 dropout=0.0, gradient_checkpointing=True, latent_mean=None, latent_std=None,
                 latent_std_floor=1e-3, _action_hidden_dim=None):
        super().__init__()
        if min(latent_dim, num_latents, world_horizon, world_hidden_dim, num_layers, num_heads, head_dim) <= 0:
            raise ValueError("Model dimensions must be positive")
        if history_frames < 0 or head_dim % 2 or time_embedding_scale <= 0:
            raise ValueError("Invalid history, head dimension or flow time scale")
        self.latent_dim, self.num_latents = latent_dim, num_latents
        self.world_horizon, self.history_frames = world_horizon, history_frames
        self.clean_frames = history_frames + 1
        self.gradient_checkpointing = gradient_checkpointing
        self.world_io = GaussianDiTIO(latent_dim, world_hidden_dim)
        self.world_slot_embedding = nn.Parameter(torch.randn(1, num_latents, world_hidden_dim) * 0.02)
        self.clean_condition = nn.Parameter(torch.randn(1, 1, world_hidden_dim) * 0.02)
        self.world_time = ScaledTimestepEmbedding(world_hidden_dim, time_embedding_scale)
        self.ego_encoder = None if ego_input_dim is None else EgoStateEncoder(
            ego_input_dim, ego_context_dim, ego_context_tokens, driving_command_classes,
        )
        self.blocks = nn.ModuleList([
            MoTBlock(world_hidden_dim, _action_hidden_dim, ego_context_dim,
                     num_heads=num_heads, head_dim=head_dim, dropout=dropout)
            for _ in range(num_layers)
        ])
        self.latent_normalizer = TensorNormalizer(
            torch.zeros(latent_dim) if latent_mean is None else latent_mean,
            torch.ones(latent_dim) if latent_std is None else latent_std, floor=latent_std_floor,
        )
        if self.latent_normalizer.mean.shape != (latent_dim,):
            raise ValueError("Latent normalization must have shape [latent_dim]")
        self._initialize()

    def _initialize(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        for block in self.blocks:
            for branch in ("world", "action"):
                if not hasattr(block, branch + "_mod"):
                    continue
                nn.init.zeros_(getattr(block, branch + "_mod").net[-1].weight)
                nn.init.zeros_(getattr(block, branch + "_mod").net[-1].bias)
                if self.ego_encoder is None:
                    for suffix in ("_ego", "_ego_norm", "_ego_gate"):
                        getattr(block, branch + suffix).requires_grad_(False)
        for name in ("world_io", "action_io"):
            if hasattr(self, name):
                nn.init.zeros_(getattr(self, name).velocity_head.weight)
                nn.init.zeros_(getattr(self, name).velocity_head.bias)

    def clean_tokens(self, current):
        if current.ndim == 3 and self.clean_frames == 1:
            current = current[:, None]
        if current.ndim != 4 or tuple(current.shape[1:]) != (
            self.clean_frames, self.num_latents, self.latent_dim,
        ):
            raise ValueError(f"Expected current latents [B,{self.clean_frames},{self.num_latents},{self.latent_dim}]")
        return (self.world_io.embed(current) + self.world_slot_embedding[:, None]).flatten(1, 2)

    def _ego_context(self, world, ego_state, driving_command):
        if self.ego_encoder is None:
            if ego_state is not None or driving_command is not None:
                raise ValueError("Ego/navigation inputs supplied to an unconditioned model")
            return None
        if ego_state is None:
            raise ValueError("ego_state is required")
        return self.ego_encoder(ego_state, driving_command).to(world.dtype)

    def _world_inputs(self, current_latent, noisy_future_latents, world_timestep, ego_state, driving_command):
        world = self.clean_tokens(current_latent)
        batch, clean = world.shape[:2]
        expected = (batch, self.world_horizon, self.num_latents, self.latent_dim)
        if tuple(noisy_future_latents.shape) != expected:
            raise ValueError(f"Expected full future horizon {expected}")
        if tuple(world_timestep.shape) != (batch,):
            raise ValueError("world_timestep must be [B]")
        future = (self.world_io.embed(noisy_future_latents) + self.world_slot_embedding[:, None]).flatten(1, 2)
        world = torch.cat((world, future), 1)
        clean_condition = self.clean_condition.expand(batch, clean, -1)
        future_condition = self.world_time(world_timestep)[:, None].expand(-1, self.world_horizon * self.num_latents, -1)
        condition = torch.cat((clean_condition, future_condition.to(clean_condition.dtype)), 1)
        ego = self._ego_context(world, ego_state, driving_command)
        positions = torch.arange(-self.history_frames, self.world_horizon + 1, device=world.device).repeat_interleave(self.num_latents)
        return world, condition, ego, positions, clean, expected

    def forward_velocity(self, *, current_latent, noisy_future_latents, world_timestep,
                         ego_state=None, driving_command=None):
        world, condition, ego, positions, clean, expected = self._world_inputs(
            current_latent, noisy_future_latents, world_timestep, ego_state, driving_command,
        )
        for block in self.blocks:
            kwargs = dict(world_condition=condition, ego_context=ego, clean_tokens=clean, positions=positions)
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                world = checkpoint(block.forward_world, world, use_reentrant=False, **kwargs)
            else:
                world = block.forward_world(world, **kwargs)
        return self.world_io.velocity(world[:, clean:]).reshape(expected)

    def forward(self, batch, *, lambda_world=1.0):
        return self.compute_loss(batch, lambda_world=lambda_world)

    def compute_loss(self, batch, *, lambda_world=1.0):
        current = self.latent_normalizer.normalize(batch["current_latent"])
        future = self.latent_normalizer.normalize(batch["future_latents"])
        flow = make_flow_batch(future)
        velocity = self.forward_velocity(
            current_latent=current, noisy_future_latents=flow.noisy, world_timestep=flow.timestep,
            ego_state=batch.get("ego_state"), driving_command=batch.get("driving_command"),
        )
        loss = F.mse_loss(velocity.float(), flow.target_velocity.float())
        return {"loss_total": lambda_world * loss, "loss_world": loss}


def build_world_model(model_config, stats):
    """Build stage-one WorldDiT from explicit training-set statistics."""
    config = dict(model_config)
    for key in ("action_hidden_dim", "action_horizon", "action_dim", "action_std_floor"):
        config.pop(key, None)
    for name in ("latent_mean", "latent_std"):
        if name not in stats:
            raise ValueError(f"Missing WAM statistic: {name}")
    return WorldDiT(**config, latent_mean=stats["latent_mean"], latent_std=stats["latent_std"])
