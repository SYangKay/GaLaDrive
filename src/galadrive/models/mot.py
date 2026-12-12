"""One-way world-to-action attention: C reads C, F reads CF, A reads CFA."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .dit_blocks import FeedForward, TimestepEmbedding


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, value: Tensor) -> Tensor:
        x = value.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(value.dtype)


def temporal_rope(x: Tensor, positions: Tensor) -> Tensor:
    """Encode frame/waypoint time in 0.5-second units, separately from slot IDs."""
    width = x.shape[-1]
    if width % 2 or positions.numel() != x.shape[-2]:
        raise ValueError("RoPE requires even head_dim and one position per token")
    freq = torch.exp(
        -torch.log(x.new_tensor(10000.0, dtype=torch.float32))
        * torch.arange(0, width, 2, device=x.device).float() / width
    )
    angles = positions.float().to(x.device)[:, None] * freq[None]
    cos, sin = angles.cos()[None, None], angles.sin()[None, None]
    even, odd = x.float()[..., 0::2], x.float()[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), -1).flatten(-2).to(x.dtype)


class ScaledTimestepEmbedding(TimestepEmbedding):
    def __init__(self, dim: int, scale: float = 1000.0):
        super().__init__(dim)
        self.scale = float(scale)

    def forward(self, timestep):
        return super().forward(timestep.float() * self.scale)


class WorldActionAttention(nn.Module):
    def __init__(self, world_dim, action_dim=None, *, num_heads, head_dim, dropout=0.0):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, head_dim
        self.inner_dim, self.dropout = num_heads * head_dim, dropout
        branches = [("world", world_dim)]
        if action_dim is not None:
            branches.append(("action", action_dim))
        for branch, dim in branches:
            setattr(self, branch + "_qkv", nn.Linear(dim, self.inner_dim * 3, bias=False))
            setattr(self, branch + "_out", nn.Linear(self.inner_dim, dim, bias=False))
            setattr(self, branch + "_q_norm", RMSNorm(head_dim))
            setattr(self, branch + "_k_norm", RMSNorm(head_dim))

    def _heads(self, value):
        batch, length, _ = value.shape
        return value.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def qkv(self, value, branch, positions):
        q, k, v = getattr(self, branch + "_qkv")(value).chunk(3, -1)
        q = temporal_rope(getattr(self, branch + "_q_norm")(self._heads(q)), positions)
        k = temporal_rope(getattr(self, branch + "_k_norm")(self._heads(k)), positions)
        return q, k, self._heads(v)

    def attend(self, q, k, v):
        return F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.dropout if self.training else 0.0
        ).transpose(1, 2).flatten(2)

    def prefill_world(self, world, *, clean_tokens, positions):
        q, k, v = self.qkv(world, "world", positions)
        c = clean_tokens
        if not 0 < c < world.shape[1]:
            raise ValueError("World attention requires clean and future tokens")
        clean = self.attend(q[:, :, :c], k[:, :, :c], v[:, :, :c])
        future = self.attend(q[:, :, c:], k, v)
        return self.world_out(torch.cat((clean, future), 1)), (k, v)

    def forward(self, world, action, *, clean_tokens, world_positions, action_positions):
        world_out, world_kv = self.prefill_world(world, clean_tokens=clean_tokens, positions=world_positions)
        return world_out, self.forward_action_cached(action, world_kv, action_positions)

    def forward_action_cached(self, action, world_kv, positions):
        q, k, v = self.qkv(action, "action", positions)
        wk, wv = world_kv
        return self.action_out(self.attend(q, torch.cat((wk, k), 2), torch.cat((wv, v), 2)))


class ContextAttention(nn.Module):
    def __init__(self, query_dim, context_dim, *, num_heads, head_dim, dropout=0.0):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, head_dim
        self.inner_dim, self.dropout = num_heads * head_dim, dropout
        self.q_proj = nn.Linear(query_dim, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(context_dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(context_dim, self.inner_dim, bias=False)
        self.out_proj = nn.Linear(self.inner_dim, query_dim, bias=False)
        self.q_norm, self.k_norm = RMSNorm(head_dim), RMSNorm(head_dim)

    def _heads(self, value):
        batch, length, _ = value.shape
        return value.view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query, context):
        q = self.q_norm(self._heads(self.q_proj(query)))
        k = self.k_norm(self._heads(self.k_proj(context)))
        v = self._heads(self.v_proj(context))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(out.transpose(1, 2).flatten(2))


class Modulation(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6, bias=True))

    def forward(self, condition):
        return self.net(condition).chunk(6, -1)


class MoTBlock(nn.Module):
    """Expert-specific AdaLN, attention, condition cross-attention and FFNs."""
    def __init__(self, world_dim, action_dim, context_dim, *, num_heads, head_dim, dropout=0.0):
        super().__init__()
        self.mixed_attention = WorldActionAttention(
            world_dim, action_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
        )
        branches = [("world", world_dim)]
        if action_dim is not None:
            branches.append(("action", action_dim))
        for branch, dim in branches:
            setattr(self, branch + "_attn_norm", nn.LayerNorm(dim, elementwise_affine=False))
            setattr(self, branch + "_ffn_norm", nn.LayerNorm(dim, elementwise_affine=False))
            setattr(self, branch + "_mod", Modulation(dim))
            setattr(self, branch + "_ffn", FeedForward(dim, dropout=dropout))
            setattr(self, branch + "_ego_norm", nn.LayerNorm(dim))
            setattr(self, branch + "_ego", ContextAttention(
                dim, context_dim, num_heads=num_heads, head_dim=head_dim, dropout=dropout,
            ))
            setattr(self, branch + "_ego_gate", nn.Parameter(torch.zeros(dim)))

    def before(self, x, condition, branch):
        shift, scale, gate, fshift, fscale, fgate = getattr(self, branch + "_mod")(condition)
        z = getattr(self, branch + "_attn_norm")(x).float() * (1 + scale.float()) + shift.float()
        return z.to(x.dtype), (gate, fshift, fscale, fgate)

    def after(self, x, delta, mod, ego_context, branch):
        gate, shift, scale, fgate = mod
        x = (x.float() + gate.float() * delta.float()).to(x.dtype)
        if ego_context is not None:
            context = getattr(self, branch + "_ego")(getattr(self, branch + "_ego_norm")(x), ego_context)
            x = (x.float() + getattr(self, branch + "_ego_gate").float() * context.float()).to(x.dtype)
        z = getattr(self, branch + "_ffn_norm")(x).float() * (1 + scale.float()) + shift.float()
        delta = getattr(self, branch + "_ffn")(z.to(x.dtype))
        return (x.float() + fgate.float() * delta.float()).to(x.dtype)

    def forward(self, world, action, *, world_condition, action_condition, ego_context,
                clean_tokens, world_positions, action_positions):
        wi, wm = self.before(world, world_condition, "world")
        ai, am = self.before(action, action_condition, "action")
        wd, ad = self.mixed_attention(wi, ai, clean_tokens=clean_tokens,
                                      world_positions=world_positions, action_positions=action_positions)
        return self.after(world, wd, wm, ego_context, "world"), self.after(action, ad, am, ego_context, "action")

    def forward_world(self, world, *, world_condition, ego_context, clean_tokens, positions):
        hidden, modulation = self.before(world, world_condition, "world")
        delta, _ = self.mixed_attention.prefill_world(hidden, clean_tokens=clean_tokens, positions=positions)
        return self.after(world, delta, modulation, ego_context, "world")

    def forward_action_cached(self, action, *, action_condition, world_kv, ego_context, positions):
        hidden, modulation = self.before(action, action_condition, "action")
        delta = self.mixed_attention.forward_action_cached(hidden, world_kv, positions)
        return self.after(action, delta, modulation, ego_context, "action")
