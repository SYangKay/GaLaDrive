"""Framewise adaptation of DOME's 2D VAE blocks (Apache-2.0).

DOME: https://github.com/gusongen/DOME, commit 02677f93.
The upstream blocks derive from CompVis/taming-transformers (MIT).
Modified here to remove framework registries and use PyTorch SDPA.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


def normalize(channels):
    groups = 32 if channels > 32 else max(1, channels // 4)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels, eps=1e-6, affine=True)


class ResnetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super().__init__()
        self.norm1 = normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = normalize(out_channels)
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.nin_shortcut = nn.Conv2d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, value):
        hidden = self.conv1(F.silu(self.norm1(value)))
        hidden = self.conv2(self.dropout(F.silu(self.norm2(hidden))))
        return self.nin_shortcut(value) + hidden


class AttnBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = normalize(channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, value):
        hidden = self.norm(value)
        batch, channels, x_size, y_size = hidden.shape
        q, k, v = [layer(hidden).flatten(2).transpose(1, 2)[:, None]
                   for layer in (self.q, self.k, self.v)]
        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended[:, 0].transpose(1, 2).reshape(batch, channels, x_size, y_size)
        return value + self.proj_out(attended)


class Downsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, value):
        return self.conv(value)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, value, target_shape):
        value = F.interpolate(value, scale_factor=2, mode="nearest")
        dx, dy = target_shape[0] - value.shape[-2], target_shape[1] - value.shape[-1]
        value = F.pad(value, (dy // 2, dy - dy // 2, dx // 2, dx - dx // 2))
        return self.conv(value)


def middle(channels, dropout):
    block = nn.Module()
    block.block_1 = ResnetBlock(channels, channels, dropout)
    block.attn_1 = AttnBlock(channels)
    block.block_2 = ResnetBlock(channels, channels, dropout)
    return block


def run_middle(block, value):
    return block.block_2(block.attn_1(block.block_1(value)))


class Encoder2D(nn.Module):
    def __init__(self, in_channels, base_channels, channel_multipliers, num_res_blocks,
                 latent_channels, resolution, attention_resolutions, dropout):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)
        self.down = nn.ModuleList()
        channels = base_channels
        for level, multiplier in enumerate(channel_multipliers):
            stage = nn.Module()
            stage.block, stage.attn = nn.ModuleList(), nn.ModuleList()
            out_channels = base_channels * multiplier
            for _ in range(num_res_blocks):
                stage.block.append(ResnetBlock(channels, out_channels, dropout))
                channels = out_channels
                if resolution in attention_resolutions:
                    stage.attn.append(AttnBlock(channels))
            if level < len(channel_multipliers) - 1:
                stage.downsample = Downsample(channels)
                resolution = (resolution + 1) // 2
            self.down.append(stage)
        self.mid = middle(channels, dropout)
        self.norm_out = normalize(channels)
        self.conv_out = nn.Conv2d(channels, 2 * latent_channels, 3, padding=1)

    def forward(self, value):
        value = self.conv_in(value)
        for stage in self.down:
            for index, block in enumerate(stage.block):
                value = block(value)
                if stage.attn:
                    value = stage.attn[index](value)
            if hasattr(stage, "downsample"):
                value = stage.downsample(value)
        value = run_middle(self.mid, value)
        return self.conv_out(F.silu(self.norm_out(value)))


class Decoder2D(nn.Module):
    def __init__(self, out_channels, base_channels, channel_multipliers, num_res_blocks,
                 latent_channels, stage_shapes, attention_resolutions, dropout):
        super().__init__()
        channels = base_channels * channel_multipliers[-1]
        self.conv_in = nn.Conv2d(latent_channels, channels, 3, padding=1)
        self.mid = middle(channels, dropout)
        self.up = nn.ModuleList()
        self.stage_shapes = tuple(tuple(shape) for shape in stage_shapes)
        for level in reversed(range(len(channel_multipliers))):
            stage = nn.Module()
            stage.block, stage.attn = nn.ModuleList(), nn.ModuleList()
            stage_channels = base_channels * channel_multipliers[level]
            for _ in range(num_res_blocks):
                stage.block.append(ResnetBlock(channels, stage_channels, dropout))
                channels = stage_channels
                if stage_shapes[level][0] in attention_resolutions:
                    stage.attn.append(AttnBlock(channels))
            if level > 0:
                stage.upsample = Upsample(channels)
            self.up.insert(0, stage)
        self.norm_out = normalize(channels)
        self.conv_out = nn.Conv2d(channels, out_channels, 3, padding=1)

    def forward(self, value):
        value = run_middle(self.mid, self.conv_in(value))
        for level in reversed(range(len(self.up))):
            stage = self.up[level]
            for index, block in enumerate(stage.block):
                value = block(value)
                if stage.attn:
                    value = stage.attn[index](value)
            if level > 0:
                value = stage.upsample(value, self.stage_shapes[level - 1])
        return self.conv_out(F.silu(self.norm_out(value)))
