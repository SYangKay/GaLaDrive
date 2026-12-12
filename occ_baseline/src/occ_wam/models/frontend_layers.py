# Copyright (c) Phigent Robotics. All rights reserved.
# Copyright (c) OpenMMLab. All rights reserved.
# Adapted from FlashOCC (Apache-2.0), commit
# 449dc7947d6549ccb72a99d6f6d8c02f166ec0dd. Modified: standalone PyTorch
# modules, explicit NAVSIM class/grid dimensions, and no framework registries.
"""FlashOCC's image FPN, BEV ResNet/FPN, and channel-to-height head."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ImageFPN(nn.Module):
    """CustomFPN with the two R50 outputs and out_ids=[0]."""

    def __init__(self, in_channels=(1024, 2048), out_channels=256):
        super().__init__()
        self.lateral_convs = nn.ModuleList(
            [nn.Conv2d(channels, out_channels, 1) for channels in in_channels])
        self.fpn_conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        for layer in [*self.lateral_convs, self.fpn_conv]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, features):
        if len(features) != 2:
            raise ValueError("The image FPN requires R50 stage-3 and stage-4 features")
        low, high = [layer(value) for layer, value in zip(self.lateral_convs, features)]
        return self.fpn_conv(low + F.interpolate(high, size=low.shape[-2:], mode="nearest"))


class BasicBlock(nn.Module):
    """The BasicBlock used by FlashOCC CustomResNet, including its 3x3 shortcut."""

    def __init__(self, in_channels, out_channels, stride=1, downsample=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = (nn.Conv2d(in_channels, out_channels, 3, stride, 1)
                           if downsample else None)

    def forward(self, value):
        identity = value if self.downsample is None else self.downsample(value)
        value = self.relu(self.bn1(self.conv1(value)))
        return self.relu(self.bn2(self.conv2(value)) + identity)


class BEVResNet(nn.Module):
    """Three stages, two BasicBlocks per stage, with stride 2 at each stage."""

    def __init__(self, channels=64):
        super().__init__()
        stages = []
        previous = channels
        for current in (channels * 2, channels * 4, channels * 8):
            stages.append(nn.Sequential(BasicBlock(previous, current, 2, True),
                                        BasicBlock(current, current)))
            previous = current
        self.layers = nn.Sequential(*stages)

    def forward(self, value):
        features = []
        for layer in self.layers:
            value = layer(value)
            features.append(value)
        return features


class BEVFPN(nn.Module):
    """FPN_LSS with feature indices (0,2), upsampling by 4 and then by 2."""

    def __init__(self, in_channels=640, out_channels=256):
        super().__init__()
        intermediate = out_channels * 2
        self.up = nn.Upsample(scale_factor=4, mode="bilinear", align_corners=True)
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, intermediate, 3, padding=1, bias=False),
            nn.BatchNorm2d(intermediate), nn.ReLU(inplace=True),
            nn.Conv2d(intermediate, intermediate, 3, padding=1, bias=False),
            nn.BatchNorm2d(intermediate), nn.ReLU(inplace=True))
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(intermediate, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 1))

    def forward(self, features):
        low, high = features[0], self.up(features[2])
        if low.shape[-2:] != high.shape[-2:]:
            raise ValueError("FlashOCC BEV dimensions must be divisible by eight")
        return self.up2(self.conv(torch.cat([low, high], dim=1)))


class OccupancyHead(nn.Module):
    """BEVOCCHead2D: 2D convolution followed by the channel-to-height MLP."""

    def __init__(self, in_channels=256, hidden_channels=256, z_bins=16, num_classes=11):
        super().__init__()
        self.z_bins, self.num_classes = z_bins, num_classes
        self.final_conv = nn.Sequential(nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
                                        nn.ReLU(inplace=True))
        self.predicter = nn.Sequential(nn.Linear(hidden_channels, hidden_channels * 2),
                                      nn.Softplus(),
                                      nn.Linear(hidden_channels * 2, num_classes * z_bins))

    def forward(self, value):
        # BEV is [B,C,Y,X]; voxel labels are [B,X,Y,Z].
        value = self.final_conv(value).permute(0, 3, 2, 1)
        batch, nx, ny = value.shape[:3]
        value = self.predicter(value).reshape(batch, nx, ny, self.z_bins, self.num_classes)
        return value.permute(0, 4, 1, 2, 3).contiguous()
