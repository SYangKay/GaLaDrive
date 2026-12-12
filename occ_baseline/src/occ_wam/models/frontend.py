# Copyright (c) Phigent Robotics. All rights reserved.
# Copyright (c) OpenMMLab. All rights reserved.
# Adapted from FlashOCC (Apache-2.0), commit
# 449dc7947d6549ccb72a99d6f6d8c02f166ec0dd. Modified: standalone NAVSIM
# interface, eight cameras, 11 classes and explicit homogeneous calibration.
"""FlashOCC-based camera-to-occupancy perception for the OCC-WAM baseline."""
from __future__ import annotations

from copy import deepcopy
import math

import torch
from torch import nn

from .frontend_layers import BEVFPN, BEVResNet, ImageFPN, OccupancyHead
from .frontend_lift_splat import LiftSplat

UPSTREAM_COMMIT = "449dc7947d6549ccb72a99d6f6d8c02f166ec0dd"
DEFAULT_CONFIG = dict(
    image_hw=[320, 608], num_cams=8, image_feature_channels=[1024, 2048],
    image_channels=256, context_channels=64, bev_channels=256, head_channels=256,
    depth_bounds=[1.0, 45.0, 0.5], depth_chunk_size=4,
    pc_range=[-50.0, -50.0, -3.0, 50.0, 50.0, 5.0],
    grid_shape=[200, 200, 16], num_classes=11, checkpoint_backbone=True)


def model_config(config=None):
    result = deepcopy(DEFAULT_CONFIG)
    unknown = set(config or {}) - set(result)
    if unknown:
        raise ValueError(f"Unknown OCC perception settings: {sorted(unknown)}")
    result.update(config or {})
    for name in ("num_cams", "image_channels", "context_channels", "bev_channels",
                 "head_channels", "num_classes", "depth_chunk_size"):
        if not isinstance(result[name], int) or result[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name, length in (("image_hw", 2), ("grid_shape", 3), ("image_feature_channels", 2)):
        if len(result[name]) != length or any(not isinstance(x, int) or x < 1 for x in result[name]):
            raise ValueError(f"{name} must contain {length} positive integers")
    if any(value % 8 for value in result["grid_shape"][:2]):
        raise ValueError("BEV grid dimensions must be divisible by eight")
    if any(value % 32 for value in result["image_hw"]):
        raise ValueError("Image height and width must be divisible by 32")
    bounds = result["pc_range"]
    if len(bounds) != 6 or not all(math.isfinite(x) for x in bounds) or any(bounds[i] >= bounds[i + 3] for i in range(3)):
        raise ValueError("pc_range must contain finite, increasing xyz bounds")
    depth = result["depth_bounds"]
    if len(depth) != 3 or not all(math.isfinite(x) for x in depth) or not 0 < depth[0] < depth[1] or depth[2] <= 0:
        raise ValueError("depth_bounds must be [positive minimum, maximum, positive step]")
    return result


def build_backbone(config):
    """Build the original R50 architecture without fetching weights."""
    if list(config["image_feature_channels"]) != [1024, 2048]:
        raise ValueError("Production R50 feature channels must be [1024,2048]")
    try:
        from mmseg.models.builder import build_backbone as build
    except ImportError as exc:
        raise RuntimeError("OCC perception requires the pinned MMSegmentation environment") from exc
    backbone = build(dict(type="ResNet", depth=50, num_stages=4, out_indices=(2, 3),
                          frozen_stages=-1, norm_cfg=dict(type="BN", requires_grad=True),
                          norm_eval=False, style="pytorch", with_cp=config["checkpoint_backbone"]))
    backbone.init_weights()
    return backbone


def load_backbone_weights(model, path):
    """Load a complete local R50 state, rejecting partial/shape-mismatched inputs.

    Standard torchvision states may include the unused fc classifier. A larger
    checkpoint may provide an img_backbone/backbone namespace. No weights are
    downloaded, and validation completes before changing model parameters.
    """
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise ValueError("A backbone checkpoint must contain a state dictionary")
    state = payload.get("state_dict", payload.get("model", payload))
    if not isinstance(state, dict) or not all(isinstance(key, str) for key in state):
        raise ValueError("A backbone checkpoint must contain string tensor keys")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    for prefix in ("img_backbone.", "backbone."):
        if any(key.startswith(prefix) for key in state):
            state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            break
    state = {key: value for key, value in state.items() if not key.startswith("fc.")}
    expected = model.img_backbone.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = sorted(key for key in expected.keys() & state.keys()
                        if not isinstance(state[key], torch.Tensor) or state[key].shape != expected[key].shape)
    if missing or unexpected or mismatched:
        raise ValueError(f"Incompatible R50 checkpoint: missing={missing[:8]}, "
                         f"unexpected={unexpected[:8]}, wrong_shape={mismatched[:8]}")
    model.img_backbone.load_state_dict(state, strict=True)


class OCCPerception(nn.Module):
    """Normalized images + calibrated scene-to-image matrices -> voxel logits.

    The depth softmax lifts image features along camera rays. Sum pooling builds
    BEV features; the BEV encoder and channel-to-height head predict occupancy.
    There is no Gaussian representation and no cached feature input.
    """

    def __init__(self, config=None, *, backbone=None):
        super().__init__()
        self.config = model_config(config)
        cfg = self.config
        self.img_backbone = build_backbone(cfg) if backbone is None else backbone
        self.img_neck = ImageFPN(cfg["image_feature_channels"], cfg["image_channels"])
        self.img_view_transformer = LiftSplat(cfg["image_channels"], cfg["context_channels"],
            cfg["depth_bounds"], cfg["pc_range"], cfg["grid_shape"], cfg["depth_chunk_size"])
        self.img_bev_encoder_backbone = BEVResNet(cfg["context_channels"])
        self.img_bev_encoder_neck = BEVFPN(cfg["context_channels"] * 10, cfg["bev_channels"])
        self.occ_head = OccupancyHead(cfg["bev_channels"], cfg["head_channels"],
                                      cfg["grid_shape"][2], cfg["num_classes"])

    def forward(self, images, projection_matrices, image_wh=None):
        cfg = self.config
        if images.ndim != 5 or images.shape[1:3] != (cfg["num_cams"], 3) or tuple(images.shape[-2:]) != tuple(cfg["image_hw"]):
            raise ValueError("Images must match configured [B,V,3,H,W]")
        if projection_matrices.shape != (*images.shape[:2], 4, 4):
            raise ValueError("Projection matrices must match image batch and camera dimensions")
        if projection_matrices.device != images.device:
            raise ValueError("Images and projection matrices must be on the same device")
        if image_wh is not None:
            expected = images.new_tensor([images.shape[-1], images.shape[-2]])
            if image_wh.shape != (*images.shape[:2], 2) or not torch.allclose(image_wh.to(expected), expected.expand_as(image_wh)):
                raise ValueError("image_wh must describe the preprocessed images")
        # The upstream BEV encoder and pooling use FP32, including under a caller's AMP context.
        with torch.autocast(device_type=images.device.type, enabled=False):
            batch, views = images.shape[:2]
            features = self.img_neck(self.img_backbone(images.float().flatten(0, 1)))
            if tuple(features.shape[-2:]) != (images.shape[-2] // 16, images.shape[-1] // 16):
                raise ValueError("Image backbone/FPN must produce stride-16 features")
            features = features.reshape(batch, views, *features.shape[1:])
            bev = self.img_view_transformer(features, projection_matrices.float(), images.shape[-2:])
            bev = self.img_bev_encoder_neck(self.img_bev_encoder_backbone(bev))
            return self.occ_head(bev)

    def predict_labels(self, images, projection_matrices, image_wh=None):
        return self(images, projection_matrices, image_wh).argmax(dim=1)
