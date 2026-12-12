"""NAVSIM adaptation of GaussianSeed's progressive query decoder.

Architecture reference: Athameral/GUSD, commit
0a5ab9e59208a09fbd986c28a86b84b138c85f21, models/gusd/{gusd_transformer,
gusd_sampling,gusd_head}.py. This implementation uses ordinary PyTorch operators
and the existing mmseg ResNet/FPN builders, without importing the old mmdet stack.

Inputs must already be normalized, geometrically resized NAVSIM images and
occupancy-coordinate-to-image projections. No synthetic temporal history is made.
The default uses one timestamp and eight cameras. Gaussian attributes stay
probabilistic; this is not the positive-semantics GaussianFormer V1 interface.
"""
from __future__ import annotations

from typing import Any
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

UPSTREAM_COMMIT = "0a5ab9e59208a09fbd986c28a86b84b138c85f21"
DEFAULT_CONFIG = dict(
    image_hw=[320, 608], num_cams=8, num_frames=1, num_queries=800,
    embed_dim=256, refines=[2, 4, 8, 18, 36], num_classes=10,
    num_levels=4, num_groups=4, num_points=4, num_heads=8,
    mixing_out_points=32, ffn_channels=512, dropout=0.1,
    pc_range=[-50., -50., -3., 50., 50., 5.],
    scale_range=[0.01, 2.4], offset_scale=0.5,
    gs_param_encoder=True, checkpoint_decoder=True,
)


def model_config(config: dict | None = None) -> dict:
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(config or {})
    if cfg["num_frames"] != 1:
        raise ValueError("This NAVSIM adapter uses one real timestamp; temporal history is not fabricated")
    for key in ("num_cams", "num_queries", "embed_dim", "num_classes", "num_levels",
                "num_groups", "num_points", "num_heads", "mixing_out_points", "ffn_channels"):
        if not isinstance(cfg[key], int) or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not cfg["refines"] or any(not isinstance(r, int) or r <= 0 for r in cfg["refines"]):
        raise ValueError("refines must contain positive child counts")
    if cfg["embed_dim"] % cfg["num_groups"] or cfg["embed_dim"] % cfg["num_heads"]:
        raise ValueError("embed_dim must be divisible by num_groups and num_heads")
    bounds = cfg["pc_range"]
    if len(bounds) != 6 or any(bounds[i + 3] <= bounds[i] for i in range(3)):
        raise ValueError("pc_range must have positive extent on every axis")
    if len(cfg["scale_range"]) != 2 or not 0 < cfg["scale_range"][0] < cfg["scale_range"][1]:
        raise ValueError("scale_range must be strictly positive and increasing")
    return cfg


def _mlp(width: int, output: int, norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    for _ in range(2):
        layers.append(nn.Linear(width, width))
        if norm:
            layers.append(nn.LayerNorm(width))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(width, output))
    return nn.Sequential(*layers)


def _encoder(input_width: int, width: int) -> nn.Sequential:
    # Ordinary nonzero initialization is intentional: all-zero Linear layers
    # followed by ReLU make the upstream from-scratch GSPE branch permanently dead.
    return nn.Sequential(nn.Linear(input_width, width), nn.LayerNorm(width), nn.ReLU(),
                         nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU())


class AdaptiveMixing(nn.Module):
    """Query-conditioned groupwise channel and point mixing from GUSD."""
    def __init__(self, width: int, groups: int, points: int, out_points: int):
        super().__init__()
        self.groups, self.points, self.out_points = groups, points, out_points
        self.channels = width // groups
        self.channel_parameters = self.channels ** 2
        self.point_parameters = points * out_points
        self.parameter_generator = nn.Linear(width, groups * (self.channel_parameters + self.point_parameters))
        self.out_proj = nn.Linear(groups * out_points * self.channels, width)
        nn.init.zeros_(self.parameter_generator.weight)

    def forward(self, sampled: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
        b, q, g, p, c = sampled.shape
        parameters = self.parameter_generator(query).reshape(b * q, g, -1)
        channels, points = parameters.split([self.channel_parameters, self.point_parameters], dim=-1)
        channels = channels.reshape(b * q, g, c, c)
        points = points.reshape(b * q, g, self.out_points, p)
        value = sampled.reshape(b * q, g, p, c) @ channels
        value = F.relu(F.layer_norm(value, [p, c]))
        value = points @ value
        value = F.relu(F.layer_norm(value, [self.out_points, c]))
        return query + self.out_proj(value.reshape(b, q, -1))


class ImageSampling(nn.Module):
    """Grouped multiscale sampling; at most the first valid camera per point."""
    def __init__(self, cfg: dict):
        super().__init__()
        self.groups, self.points = cfg["num_groups"], cfg["num_points"]
        self.levels = cfg["num_levels"]
        width = cfg["embed_dim"]
        self.sampling_prototype = nn.Embedding(self.groups * self.points, 3)
        self.sampling_offset = nn.Linear(width, self.groups * self.points * 3)
        self.scale_weights = nn.Linear(width, self.groups * self.points * self.levels)
        nn.init.normal_(self.sampling_prototype.weight)
        nn.init.zeros_(self.sampling_offset.weight)
        nn.init.uniform_(self.sampling_offset.bias, -0.5, 0.5)

    def forward(self, world_points: torch.Tensor, query: torch.Tensor,
                features: list[torch.Tensor], projection: torch.Tensor,
                image_wh: torch.Tensor) -> torch.Tensor:
        b, q, _, _ = world_points.shape
        n = projection.shape[1]
        g, p = self.groups, self.points
        center = world_points.mean(dim=2, keepdim=True)
        spread = (world_points.std(dim=2, keepdim=True) if world_points.shape[2] > 1
                  else torch.ones_like(center))
        offset = self.sampling_offset(query).reshape(b, q, g * p, 3)
        samples = center + self.sampling_prototype.weight[None, None] * spread + offset
        homogeneous = torch.cat([samples, torch.ones_like(samples[..., :1])], dim=-1)
        projected = torch.einsum("bnij,bqpj->bnqpi", projection, homogeneous)
        depth = projected[..., 2]
        uv = projected[..., :2] / depth.clamp_min(1e-5)[..., None]
        uv = uv / image_wh[:, :, None, None, :]
        valid = ((depth > 1e-5) & (uv[..., 0] > 0) & (uv[..., 0] < 1)
                 & (uv[..., 1] > 0) & (uv[..., 1] < 1))
        # Select an actual visible camera. Invalid samples are zeroed explicitly;
        # behind-camera points must not accidentally read camera zero.
        view = valid.to(torch.int64).argmax(dim=1)
        selected_uv = uv.permute(0, 2, 3, 1, 4).gather(
            3, view[..., None, None].expand(b, q, g * p, 1, 2)).squeeze(3)
        z = view.to(uv.dtype) / max(n - 1, 1)
        locations = torch.cat([selected_uv, z[..., None]], dim=-1)
        locations = locations.reshape(b, q, g, p, 3).permute(0, 2, 1, 3, 4)
        grid = (locations.reshape(b * g, q, p, 1, 3) * 2 - 1).contiguous()
        weights = self.scale_weights(query).reshape(b, q, g, p, self.levels).softmax(-1)
        weights = weights.permute(0, 2, 1, 3, 4).reshape(b * g, q, p, self.levels)
        result = None
        for level, feat in enumerate(features):
            _, cameras, width, h, w = feat.shape
            channels = width // g
            value = feat.reshape(b, cameras, g, channels, h, w)
            value = value.permute(0, 2, 3, 1, 4, 5).reshape(b * g, channels, cameras, h, w)
            sampled = F.grid_sample(value, grid, mode="bilinear", padding_mode="zeros", align_corners=True)[..., 0]
            sampled = sampled * weights[..., level][:, None]
            result = sampled if result is None else result + sampled
        result = result.reshape(b, g, -1, q, p).permute(0, 3, 1, 4, 2)
        keep = valid.any(dim=1).reshape(b, q, g, p, 1)
        return result * keep.to(result.dtype)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: dict, previous_children: int, children: int, last: bool):
        super().__init__()
        self.cfg, self.num_children = cfg, children
        width = cfg["embed_dim"]
        self.position_encoder = _encoder(previous_children * 3, width)
        self.gs_param_encoder = (_encoder(children * (8 + cfg["num_classes"]), width)
                                 if cfg["gs_param_encoder"] and not last else None)
        self.sampling = ImageSampling(cfg)
        self.mixing = AdaptiveMixing(width, cfg["num_groups"], cfg["num_points"], cfg["mixing_out_points"])
        self.self_attn = nn.MultiheadAttention(width, cfg["num_heads"], dropout=cfg["dropout"], batch_first=True)
        self.gen_tau = nn.Linear(width, cfg["num_heads"])
        nn.init.zeros_(self.gen_tau.weight)
        nn.init.uniform_(self.gen_tau.bias, 0., 2.)
        self.ffn = nn.Sequential(nn.Linear(width, cfg["ffn_channels"]), nn.ReLU(), nn.Dropout(cfg["dropout"]),
                                 nn.Linear(cfg["ffn_channels"], width), nn.Dropout(cfg["dropout"]))
        # Upstream mmcv positional dropout is attn_drop only; projection/residual
        # dropout stay zero. Do not add another dropout to the residual output.
        self.attn_dropout = nn.Identity()
        self.norm1, self.norm2, self.norm3 = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.cls_branch = _mlp(width, children * (8 + cfg["num_classes"]))
        self.reg_branch = _mlp(width, children * 3, norm=False)
        self.register_buffer("pc_min", torch.tensor(cfg["pc_range"][:3], dtype=torch.float32))
        self.register_buffer("pc_extent", torch.tensor(cfg["pc_range"][3:], dtype=torch.float32) - self.pc_min)

    def forward(self, normalized_points: torch.Tensor, query: torch.Tensor,
                features: list[torch.Tensor], projection: torch.Tensor,
                image_wh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, q = query.shape[:2]
        world_points = normalized_points * self.pc_extent + self.pc_min
        query = query + self.position_encoder(normalized_points.flatten(2))
        query = self.norm1(self.mixing(self.sampling(world_points, query, features, projection, image_wh), query))
        centers = world_points.mean(dim=2)
        # Match upstream direct norm: cdist's matmul shortcut can produce
        # nonzero self-distance in FP32 at NAVSIM coordinate magnitudes.
        distance = -(centers[:, :, None] - centers[:, None, :]).norm(dim=-1).detach()
        tau = self.gen_tau(query).transpose(1, 2)
        attention_mask = (distance[:, None] * tau[..., None]).flatten(0, 1)
        attended = self.self_attn(query, query, query, attn_mask=attention_mask, need_weights=False)[0]
        query = self.norm2(query + self.attn_dropout(attended))
        query = self.norm3(query + self.ffn(query))
        delta = self.cfg["offset_scale"] * self.reg_branch(query).reshape(b, q, self.num_children, 3)
        points = (centers[:, :, None] + delta - self.pc_min) / self.pc_extent
        raw = self.cls_branch(query).reshape(b, q, self.num_children, 8 + self.cfg["num_classes"])
        # Always execute feedback, including inference. Upstream conditionally
        # skipped it in eval unless output_all_gs=True.
        if self.gs_param_encoder is not None:
            query = query + self.gs_param_encoder(raw.detach().flatten(2))
        return points, raw, query


def build_image_encoder(cfg: dict) -> tuple[nn.Module, nn.Module]:
    """Build ResNet-50 and FPN without downloading weights."""
    try:
        # Legacy MMSeg may not re-export build_neck from mmseg.models.
        # Use the native builder module shared by GaussianFormer.
        from mmseg.models.builder import build_backbone, build_neck
    except ImportError as exc:
        raise RuntimeError("Gaussian Perception requires the pinned MMSegmentation environment") from exc
    backbone = build_backbone(dict(type="ResNet", depth=50, num_stages=4,
        out_indices=(0, 1, 2, 3), frozen_stages=0,
        norm_cfg=dict(type="BN", requires_grad=True), norm_eval=True,
        style="pytorch", with_cp=False))
    neck = build_neck(dict(type="FPN", in_channels=[256, 512, 1024, 2048],
                          out_channels=cfg["embed_dim"], num_outs=cfg["num_levels"]))
    for module in (backbone, neck):
        if hasattr(module, "init_weights"):
            module.init_weights()
    return backbone, neck


class GaussianPerception(nn.Module):
    def __init__(self, config: dict | None = None, backbone: nn.Module | None = None,
                 neck: nn.Module | None = None):
        super().__init__()
        self.config = model_config(config)
        cfg = self.config
        if backbone is None:
            if neck is not None:
                raise ValueError("A supplied neck requires an explicitly supplied backbone")
            backbone, neck = build_image_encoder(cfg)
        self.img_backbone = backbone
        self.img_neck = neck if neck is not None else nn.Identity()
        self.init_points = nn.Embedding(cfg["num_queries"], 3)
        nn.init.uniform_(self.init_points.weight, 0., 1.)
        children = cfg["refines"]
        previous = [1] + list(children[:-1])
        self.decoder_layers = nn.ModuleList([
            DecoderLayer(cfg, old, new, i == len(children) - 1)
            for i, (old, new) in enumerate(zip(previous, children))])
        self.register_buffer("pc_min", torch.tensor(cfg["pc_range"][:3], dtype=torch.float32))
        self.register_buffer("pc_extent", torch.tensor(cfg["pc_range"][3:], dtype=torch.float32) - self.pc_min)

    def _decode(self, points: torch.Tensor, raw: torch.Tensor) -> dict[str, Any]:
        b, q, r, _ = points.shape
        world = points * self.pc_extent + self.pc_min
        means = points.clamp(1e-5, 1 - 1e-5) * self.pc_extent + self.pc_min
        smin, smax = self.config["scale_range"]
        # Official gs_seed_scales is computed but unused in the pinned commit:
        # the executed head maps every layer to this same scale_range.
        scales = smin + (smax - smin) * raw[..., :3].sigmoid()
        quaternion = raw[..., 3:7]
        identity = torch.zeros_like(quaternion)
        identity[..., 0] = 1
        quaternion = torch.where(quaternion.norm(dim=-1, keepdim=True) > 1e-8,
                                 F.normalize(quaternion, dim=-1), identity)
        opacity = raw[..., 7].sigmoid()
        return dict(means=means.reshape(b, q * r, 3), points=world.reshape(b, q * r, 3),
                    scales=scales.reshape(b, q * r, 3),
                    quaternions=quaternion.reshape(b, q * r, 4),
                    opacities=opacity.reshape(b, q * r),
                    semantics=raw[..., 8:].softmax(dim=-1).reshape(b, q * r, self.config["num_classes"]),
                    grouped_scales=scales, grouped_opacities=opacity, num_queries=q, refines=r)

    def forward(self, images: torch.Tensor, lidar2img: torch.Tensor,
                image_wh: torch.Tensor) -> dict[str, Any]:
        if images.ndim != 5 or images.shape[1] != self.config["num_cams"] or images.shape[2] != 3:
            raise ValueError("Expected images [batch, num_cams, 3, height, width]")
        b, n, _, h, w = images.shape
        if lidar2img.shape != (b, n, 4, 4) or image_wh.shape != (b, n, 2):
            raise ValueError("Projection/image_wh dimensions must match all samples and cameras")
        if not bool(torch.isfinite(lidar2img).all()) or not bool((image_wh > 0).all()):
            raise ValueError("Projections must be finite and image dimensions positive")
        projection = lidar2img.to(device=images.device, dtype=images.dtype)
        image_wh = image_wh.to(device=images.device, dtype=images.dtype)
        features = self.img_neck(self.img_backbone(images.reshape(b * n, 3, h, w)))
        if isinstance(features, torch.Tensor):
            features = [features]
        if len(features) != self.config["num_levels"]:
            raise ValueError("Backbone/FPN output count does not match num_levels")
        if any(f.ndim != 4 or f.shape[:2] != (b * n, self.config["embed_dim"]) for f in features):
            raise ValueError("Every FPN level must have embed_dim feature channels")
        features = [f.reshape(b, n, *f.shape[1:]) for f in features]
        normalized = self.init_points.weight[None, :, None].expand(b, -1, -1, -1)
        initial = normalized[:, :, 0] * self.pc_extent + self.pc_min
        query = images.new_zeros(b, self.config["num_queries"], self.config["embed_dim"])
        layers = []
        for layer in self.decoder_layers:
            normalized = normalized.detach()
            if self.training and self.config["checkpoint_decoder"]:
                normalized, raw, query = checkpoint(layer, normalized, query, features,
                                                     projection, image_wh, use_reentrant=False)
            else:
                normalized, raw, query = layer(normalized, query, features, projection, image_wh)
            layers.append(self._decode(normalized, raw))
        return dict(layers=layers, initial_points=initial)

    def encode(self, images, lidar2img, image_wh):
        layer = self(images, lidar2img, image_wh)["layers"][-1]
        return canonical_gaussians(layer)


def canonical_gaussians(layer):
    """Keep seed-major ordering while exposing the AE attribute convention."""
    return dict(means=layer["means"], scales=layer["scales"],
                rotations=layer["quaternions"], opacities=layer["opacities"].unsqueeze(-1),
                semantics=layer["semantics"])


def renderer_gaussians(attributes):
    """Convert decoded AE attributes to the renderer convention."""
    return dict(means=attributes["means"], scales=attributes["scales"],
                quaternions=attributes["rotations"],
                opacities=attributes["opacities"].squeeze(-1),
                semantics=attributes["semantics"])
