from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from galadrive.models.autoencoder.schema import GaussianSchema
from galadrive.statistics import RunningMoments


def safe_logit(value: Tensor, eps: float = 1e-5) -> Tensor:
    # In FP16/BF16 the upper bound otherwise rounds back to 1.
    value = value.float().clamp(eps, 1 - eps)
    return torch.log(value) - torch.log1p(-value)


def transformed_gaussian_fields(
    batch: Mapping[str, Tensor], schema: GaussianSchema
) -> dict[str, Tensor]:
    opacity = batch["opacities"].float()
    if schema.opacity_mode == "probability":
        opacity = safe_logit(opacity)
    semantics = batch["semantics"].float()
    if schema.semantic_mode == "probabilities":
        semantics = semantics.clamp_min(1e-8).log()
    return {
        "means": batch["means"].float(),
        "log_scales": batch["scales"].float().clamp_min(1e-8).log(),
        "rotations": F.normalize(batch["rotations"].float(), dim=-1),
        "opacities": opacity,
        "semantics": semantics,
        **({"features": batch["features"].float()} if schema.feature_dim else {}),
    }


class GaussianStatsAccumulator:
    def __init__(self, schema: GaussianSchema) -> None:
        self.schema = schema
        self.moments = {
            "means": RunningMoments(3),
            "log_scales": RunningMoments(3),
            "rotations": RunningMoments(4),
            "opacities": RunningMoments(1),
            "semantics": RunningMoments(schema.semantic_dim),
        }
        if schema.feature_dim:
            self.moments["features"] = RunningMoments(schema.feature_dim)

    def update(self, batch: Mapping[str, Tensor]) -> None:
        for name, value in transformed_gaussian_fields(batch, self.schema).items():
            self.moments[name].update(value)

    def state_dict(self) -> dict[str, Any]:
        fields = {}
        for name, moments in self.moments.items():
            mean, std = moments.result()
            fields[name] = {"mean": mean, "std": std, "count": moments.count}
        return {"version": 1, "schema": self.schema.to_dict(), "fields": fields}


class GaussianNormalizer(nn.Module):
    field_order = (
        "means",
        "log_scales",
        "rotations",
        "opacities",
        "semantics",
        "features",
    )

    def __init__(
        self, schema: GaussianSchema, stats: Mapping[str, Any] | None = None
    ) -> None:
        super().__init__()
        self.schema = schema
        if stats is not None and "schema" in stats:
            if GaussianSchema.from_dict(stats["schema"]) != schema:
                raise ValueError(
                    "Gaussian statistics schema differs from the tokenizer schema; "
                    "regenerate statistics for the declared representation"
                )
        widths = {
            "means": 3,
            "log_scales": 3,
            "rotations": 4,
            "opacities": 1,
            "semantics": schema.semantic_dim,
            "features": schema.feature_dim,
        }
        self.slices: dict[str, slice] = {}
        means, stds = [], []
        offset = 0
        fields = None if stats is None else stats.get("fields", stats)
        for name in self.field_order:
            width = widths[name]
            if width == 0:
                continue
            self.slices[name] = slice(offset, offset + width)
            offset += width
            if fields is None:
                means.append(torch.zeros(width))
                stds.append(torch.ones(width))
            else:
                field = fields[name]
                mean = torch.as_tensor(field["mean"]).float()
                std = torch.as_tensor(field["std"]).float()
                validate_statistics(mean, std, shape=(width,), name=name)
                means.append(mean)
                stds.append(std.clamp_min(1e-6))
        self.register_buffer("mean", torch.cat(means))
        self.register_buffer("std", torch.cat(stds))

    @property
    def dim(self) -> int:
        return self.mean.numel()

    def normalize(self, batch: Mapping[str, Tensor]) -> Tensor:
        fields = transformed_gaussian_fields(batch, self.schema)
        concatenated = torch.cat(
            [fields[name] for name in self.field_order if name in fields], dim=-1
        )
        return (concatenated - self.mean) / self.std

    def denormalize(self, value: Tensor) -> dict[str, Tensor]:
        """Invert normalization and enforce valid Gaussian attribute domains."""
        if value.shape[-1] != self.dim:
            raise ValueError(
                f"Expected last dimension {self.dim}, got {value.shape[-1]}"
            )
        transformed = value.float() * self.std + self.mean
        parts = {
            name: transformed[..., section] for name, section in self.slices.items()
        }
        rotations = F.normalize(parts["rotations"], dim=-1, eps=1e-6)
        opacities = parts["opacities"]
        if self.schema.opacity_mode == "probability":
            opacities = torch.sigmoid(opacities)
        semantics = parts["semantics"]
        if self.schema.semantic_mode == "probabilities":
            semantics = torch.softmax(semantics, dim=-1)
        result = {
            "means": parts["means"],
            "scales": parts["log_scales"].clamp(-20, 20).exp(),
            "rotations": rotations,
            "opacities": opacities,
            "semantics": semantics,
        }
        if self.schema.opacity_mode == "probability":
            # Preserve pre-sigmoid values for numerically stable BCE-with-logits.
            result["opacity_logits"] = parts["opacities"]
        if "features" in parts:
            result["features"] = parts["features"]
        return result


def validate_statistics(
    mean: Tensor, std: Tensor, *, shape: tuple[int, ...], name: str
) -> None:
    if tuple(mean.shape) != shape or tuple(std.shape) != shape:
        raise ValueError(f"Invalid {name} statistics shape; expected {shape}")
    if (
        not torch.isfinite(mean).all()
        or not torch.isfinite(std).all()
        or (std < 0).any()
    ):
        raise ValueError(
            f"Invalid {name} statistics: regenerate statistics containing NaN/Inf or negative std"
        )
