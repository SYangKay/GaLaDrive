"""Strict, CPU-only OPUS image-encoder initialization for GaussianSeed.

The released OPUS and current NAVSIM models both use the canonical
``img_backbone.`` and ``img_neck.`` state_dict namespaces. Transfer is an
identity mapping within those namespaces, not a heuristic suffix match.
Decoder, query, Gaussian-head and optimizer state are never imported.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
from pathlib import Path

import torch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state_dict(saved):
    if not isinstance(saved, Mapping) or not saved:
        raise ValueError("OPUS checkpoint must contain a nonempty state_dict mapping")
    wrappers = [key for key in ("state_dict", "model") if key in saved]
    if len(wrappers) > 1:
        raise ValueError("Ambiguous checkpoint: both state_dict and model are present")
    wrapper = wrappers[0] if wrappers else None
    state = saved[wrapper] if wrapper else saved
    if not isinstance(state, Mapping) or not state:
        raise ValueError("OPUS checkpoint state_dict must be a nonempty mapping")
    normalized, prefix_counts = {}, set()
    for key, tensor in state.items():
        if not isinstance(key, str):
            raise ValueError("OPUS state_dict parameter names must be strings")
        clean, count = key, 0
        while clean.startswith("module."):
            clean = clean[len("module."):]
            count += 1
        if clean in normalized:
            raise ValueError(f"Duplicate key after module. prefix normalization: {clean}")
        normalized[clean] = tensor
        prefix_counts.add(count)
    if len(prefix_counts) != 1:
        raise ValueError("OPUS state_dict has inconsistent module. prefixes")
    return normalized, wrapper or "bare_state_dict", prefix_counts.pop()


def _module_plan(module, namespace: str, state: Mapping):
    expected = module.state_dict()
    if not expected:
        raise ValueError(f"Target {namespace} has no state; expected a complete R50/FPN module")
    prefix = namespace + "."
    source = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    parameter_names = set(dict(module.named_parameters()))
    # Only BatchNorm's historical tracking counter is optional. Do not allow a
    # parameter or arbitrary buffer ending in this name to bypass completeness.
    optional = set()
    for child_name, child in module.named_modules():
        if isinstance(child, torch.nn.modules.batchnorm._BatchNorm):
            key = (child_name + "." if child_name else "") + "num_batches_tracked"
            if key in expected:
                optional.add(key)
    missing = sorted(set(expected) - set(source) - optional)
    unexpected = sorted(set(source) - set(expected))
    errors = []
    for key in sorted(set(source) & set(expected)):
        value, target = source[key], expected[key]
        if not isinstance(value, torch.Tensor):
            errors.append(f"{key}: expected Tensor, got {type(value).__name__}")
        elif value.device.type == "meta" or value.layout != torch.strided or value.is_quantized:
            errors.append(f"{key}: unsupported tensor storage/layout")
        elif value.shape != target.shape:
            errors.append(f"{key}: shape {tuple(value.shape)} != {tuple(target.shape)}")
        elif value.is_complex() or value.is_floating_point() != target.is_floating_point():
            errors.append(f"{key}: incompatible dtype {value.dtype} -> {target.dtype}")
        elif not value.is_floating_point() and value.dtype != target.dtype:
            errors.append(f"{key}: incompatible buffer dtype {value.dtype} -> {target.dtype}")
        elif value.is_floating_point() and not bool(torch.isfinite(value).all()):
            errors.append(f"{key}: nonfinite values")
        elif value.is_floating_point() and not bool(torch.isfinite(value.to(dtype=target.dtype)).all()):
            errors.append(f"{key}: values overflow target dtype {target.dtype}")
    if missing or unexpected or errors:
        raise ValueError(f"Incomplete or incompatible OPUS {namespace}: "
                         f"missing={missing}; unexpected={unexpected}; mismatched={errors}")
    initialized = sorted(set(expected) - set(source))
    plan = dict(source)
    for key in initialized:
        plan[key] = expected[key]
    loaded = sorted(source)
    loaded_parameter_names = sorted(set(source) & parameter_names)
    loaded_buffer_names = sorted(set(source) - parameter_names)
    report = dict(
        namespace=namespace,
        loaded_keys=[prefix + key for key in loaded],
        loaded_tensor_count=len(loaded),
        loaded_numel=sum(source[key].numel() for key in loaded),
        loaded_parameter_tensor_count=len(loaded_parameter_names),
        loaded_parameter_numel=sum(source[key].numel() for key in loaded_parameter_names),
        expected_parameter_numel=sum(expected[key].numel() for key in parameter_names),
        parameter_coverage=1.0,
        loaded_buffer_keys=[prefix + key for key in loaded_buffer_names],
        initialized_optional_buffers=[prefix + key for key in initialized],
        dtype_conversions=[dict(key=prefix + key, source=str(source[key].dtype),
                                target=str(expected[key].dtype))
                           for key in loaded if source[key].dtype != expected[key].dtype],
    )
    return plan, report


def load_opus_r50_fpn(model, checkpoint_path) -> dict:
    """Validate both selected modules completely, then initialize their tensors.

    ``torch.load(weights_only=True)`` is deliberate. A checkpoint requiring
    arbitrary Python objects is rejected, never silently reloaded with unsafe
    pickle. Export its tensor state_dict in the trusted source environment if
    needed. All expected validation failures happen before either target module
    is changed. The SHA256 records the selected file identity, not publisher
    authentication. A mismatched/missing FPN is an error, not a partial success.
    """
    source_path = Path(checkpoint_path).expanduser().resolve(strict=True)
    if not source_path.is_file():
        raise ValueError(f"OPUS checkpoint is not a regular file: {source_path}")
    for name in ("img_backbone", "img_neck"):
        if not isinstance(getattr(model, name, None), torch.nn.Module):
            raise ValueError(f"Target model must expose {name} as a torch.nn.Module")
    digest = _sha256_file(source_path)
    saved = torch.load(source_path, map_location="cpu", weights_only=True)
    state, wrapper, prefix_count = _state_dict(saved)
    plans, reports = {}, {}
    for name in ("img_backbone", "img_neck"):
        plans[name], reports[name] = _module_plan(getattr(model, name), name, state)
    # No mutation above this line. In particular, an invalid neck cannot leave
    # an otherwise valid backbone partially initialized.
    for name in ("img_backbone", "img_neck"):
        getattr(model, name).load_state_dict(plans[name], strict=True)
    selected = ("img_backbone.", "img_neck.")
    ignored = sorted(key for key in state if not key.startswith(selected))
    return dict(
        initialization="opus_r50_fpn",
        scope="r50_and_fpn_only_fresh_decoder",
        path=str(source_path),
        sha256=digest,
        file_size_bytes=source_path.stat().st_size,
        source_format=wrapper,
        stripped_module_prefixes=prefix_count,
        load_policy="weights_only=True; strict identity mapping; validate both modules before load",
        source_authentication="file SHA256 recorded; publisher identity not independently authenticated",
        modules=reports,
        loaded_keys=sorted(key for report in reports.values() for key in report["loaded_keys"]),
        initialized_optional_buffers=sorted(key for report in reports.values()
                                            for key in report["initialized_optional_buffers"]),
        ignored_source_keys=ignored,
        ignored_source_key_count=len(ignored),
        untouched_target_keys=sorted(key for key in model.state_dict() if not key.startswith(selected)),
        decoder_loaded=False,
        optimizer_loaded=False,
    )
