"""Distributed execution, update schedules and complete training checkpoints."""
from __future__ import annotations

import copy
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler


@dataclass
class Context:
    rank: int
    world_size: int
    device: torch.device

    @classmethod
    def initialize(cls, requested="cuda"):
        world, rank = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("RANK", 0))
        if requested.startswith("cuda"):
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is required for this training configuration")
            device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
            torch.cuda.set_device(device)
        else:
            device = torch.device(requested)
        if world > 1 and not dist.is_initialized():
            dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
        return cls(rank, world, device)


def autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    if precision != "bf16":
        raise ValueError("Supported training precision: fp32 or bf16")
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lr_multiplier(step, *, total_updates, warmup_updates=1000, min_lr_ratio=.01,
                  warmup_start_ratio=None, last_update_min=False):
    """LR of the next optimizer update, indexed by completed updates."""
    if not 0 <= warmup_updates < total_updates or not 0 <= min_lr_ratio <= 1:
        raise ValueError("Invalid warmup/cosine schedule")
    if step < warmup_updates:
        if warmup_start_ratio is None:
            return (step + 1) / max(warmup_updates, 1)
        return warmup_start_ratio + (1 - warmup_start_ratio) * step / max(warmup_updates - 1, 1)
    decay_start = max(0, warmup_updates - 1) if last_update_min else warmup_updates
    end = total_updates - int(last_update_min)
    progress = min(1., max(0., (step - decay_start) / max(end - decay_start, 1)))
    return min_lr_ratio + (1 - min_lr_ratio) * .5 * (1 + math.cos(math.pi * progress))


class EpochBatchSampler(Sampler):
    """Deterministic epoch sharding with resumable batch offset.

    Equal-length rank shards pad at most world_size-1 anchors at epoch end.
    No anchor is discarded; the last accumulation group uses its actual size.
    """
    def __init__(self, size, batch_size, *, rank=0, world_size=1, seed=0,
                 epoch=0, start_batch=0, shuffle=True):
        if min(size, batch_size, world_size) < 1 or not 0 <= rank < world_size:
            raise ValueError("Invalid dataset/batch/distributed sizes")
        self.size, self.batch_size = size, batch_size
        self.rank, self.world_size, self.seed = rank, world_size, seed
        self.epoch, self.start_batch, self.shuffle = epoch, start_batch, shuffle
        if not 0 <= start_batch <= self.full_length:
            raise ValueError("Resume batch cursor exceeds this epoch")

    @property
    def full_length(self):
        return math.ceil(math.ceil(self.size / self.world_size) / self.batch_size)

    def __len__(self):
        return self.full_length - self.start_batch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(self.size, generator=generator).tolist() if self.shuffle else list(range(self.size))
        padded = math.ceil(self.size / self.world_size) * self.world_size
        order += (order * math.ceil((padded - self.size) / self.size))[:padded - self.size]
        shard = order[self.rank:padded:self.world_size]
        for batch in range(self.start_batch, self.full_length):
            yield shard[batch * self.batch_size:(batch + 1) * self.batch_size]


class EMA:
    def __init__(self, model, decay=.999):
        if not 0 < decay < 1:
            raise ValueError("EMA decay must be in (0,1)")
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.decay, self.updates = float(decay), 0

    @torch.no_grad()
    def update(self, model):
        for name, target in self.model.state_dict().items():
            source = model.state_dict()[name].detach()
            if target.is_floating_point():
                target.lerp_(source, 1 - self.decay)
            else:
                target.copy_(source)
        self.updates += 1

    def state_dict(self):
        return {"model": self.model.state_dict(), "decay": self.decay, "updates": self.updates}

    def load_state_dict(self, state):
        if float(state["decay"]) != self.decay:
            raise ValueError("EMA decay changed on resume")
        self.model.load_state_dict(state["model"], strict=True)
        self.updates = int(state["updates"])


def all_finite(value, context):
    check = torch.tensor(int(bool(torch.isfinite(value).all())), device=context.device)
    if context.world_size > 1:
        dist.all_reduce(check, op=dist.ReduceOp.MIN)
    return bool(check)


def save_checkpoint(path, *, model, ema, optimizer, scheduler, cursor, context,
                    config, model_config, data_config, source_identity, updates_per_epoch=None, stats=None):
    local_rng = capture_rng()
    states = [None] * context.world_size
    if context.world_size > 1:
        dist.all_gather_object(states, local_rng)
    else:
        states[0] = local_rng
    if context.rank == 0:
        atomic_save({"format_version": 1, "stage": config["stage"], "model": model.state_dict(),
                     "ema": ema.state_dict() if ema else None,
                     "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                     "cursor": dict(cursor), "global_step": cursor["step"],
                     "updates_per_epoch": updates_per_epoch,
                     "config": config, "model_config": model_config, "data_config": data_config,
                     "source_identity": source_identity, "world_size": context.world_size,
                     "rng": states, "statistics": stats}, path)
    if context.world_size > 1:
        dist.barrier()


def restore_checkpoint(path, *, model, ema, optimizer, scheduler, context,
                       config, model_config, data_config, source_identity):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    for key, expected in (("config", config), ("model_config", model_config),
                          ("data_config", data_config), ("source_identity", source_identity),
                          ("world_size", context.world_size)):
        if saved.get(key) != expected:
            raise ValueError(f"Resume {key} differs from the saved run")
    required = ("model", "optimizer", "scheduler", "cursor", "rng")
    if any(key not in saved for key in required) or len(saved["rng"]) != context.world_size:
        raise ValueError("Incomplete training checkpoint")
    model.load_state_dict(saved["model"], strict=True)
    if (ema is None) != (saved.get("ema") is None):
        raise ValueError("EMA presence changed on resume")
    if ema:
        ema.load_state_dict(saved["ema"])
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    cursor = saved["cursor"]
    if saved.get("global_step") != cursor["step"]:
        raise ValueError("Global step and training cursor disagree")
    if int(cursor.get("phase_step", cursor["step"])) != scheduler.last_epoch or (ema and ema.updates != int(cursor.get("phase_step", cursor["step"]))):
        raise ValueError("Optimizer/scheduler/EMA cursor mismatch")
    restore_rng(saved["rng"][context.rank])
    return cursor

def build_optimizer(model, settings, *, perception=False):
    lr, decay = float(settings["lr"]), float(settings.get("weight_decay", .01))
    if not perception:
        groups = [p for p in model.parameters() if p.requires_grad]
    else:
        grouped = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            multiplier = (settings.get("backbone_lr_mult", .1) if name.startswith("img_backbone.") else
                          settings.get("fpn_lr_mult", 1.) if name.startswith("img_neck.") else
                          settings.get("offset_lr_mult", .1) if "sampling_offset" in name else 1.)
            grouped.setdefault(float(multiplier), []).append(parameter)
        groups = [{"params": params, "lr": lr * multiplier} for multiplier, params in grouped.items()]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=decay,
                             betas=tuple(settings.get("betas", [.9, .999])), eps=float(settings.get("eps", 1e-8)))
