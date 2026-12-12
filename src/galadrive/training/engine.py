"""Four-stage training with frozen online encoders and resumable DDP updates."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
import itertools
import json
import math
from pathlib import Path
import time
from typing import Callable

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from galadrive.config import load_config, project_path
from .runtime import (Context, EMA, EpochBatchSampler, all_finite, autocast, capture_rng, file_sha256,
                      lr_multiplier, restore_checkpoint, restore_rng, save_checkpoint, seed_everything)


@dataclass(frozen=True)
class TrainingBackend:
    """Representation-specific factories; execution and checkpointing stay shared."""
    stage: Callable
    dataset: Callable
    identity: Callable
    optimizer: Callable
    statistics: Callable
    statistics_kinds: tuple[str, ...]


def default_backend():
    from .components import Stage
    from .runtime import build_optimizer
    from .data import dataset_from_config
    from .statistics import prepare_statistics
    return TrainingBackend(Stage, dataset_from_config, source_identity, build_optimizer,
                           prepare_statistics, ("gaussian", "wam"))


def to_device(batch, device):
    return {key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
            for key, value in batch.items()}


def log_record(path, event, context):
    if context.rank == 0:
        event = {"time": datetime.now(timezone.utc).isoformat(), **event}
        line = json.dumps(event, allow_nan=False)
        print(line, flush=True)
        with Path(path).open("a") as stream:
            stream.write(line + "\n")


def make_loader(dataset, settings, context, *, epoch=0, start_batch=0, shuffle=True):
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(epoch)
    sampler = EpochBatchSampler(len(dataset), int(settings["batch_size"]), rank=context.rank,
                               world_size=context.world_size, seed=int(settings.get("seed", 1701)),
                               epoch=epoch, start_batch=start_batch, shuffle=shuffle)
    generator = torch.Generator().manual_seed(int(settings.get("seed", 1701)) + epoch + context.rank)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=int(settings.get("workers", 0)),
                        pin_memory=context.device.type == "cuda", generator=generator)
    return loader, sampler


def source_identity(config, model_config, data_config):
    required = {"conditioning": data_config["paths"].get("conditioning_stats")}
    indices = data_config["indices"]
    stage = config["stage"]
    main = "navtrain" if stage == "joint_finetune" else "train_windows" if stage == "world_pretrain" else "train_frames"
    required[main] = indices[main]
    if stage != "perception":
        required["perception"] = model_config["checkpoints"]["perception"]
        required["gaussian_stats"] = model_config["checkpoints"]["gaussian_stats"]
    if stage in ("world_pretrain", "joint_finetune"):
        required["autoencoder"] = model_config["checkpoints"]["autoencoder"]
        required["wam_stats"] = model_config["checkpoints"]["wam_stats"]
    if stage == "perception":
        required["opus_initialization"] = config.get("opus_checkpoint")
    if stage == "joint_finetune":
        required["world_initialization"] = config["init_checkpoint"]
    return {name: file_sha256(project_path(path)) for name, path in required.items() if path}


def update_group(train_model, stage, batches, optimizer, settings, context):
    counts = torch.tensor(sum(len(batch["images"]) for batch in batches), dtype=torch.float64, device=context.device)
    if context.world_size > 1:
        dist.all_reduce(counts)
    optimizer.zero_grad(set_to_none=True)
    accumulated = {}
    for index, cpu_batch in enumerate(batches):
        batch = to_device(cpu_batch, context.device)
        sync = train_model.no_sync() if isinstance(train_model, DistributedDataParallel) and index + 1 < len(batches) else nullcontext()
        weight = context.world_size * len(batch["images"]) / float(counts)
        with sync:
            with autocast(context.device, settings.get("precision", "bf16")):
                losses = stage.loss(train_model, batch)
                total = losses["loss_total"] * weight
            if not all_finite(total, context):
                raise FloatingPointError("Nonfinite loss; no optimizer update was applied")
            total.backward()
        for name, value in losses.items():
            if torch.is_tensor(value) and value.numel() == 1:
                accumulated[name] = accumulated.get(name, 0.) + float(value.detach()) * weight
    norm = torch.nn.utils.clip_grad_norm_(train_model.parameters(), float(settings.get("grad_clip", 1.)), error_if_nonfinite=False)
    if not all_finite(norm, context):
        raise FloatingPointError("Nonfinite gradients; no optimizer update was applied")
    optimizer.step()
    names = sorted(accumulated)
    values = torch.tensor([accumulated[n] for n in names], device=context.device, dtype=torch.float64)
    if context.world_size > 1:
        dist.all_reduce(values)
        values /= context.world_size
    return dict(zip(names, values.cpu().tolist())), float(norm)


@torch.no_grad()
def validate(stage, model, dataset, settings, context):
    rng = capture_rng()
    was_training = model.training
    model.eval()
    loader, _ = make_loader(dataset, settings, context, shuffle=False)
    total, count = 0., 0
    try:
        for raw in itertools.islice(loader, int(settings.get("validation_batches", 4))):
            batch = to_device(raw, context.device)
            with autocast(context.device, settings.get("precision", "bf16")):
                value = stage.loss(model, batch)["loss_total"]
            if not all_finite(value, context):
                raise FloatingPointError("Nonfinite validation loss")
            total += float(value) * len(batch["images"])
            count += len(batch["images"])
        values = torch.tensor([total, count], device=context.device, dtype=torch.float64)
        if context.world_size > 1:
            dist.all_reduce(values)
        return float(values[0] / values[1].clamp_min(1))
    finally:
        model.train(was_training)
        restore_rng(rng)


def train(config, model_config, data_config, context, *, resume=None, max_updates=None, backend=None):
    backend = default_backend() if backend is None else backend
    settings = dict(config["training"])
    expected_world = int(settings.get("expected_world_size", context.world_size))
    if context.world_size != expected_world:
        raise ValueError(f"This recipe requires {expected_world} ranks; received {context.world_size}")
    effective = int(settings["batch_size"]) * int(settings.get("accumulation_steps", 1)) * context.world_size
    if effective != int(settings.get("global_batch", effective)):
        raise ValueError("batch_size * accumulation_steps * world_size differs from global_batch")
    seed_everything(int(settings.get("seed", 1701)))
    output = project_path(settings["output_dir"])
    if not resume and (output / "latest.pt").exists():
        raise FileExistsError("Run already exists; use --resume or another output_dir")
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / "train.jsonl"
    stage = backend.stage(config, model_config, context.device, resume=bool(resume))
    seed_everything(int(settings.get("seed", 1701)) + context.rank)
    data = backend.dataset(data_config, config["stage"])
    validation = None
    if int(settings.get("validation_every", 0)) > 0:
        validation = backend.dataset(data_config, config["stage"], split="val")
    identity = backend.identity(config, model_config, data_config)
    phases = settings.pop("phases", None) or [{}]
    cursor = {"step": 0, "phase": 0, "phase_step": 0, "epoch": 0, "batch": 0}
    if resume:
        cursor = torch.load(project_path(resume), map_location="cpu", weights_only=False)["cursor"]
    initial_phase = int(cursor["phase"])
    if not 0 <= initial_phase < len(phases):
        raise ValueError("Resume phase cursor is outside the configured schedule")
    for phase_index in range(initial_phase, len(phases)):
        phase = phases[phase_index]
        current = {**settings, **{key: value for key, value in phase.items() if key != "loss"}}
        if config["stage"] == "perception":
            stage.set_loss({**config.get("loss", {}), **phase.get("loss", {})})
        _, sampler = make_loader(data, current, context)
        updates_per_epoch = math.ceil(sampler.full_length / int(current.get("accumulation_steps", 1)))
        total_updates = int(current.get("max_steps", 0)) or int(current["epochs"]) * updates_per_epoch
        optimizer = backend.optimizer(stage.model, current, perception=config["stage"] == "perception")
        schedule_updates = int(current.get("schedule_max_steps", 0)) or int(current.get("schedule_epochs", 0)) * updates_per_epoch or total_updates
        if schedule_updates < total_updates:
            raise ValueError("Schedule horizon cannot be shorter than the phase budget")
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, partial(
            lr_multiplier, total_updates=schedule_updates, warmup_updates=int(current.get("warmup_steps", 0)),
            min_lr_ratio=float(current.get("min_lr_ratio", .01)),
            warmup_start_ratio=current.get("warmup_start_ratio"),
            last_update_min=bool(current.get("last_update_min", config["stage"] == "perception"))))
        ema = EMA(stage.model, float(current["ema_decay"])) if float(current.get("ema_decay", 0)) else None
        if resume and phase_index == initial_phase:
            cursor = restore_checkpoint(project_path(resume), model=stage.model, ema=ema,
                       optimizer=optimizer, scheduler=scheduler, context=context, config=config,
                       model_config=model_config, data_config=data_config, source_identity=identity)
            batch, epoch = cursor["batch"], cursor["epoch"]
            accumulation = int(current.get("accumulation_steps", 1))
            completed = epoch * updates_per_epoch + batch // accumulation
            if (epoch < 0 or not 0 <= batch < sampler.full_length or batch % accumulation
                    or completed != cursor["phase_step"] or completed > total_updates
                    or (phase_index == 0 and completed != cursor["step"])):
                raise ValueError("Resume epoch/batch cursor disagrees with its optimizer updates")
        else:
            cursor.update(phase=phase_index, phase_step=0, epoch=0, batch=0)
        model = stage.model.train()
        if context.world_size > 1:
            model = DistributedDataParallel(model, device_ids=[context.device.index] if context.device.type == "cuda" else None)
        log_record(log_path, {"event": "phase_start", "phase": phase_index, "stage": config["stage"],
                   "total_updates": total_updates, "updates_per_epoch": updates_per_epoch,
                   "dataset_size": len(data), "global_batch": effective,
                   "trainable_parameters": sum(p.numel() for p in stage.model.parameters() if p.requires_grad)}, context)
        while cursor["phase_step"] < total_updates:
            if max_updates is not None and cursor["step"] >= max_updates:
                return
            loader, batch_sampler = make_loader(data, current, context, epoch=cursor["epoch"], start_batch=cursor["batch"])
            iterator = iter(loader)
            stopping = False
            while True:
                group = list(itertools.islice(iterator, int(current.get("accumulation_steps", 1))))
                if not group:
                    break
                start = time.perf_counter()
                lr_used = [param_group["lr"] for param_group in optimizer.param_groups]
                losses, norm = update_group(model, stage, group, optimizer, current, context)
                scheduler.step()
                if ema:
                    ema.update(stage.model)
                cursor["step"] += 1
                cursor["phase_step"] += 1
                cursor["batch"] += len(group)
                if cursor["batch"] == batch_sampler.full_length:
                    cursor["epoch"] += 1
                    cursor["batch"] = 0
                finished = cursor["phase_step"] == total_updates
                stopping = max_updates is not None and cursor["step"] >= max_updates
                if cursor["step"] == 1 or cursor["step"] % int(current.get("log_every", 20)) == 0 or finished or stopping:
                    log_record(log_path, {"event": "train", **cursor, **losses, "grad_norm": norm,
                               "lr_used": lr_used, "lr_next": [g["lr"] for g in optimizer.param_groups],
                               "seconds_per_update": time.perf_counter()-start}, context)
                if validation is not None and (cursor["step"] % int(current["validation_every"]) == 0 or finished):
                    val = validate(stage, ema.model if ema else stage.model, validation, current, context)
                    log_record(log_path, {"event": "validation", "step": cursor["step"], "loss_total": val,
                               "weights": "ema" if ema else "model"}, context)
                if cursor["step"] % int(current.get("save_every", 5000)) == 0 or finished or stopping:
                    save_checkpoint(output / "latest.pt", model=stage.model, ema=ema, optimizer=optimizer,
                                    scheduler=scheduler, cursor=cursor, context=context, config=config,
                                    model_config=model_config, data_config=data_config,
                                    source_identity=identity, updates_per_epoch=updates_per_epoch,
                                    stats=stage.statistics)
                if finished or stopping:
                    break
            if stopping:
                return
        del model
    log_record(log_path, {"event": "complete", "stage": config["stage"], "step": cursor["step"]}, context)


def main(argv=None, *, backend=None):
    backend = default_backend() if backend is None else backend
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--resume", help="Full optimizer/scheduler/RNG checkpoint, not inference weights")
    parser.add_argument("--prepare-stats", choices=backend.statistics_kinds)
    parser.add_argument("--max-updates", type=int, help="Stop after this global update without shortening the LR schedule")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    model_config = load_config(config["model_config"])
    data_config = load_config(config["data_config"])
    context = Context.initialize(config["training"].get("device", "cuda"))
    try:
        if args.prepare_stats:
            if context.world_size != 1 or args.resume:
                raise ValueError("Prepare statistics once on one process, without --resume")
            backend.statistics(config, model_config, data_config, args.prepare_stats, context.device)
        else:
            if args.max_updates is not None and args.max_updates < 1:
                raise ValueError("--max-updates must be positive")
            train(config, model_config, data_config, context, resume=args.resume, max_updates=args.max_updates, backend=backend)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
