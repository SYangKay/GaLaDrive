"""Validate model behavior that cannot be inferred from tensor shapes."""
from collections.abc import Mapping

_WORLD_FIELDS = (
    "latent_dim", "num_latents", "world_horizon", "world_hidden_dim", "num_layers",
    "num_heads", "head_dim", "ego_input_dim", "ego_context_dim", "ego_context_tokens",
    "driving_command_classes", "history_frames", "time_embedding_scale", "dropout",
)
_ACTION_FIELDS = ("action_hidden_dim", "action_horizon", "action_dim")


def validate_wam_config(saved_config, expected_config, *, world_only=False):
    """Compare explicit flat WAM configs; memory policies are not model behavior."""
    if not isinstance(saved_config, Mapping) or not isinstance(expected_config, Mapping):
        raise ValueError("WAM checkpoints require explicit model_config.wam metadata")
    fields = _WORLD_FIELDS if world_only else _WORLD_FIELDS + _ACTION_FIELDS
    missing = [name for name in fields if name not in saved_config or name not in expected_config]
    if missing:
        raise ValueError(f"WAM architecture metadata is incomplete: {missing}")
    changed = {name: (saved_config[name], expected_config[name]) for name in fields
               if saved_config[name] != expected_config[name]}
    defaults = {"latent_std_floor": 1e-3}
    if not world_only:
        defaults["action_std_floor"] = (0.1, 0.1, 0.01)
    for name, default in defaults.items():
        saved, expected = saved_config.get(name, default), expected_config.get(name, default)
        if isinstance(default, tuple):
            saved, expected = tuple(saved), tuple(expected)
        if saved != expected:
            changed[name] = (saved, expected)
    if changed:
        raise ValueError(f"Checkpoint WAM behavior differs (saved, requested): {changed}")


def validate_wam_checkpoint(payload, expected_config, *, world_only=False, completed_epochs=None):
    """Require the release checkpoint's stage and architecture before loading weights."""
    if not isinstance(payload, Mapping):
        raise ValueError("WAM checkpoint must be a mapping")
    stage = "world_pretrain" if world_only else "joint_finetune"
    if payload.get("stage") != stage:
        raise ValueError(f"Expected a {stage} checkpoint with explicit model metadata")
    config = payload.get("model_config")
    saved_config = config.get("wam") if isinstance(config, Mapping) else None
    validate_wam_config(saved_config, expected_config, world_only=world_only)
    if completed_epochs is None:
        return
    training = payload.get("config", {}).get("training", {})
    cursor = payload.get("cursor", {})
    phases = training.get("phases") or [{}]
    if len(phases) != 1 or cursor.get("phase") != 0:
        raise ValueError(f"Expected one continuous {stage} schedule")
    recipe = {**training, **phases[0]}
    if (completed_epochs < 1 or recipe.get("epochs") != completed_epochs
            or recipe.get("max_steps") or cursor.get("epoch") != completed_epochs
            or cursor.get("batch") != 0):
        raise ValueError(f"Expected a completed {completed_epochs}-epoch {stage} checkpoint")
    step = payload.get("global_step")
    if (not isinstance(step, int) or step <= 0 or step != cursor.get("step")
            or step != cursor.get("phase_step") or step % completed_epochs):
        raise ValueError("World checkpoint update counts disagree with its completed epochs")
    schedule_steps = recipe.get("schedule_max_steps")
    schedule_epochs = recipe.get("schedule_epochs")
    if ((schedule_steps and schedule_steps != step)
            or (not schedule_steps and schedule_epochs and schedule_epochs != completed_epochs)):
        raise ValueError("World checkpoint precedes the end of its learning-rate schedule")
    per_epoch = payload.get("updates_per_epoch")
    if per_epoch is not None and step != completed_epochs * per_epoch:
        raise ValueError("World checkpoint update count differs from its epoch length")
    if payload.get("scheduler") is not None and payload["scheduler"].get("last_epoch") != step:
        raise ValueError("World checkpoint scheduler and global step disagree")
    if payload.get("ema") is not None and "updates" in payload["ema"] and payload["ema"]["updates"] != step:
        raise ValueError("World checkpoint EMA and global step disagree")
