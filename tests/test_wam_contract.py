import pytest

from galadrive.models.wam_contract import validate_wam_checkpoint, validate_wam_config


def config():
    return dict(latent_dim=32, num_latents=512, world_horizon=8, world_hidden_dim=768,
                num_layers=12, num_heads=12, head_dim=64, ego_input_dim=42,
                ego_context_dim=256, ego_context_tokens=4, driving_command_classes=5,
                history_frames=0, time_embedding_scale=1000., dropout=0.,
                action_hidden_dim=768, action_horizon=8, action_dim=3)


def test_history_mismatch_rejected_even_when_weight_shapes_match():
    with pytest.raises(ValueError, match="history_frames"):
        validate_wam_config(dict(config(), history_frames=1), config())


def test_metadata_is_required_not_inferred_from_state_shapes():
    with pytest.raises(ValueError, match="metadata"):
        validate_wam_checkpoint({"stage": "joint_finetune", "model": {}}, config())
    with pytest.raises(ValueError, match="metadata"):
        validate_wam_config({name: value for name, value in config().items() if name != "history_frames"}, config())


def test_checkpoint_stage_and_dimensions_are_checked():
    payload = {"stage": "joint_finetune", "model_config": {"wam": config()}}
    validate_wam_checkpoint(payload, config())
    with pytest.raises(ValueError, match="world_pretrain"):
        validate_wam_checkpoint(payload, config(), world_only=True)
    with pytest.raises(ValueError, match="world_horizon"):
        validate_wam_config(config(), dict(config(), world_horizon=6))


def test_memory_policy_can_change_without_changing_model_behavior():
    validate_wam_config(dict(config(), gradient_checkpointing=True),
                        dict(config(), gradient_checkpointing=False))
    validate_wam_config(dict(config(), action_std_floor=[.1, .1, .01]), config())


def test_joint_initialization_requires_the_end_of_the_world_schedule():
    cursor = {"epoch": 100, "batch": 0, "phase": 0, "step": 342700, "phase_step": 342700}
    payload = {"stage": "world_pretrain", "model_config": {"wam": config()},
               "config": {"training": {"epochs": 100}}, "cursor": cursor,
               "global_step": 342700, "updates_per_epoch": 3427}
    validate_wam_checkpoint(payload, config(), world_only=True, completed_epochs=100)
    # Epoch-trained checkpoints saved before epoch-length metadata was added.
    older = {key: value for key, value in payload.items() if key != "updates_per_epoch"}
    validate_wam_checkpoint(older, config(), world_only=True, completed_epochs=100)
    explicit_phase = {"training": {"phases": [{"epochs": 100, "schedule_epochs": 100}]}}
    validate_wam_checkpoint({**payload, "config": explicit_phase}, config(),
                            world_only=True, completed_epochs=100)
    for change in ({"cursor": {**cursor, "epoch": 99}},
                   {"cursor": {**cursor, "batch": 1}},
                   {"config": {"training": {"epochs": 200}}},
                   {"config": {"training": {"max_steps": 342700}}},
                   {"config": {"training": {"epochs": 100, "phases": [{"epochs": 200}]}}},
                   {"config": {"training": {"epochs": 100, "schedule_epochs": 200}}},
                   {"config": {"training": {"epochs": 100, "schedule_max_steps": 500000}}},
                   {"config": {"training": {"epochs": 100, "phases": [{"epochs": 100}, {"epochs": 3}]}}},
                   {"cursor": {**cursor, "phase": 1}},
                   {"global_step": 342701},
                   {"updates_per_epoch": 2000},
                   {"scheduler": {"last_epoch": 2700}},
                   {"ema": {"updates": 2700}}):
        with pytest.raises(ValueError):
            validate_wam_checkpoint({**payload, **change}, config(),
                                    world_only=True, completed_epochs=100)
