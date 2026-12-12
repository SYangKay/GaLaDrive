import torch
import torch.nn.functional as F

from galadrive.models.flow_matching import make_flow_batch
from galadrive.models.mot import WorldActionAttention
from galadrive.models.world_action import WorldActionModel
from galadrive.models.world_dit import WorldDiT


def config():
    return dict(latent_dim=4, num_latents=3, world_horizon=2, world_hidden_dim=16,
                num_layers=2, num_heads=2, head_dim=8, ego_input_dim=6,
                ego_context_dim=8, ego_context_tokens=2, driving_command_classes=5,
                history_frames=0, gradient_checkpointing=False)


def nonzero_model():
    torch.manual_seed(7)
    model = WorldActionModel(action_hidden_dim=16, action_horizon=2, **config()).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.1)
    return model


def inputs():
    return dict(current_latent=torch.randn(2, 3, 4), noisy_future_latents=torch.randn(2, 2, 3, 4),
                noisy_trajectory=torch.randn(2, 2, 3), world_timestep=torch.rand(2),
                action_timestep=torch.rand(2), ego_state=torch.randn(2, 6),
                driving_command=torch.tensor([1, 3]))


def test_attention_matches_explicit_paper_mask():
    torch.manual_seed(3)
    attn = WorldActionAttention(16, 16, num_heads=2, head_dim=8).eval()
    world, action = torch.randn(2, 9, 16), torch.randn(2, 2, 16)
    wp, ap = torch.arange(3).repeat_interleave(3), torch.arange(1, 3)
    actual = attn(world, action, clean_tokens=3, world_positions=wp, action_positions=ap)
    wq, wk, wv = attn.qkv(world, "world", wp)
    aq, ak, av = attn.qkv(action, "action", ap)
    q, k, v = torch.cat((wq, aq), 2), torch.cat((wk, ak), 2), torch.cat((wv, av), 2)
    mask = torch.zeros(11, 11, dtype=torch.bool)
    mask[:3, :3] = True
    mask[3:9, :9] = True
    mask[9:, :] = True
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).flatten(2)
    torch.testing.assert_close(actual[0], attn.world_out(expected[:, :9]))
    torch.testing.assert_close(actual[1], attn.action_out(expected[:, 9:]))


def test_world_is_independent_of_action_and_action_reads_future():
    model, data = nonzero_model(), inputs()
    world, action = model.forward_velocity(**data)
    other_action = dict(data, noisy_trajectory=data["noisy_trajectory"] + 5)
    torch.testing.assert_close(world, model.forward_velocity(**other_action)[0], rtol=0, atol=0)
    other_future = dict(data, noisy_future_latents=torch.randn_like(data["noisy_future_latents"]) * 5)
    assert not torch.allclose(action, model.forward_velocity(**other_future)[1], rtol=1e-6, atol=1e-8)


def test_action_loss_backpropagates_into_world_features():
    model, data = nonzero_model(), inputs()
    _, action = model.forward_velocity(**data)
    action.square().sum().backward()
    gradient = model.blocks[0].mixed_attention.world_qkv.weight.grad
    assert gradient is not None and gradient.abs().sum() > 0


def test_cached_w1a2_matches_recomputed_tau_zero_features():
    model, data = nonzero_model(), inputs()
    current, world, action = data["current_latent"], data["noisy_future_latents"], data["noisy_trajectory"]
    outputs = model.infer(current, data["ego_state"], data["driving_command"],
                          initial_world_noise=world, initial_action_noise=action)
    velocity = None
    for step in range(2):
        velocity, action_velocity = model.forward_velocity(
            current_latent=model.latent_normalizer.normalize(current), noisy_future_latents=world,
            noisy_trajectory=action, world_timestep=torch.zeros(2), action_timestep=torch.full((2,), step / 2),
            ego_state=data["ego_state"], driving_command=data["driving_command"],
        )
        action = action + action_velocity / 2
    torch.testing.assert_close(outputs["trajectory"], model.action_normalizer.denormalize(action))
    torch.testing.assert_close(outputs["future_latents"], model.latent_normalizer.denormalize(world + velocity))


def test_inference_uses_one_world_and_two_action_calls():
    model, data = nonzero_model(), inputs()
    calls = {"world": 0, "action": 0}
    original_world = model.prefill_future_world
    original_action = model.forward_action_velocity_cached

    def world(**kwargs):
        calls["world"] += 1
        assert torch.equal(kwargs["world_timestep"], torch.zeros(2))
        return original_world(**kwargs)

    def action(**kwargs):
        calls["action"] += 1
        return original_action(**kwargs)

    model.prefill_future_world = world
    model.forward_action_velocity_cached = action
    result = model.infer(data["current_latent"], data["ego_state"], data["driving_command"], return_future=False)
    assert calls == {"world": 1, "action": 2}
    assert set(result) == {"trajectory"}


def test_world_transfer_preserves_fresh_action_io_and_statistics():
    world = WorldDiT(**config())
    assert not any("action" in name for name in world.state_dict())
    joint = WorldActionModel(**config(), action_horizon=2, action_hidden_dim=16,
                             action_mean=torch.tensor([1., 2., 3.]), action_std=torch.tensor([2., 3., 4.]))
    before = {name: value.clone() for name, value in joint.state_dict().items()
              if name.startswith(("action_io.", "action_normalizer."))}
    joint.initialize_from_world(world.state_dict())
    for name, value in world.state_dict().items():
        torch.testing.assert_close(joint.state_dict()[name], value, rtol=0, atol=0)
    for name, value in before.items():
        torch.testing.assert_close(joint.state_dict()[name], value, rtol=0, atol=0)
    w = joint.blocks[0].mixed_attention.world_qkv.weight
    a = joint.blocks[0].mixed_attention.action_qkv.weight
    torch.testing.assert_close(w, a)
    assert w.data_ptr() != a.data_ptr()


def test_world_pretraining_ignores_trajectory_fields():
    world = WorldDiT(**config())
    batch = dict(current_latent=torch.randn(2, 3, 4), future_latents=torch.randn(2, 2, 3, 4),
                 future_trajectory=object(), ego_state=torch.randn(2, 6), driving_command=torch.tensor([1, 2]))
    output = world(batch)
    assert set(output) == {"loss_total", "loss_world"}
    output["loss_total"].backward()
    assert torch.isfinite(output["loss_total"])


def test_flow_path_uses_noise_to_data_velocity():
    clean, noise = torch.randn(2, 2, 3), torch.randn(2, 2, 3)
    flow = make_flow_batch(clean, noise=noise, timestep=torch.tensor([0., 1.]))
    torch.testing.assert_close(flow.noisy[0], noise[0])
    torch.testing.assert_close(flow.noisy[1], clean[1])
    torch.testing.assert_close(flow.target_velocity, clean - noise)
