import pytest

torch = pytest.importorskip("torch")

from galadrive.models.gaussian_ae import (
    GaussianAE, GaussianAELoss, GaussianSchema, GaussianStatsAccumulator,
    pack_gaussians, unpack_gaussians,
)
from galadrive.models.autoencoder.normalization import GaussianNormalizer, safe_logit


def attributes(batch=2, count=12):
    return dict(means=torch.randn(batch, count, 3),
                scales=torch.rand(batch, count, 3) + .1,
                rotations=torch.nn.functional.normalize(torch.randn(batch, count, 4), dim=-1),
                opacities=torch.rand(batch, count, 1) * .8 + .1,
                semantics=torch.randn(batch, count, 10).softmax(-1))


def test_shared_slots_receive_encoder_and_decoder_gradients():
    model = GaussianAE(dict(num_gaussians=12, num_latents=4, latent_dim=8,
                           hidden_dim=16, encoder_depth=1, decoder_depth=1,
                           num_heads=2, head_dim=8))
    assert model.encoder.input_embedding.slots is model.decoder.slots
    target = attributes()
    output = model(target)
    assert output["latent"].shape == (2, 4, 8)
    objective = GaussianAELoss(schema=model.schema)(output["reconstruction"], target)["total"]
    objective.backward()
    grad = model.decoder.slots.index.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_train_statistics_and_valid_attribute_roundtrip():
    schema = GaussianSchema(num_gaussians=12)
    target = attributes()
    accumulator = GaussianStatsAccumulator(schema)
    accumulator.update(target)
    normalizer = GaussianNormalizer(schema, accumulator.state_dict())
    restored = normalizer.denormalize(normalizer.normalize(target))
    for key in target:
        torch.testing.assert_close(restored[key], target[key], rtol=2e-5, atol=2e-6)
    assert torch.isfinite(safe_logit(torch.tensor([0., 1.], dtype=torch.bfloat16))).all()


def test_quaternion_sign_and_semantic_weighting():
    target = attributes()
    prediction = {k: v.clone() for k, v in target.items()}
    prediction["rotations"] *= -1
    prediction["semantics"][..., 1] += .1
    losses = GaussianAELoss()(prediction, target)
    assert losses["rotation"].abs() < 1e-6
    torch.testing.assert_close(losses["semantic"], torch.tensor(.02 / 11), atol=1e-7, rtol=1e-5)


def test_ordered_tensor_interface_roundtrip():
    target = attributes()
    restored = unpack_gaussians(pack_gaussians(target))
    for key in target:
        torch.testing.assert_close(restored[key], target[key])
