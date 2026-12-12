"""Check framewise geometry, posterior sampling, and valid-voxel objectives."""
import math

import pytest
import torch
from torch import nn

from occ_wam.models.losses import OccupancyVAELoss, occupancy_reconstruction_loss
from occ_wam.models.vae import OccupancyVAE, OccupancyVAEConfig
from occ_wam.models.vae_blocks import AttnBlock


def tiny_vae(**overrides):
    config = dict(grid_shape=[16, 24, 3], embedding_dim=2, base_channels=8,
                  channel_multipliers=[1, 2, 4, 8], num_res_blocks=2,
                  latent_channels=4, attention_resolutions=[4])
    return OccupancyVAE({**config, **overrides})


def test_framewise_shapes_mean_sampling_and_loss_backward():
    torch.manual_seed(11)
    model = tiny_vae().eval()
    labels = torch.randint(11, (2, 16, 24, 3))
    output = model(labels, sample=False)
    assert output["logits"].shape == (2, 11, 16, 24, 3)
    assert output["mean"].shape == output["logvar"].shape == (2, 4, 2, 3)
    assert output["latent"].shape == (2, 6, 4)
    torch.testing.assert_close(output["latent"], model.encode(labels))
    # Processing one frame separately leaves its posterior unchanged.
    torch.testing.assert_close(model.encode(labels[:1]), output["latent"][:1], rtol=1e-4, atol=1e-5)
    sampled = model(labels, sample=True)
    assert not torch.equal(sampled["latent"], output["latent"])
    loss = OccupancyVAELoss()(sampled, labels)
    torch.testing.assert_close(loss["total"], 10 * loss["ce"] + loss["lovasz"] + 5e-5 * loss["kl"])
    loss["total"].backward()
    assert model.encoder.conv_out.weight.grad.abs().sum() > 0
    assert model.decoder.conv_out.weight.grad.abs().sum() > 0
    assert model.class_embeds.weight.grad.abs().sum() > 0


def test_height_channel_fold_and_xy_token_order():
    model = tiny_vae()
    with torch.no_grad():
        model.class_embeds.weight.copy_(torch.arange(22).reshape(11, 2))
    labels = torch.zeros(1, 16, 24, 3, dtype=torch.long)
    labels[0, 3, 5] = torch.tensor([2, 4, 255])
    folded = model.embed_labels(labels)
    torch.testing.assert_close(folded[0, :, 3, 5], torch.tensor([4, 5, 8, 9, 20, 21.0]))
    spatial = torch.arange(24.0).reshape(1, 4, 2, 3)
    tokens = model.to_tokens(spatial)
    torch.testing.assert_close(tokens[0, 4], spatial[0, :, 1, 1])
    torch.testing.assert_close(model.from_tokens(tokens), spatial)


def test_decoder_preserves_xyz_axes_and_ties_class_embeddings():
    model = tiny_vae()
    features = torch.randn(1, 6, 16, 24)

    class FixedDecoder(nn.Module):
        def forward(self, tokens):
            return features

    model.decoder = FixedDecoder()
    logits = model.decode(torch.zeros(1, 6, 4))
    for x, y, z in ((0, 0, 0), (3, 7, 1), (15, 23, 2)):
        expected = model.class_embeds.weight @ features[0, 2 * z:2 * z + 2, x, y]
        torch.testing.assert_close(logits[0, :, x, y, z], expected)


def test_ignore_and_camera_mask_exclude_only_invalid_voxels():
    logits = torch.zeros(1, 11, 1, 1, 3, requires_grad=True)
    target = torch.tensor([[[[10, 255, 2]]]])
    mask = torch.tensor([[[[True, True, False]]]])
    terms = occupancy_reconstruction_loss(logits, target, mask)
    torch.testing.assert_close(terms["ce"], torch.tensor(math.log(11)))
    torch.testing.assert_close(terms["lovasz"], torch.tensor(10 / 11))
    (terms["ce"] + terms["lovasz"]).backward()
    assert logits.grad[..., 0].abs().sum() > 0
    assert logits.grad[..., 1:].abs().sum() == 0
    invalid = occupancy_reconstruction_loss(logits, torch.full_like(target, 255))
    assert invalid["ce"].item() == invalid["lovasz"].item() == 0
    assert invalid["ce"].requires_grad


def test_posterior_kl_sums_latent_variables_and_averages_frames():
    output = {"logits": torch.zeros(2, 11, 1, 1, 1),
              "mean": torch.ones(2, 4, 2, 3), "logvar": torch.zeros(2, 4, 2, 3)}
    terms = OccupancyVAELoss()(output, torch.full((2, 1, 1, 1), 255))
    torch.testing.assert_close(terms["kl"], torch.tensor(12.0))
    torch.testing.assert_close(terms["total"], torch.tensor(12 * 5e-5))


def test_sdpa_matches_upstream_single_head_attention():
    torch.manual_seed(17)
    block = AttnBlock(8).double()
    value = torch.randn(2, 8, 3, 5, dtype=torch.float64)
    hidden = block.norm(value)
    q = block.q(hidden).flatten(2).transpose(1, 2)
    k = block.k(hidden).flatten(2)
    v = block.v(hidden).flatten(2)
    attention = (q.bmm(k) * 8 ** -0.5).softmax(dim=-1)
    expected = value + block.proj_out(v.bmm(attention.transpose(1, 2)).reshape_as(value))
    torch.testing.assert_close(block(value), expected, rtol=1e-12, atol=1e-12)


def test_posterior_clamp_and_decoder_removal_preserve_mean_encoder():
    model = tiny_vae().eval()
    with torch.no_grad():
        model.encoder.conv_out.weight.zero_()
        model.encoder.conv_out.bias[:4].fill_(1)
        model.encoder.conv_out.bias[4:].fill_(100)
    labels = torch.zeros(1, 16, 24, 3, dtype=torch.long)
    mean, logvar = model.posterior(labels)
    assert mean.eq(1).all() and logvar.eq(20).all()
    before = model.encode(labels)
    online_ids = {id(p) for module in model.online_modules() for p in module.parameters()}
    model.drop_decoder()
    assert online_ids == {id(p) for p in model.parameters()}
    torch.testing.assert_close(model.encode(labels), before)
    with pytest.raises(RuntimeError, match="decoder was removed"):
        model.decode(before)


def test_production_grid_encodes_to_625_by_64_tokens():
    config = OccupancyVAEConfig()
    assert config.grid_shape == (200, 200, 16)
    assert config.base_channels == 64 and config.channel_multipliers == (1, 2, 4, 8)
    assert config.embedding_dim == 8 and config.num_res_blocks == 2
    # Retain production geometry and latent dimensions with a narrow CPU backbone.
    model = OccupancyVAE({**config.to_dict(), "base_channels": 8}).eval()
    with torch.inference_mode():
        tokens = model.encode(torch.full((1, 200, 200, 16), 10))
    assert tokens.shape == (1, 625, 64)


def test_invalid_labels_are_rejected_before_embedding_or_loss():
    model = tiny_vae()
    labels = torch.full((1, 16, 24, 3), 11)
    with pytest.raises(ValueError, match="class vocabulary"):
        model.encode(labels)
    with pytest.raises(ValueError, match="class vocabulary"):
        occupancy_reconstruction_loss(torch.zeros(1, 11, 16, 24, 3), labels)
