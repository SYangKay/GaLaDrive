import pytest

torch = pytest.importorskip("torch")
from torch import nn

from galadrive.models.perception import GaussianPerception
from galadrive.models.perception.renderer import (
    TorchReferenceRenderer, prepare_render_inputs, joint_prediction,
)
from galadrive.models.perception.losses import voxel_centers


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 16, 1)

    def forward(self, images):
        return [self.projection(images)]


def test_progressive_seed_expansion_and_canonical_fields():
    config = dict(num_queries=3, refines=[2, 4], embed_dim=16, num_heads=2,
                  num_groups=2, num_points=2, num_levels=1, mixing_out_points=2,
                  ffn_channels=32, dropout=0., checkpoint_decoder=False)
    model = GaussianPerception(config, backbone=TinyBackbone()).eval()
    images = torch.randn(1, 8, 3, 8, 8)
    projection = torch.eye(4).repeat(1, 8, 1, 1)
    image_wh = torch.full((1, 8, 2), 8.)
    output = model(images, projection, image_wh)
    assert [x["means"].shape[1] for x in output["layers"]] == [6, 12]
    canonical = model.encode(images, projection, image_wh)
    assert canonical["opacities"].shape == (1, 12, 1)
    torch.testing.assert_close(canonical["rotations"].norm(dim=-1), torch.ones(1, 12))
    torch.testing.assert_close(canonical["semantics"].sum(-1), torch.ones(1, 12))


def test_renderer_keeps_occupancy_independent_of_opacity():
    config = dict(pc_range=[0., 0., 0., 2., 2., 2.], grid_shape=[4, 4, 4],
                  grid_size=.5, num_classes=10)
    renderer = TorchReferenceRenderer(config)
    layer = dict(means=torch.tensor([[[.8, .7, .9]]], requires_grad=True),
                 scales=torch.full((1, 1, 3), .35),
                 quaternions=torch.tensor([[[1., 0., 0., 0.]]]),
                 opacities=torch.full((1, 1), .2), semantics=torch.full((1, 1, 10), .1))
    points = voxel_centers(config, torch.device("cpu"), batch=1)
    first = renderer(layer, points)
    second = renderer({**layer, "opacities": torch.full((1, 1), .9)}, points)
    torch.testing.assert_close(first["occupancy"], second["occupancy"])
    first["occupancy"].sum().backward()
    assert layer["means"].grad is not None and torch.isfinite(layer["means"].grad).all()


def test_render_projection_preserves_valid_attributes():
    means = torch.tensor([[[-50., 0., -3.], [51., -52., 6.]]])
    attributes = dict(means=means, scales=torch.ones(1, 2, 3),
                      rotations=torch.tensor([[[1., 0., 0., 0.], [1., 0., 0., 0.]]]),
                      opacities=torch.ones(1, 2, 1), semantics=torch.full((1, 2, 10), .1))
    prepared = prepare_render_inputs(attributes, {})
    torch.testing.assert_close(prepared["means"][:, :1], means[:, :1], rtol=0, atol=0)
    assert prepared["means"][0, 1, 0] < 50.
    assert means[0, 1, 0] == 51.
    rendered = dict(occupancy=torch.tensor([[.9, .1]]),
                    semantics=torch.nn.functional.one_hot(torch.tensor([[2, 4]]), 10).float())
    assert joint_prediction(rendered, (1, 1, 2)).flatten().tolist() == [2, 10]
