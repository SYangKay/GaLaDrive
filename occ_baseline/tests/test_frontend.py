"""Check calibrated lifting, sum pooling, and the raw-image occupancy path."""
import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from occ_wam.models.frontend import OCCPerception, load_backbone_weights
from occ_wam.models.frontend_lift_splat import LiftSplat, splat_sum, unproject_frustum


def test_homogeneous_unprojection_matches_intrinsics_extrinsics_and_image_transform():
    dtype = torch.float64
    theta = 0.43
    camera_to_scene = torch.eye(4, dtype=dtype)
    camera_to_scene[:3, :3] = torch.tensor([
        [math.cos(theta), 0, math.sin(theta)], [0, 1, 0],
        [-math.sin(theta), 0, math.cos(theta)]], dtype=dtype)
    camera_to_scene[:3, 3] = torch.tensor([1.1, -2.2, 0.6], dtype=dtype)
    intrinsic = torch.tensor([[500, 0, 312], [0, 480, 200], [0, 0, 1]], dtype=dtype)
    post = torch.tensor([[0.7, -0.1, -20], [0.1, 0.7, -10], [0, 0, 1]], dtype=dtype)
    intrinsic4 = torch.eye(4, dtype=dtype)
    intrinsic4[:3, :3] = intrinsic
    post4 = torch.eye(4, dtype=dtype)
    post4[:3, :3] = post
    projection = (post4 @ intrinsic4 @ torch.linalg.inv(camera_to_scene))[None, None]
    uv = torch.tensor([[[0, 0], [300, 0]], [[0, 190], [300, 190]]], dtype=dtype)
    depths = torch.tensor([1, 4, 10], dtype=dtype)
    actual = unproject_frustum(projection, uv, depths)[0, 0]
    pixels = torch.cat([uv, torch.ones_like(uv[..., :1])], -1)
    native_pixels = torch.einsum("ij,hwj->hwi", torch.linalg.inv(post), pixels)
    rays = torch.einsum("ij,hwj->hwi", torch.linalg.inv(intrinsic), native_pixels)
    camera_points = rays[None] * depths[:, None, None, None]
    expected = torch.einsum("ij,dhwj->dhwi", camera_to_scene[:3, :3], camera_points)
    expected += camera_to_scene[:3, 3]
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_sum_pooling_retains_upstream_boundary_rule_and_feature_gradients():
    points = torch.tensor([[[[[[-0.2, 0.1, 0.1], [1.2, 0.1, 0.1],
                               [1.4, 0.2, 0.2], [2.1, 0.1, 0.1]]]]]])
    probabilities = torch.tensor([[[[[0.25, 0.5, 0.75, 1.0]]]]], requires_grad=True)
    features = torch.tensor([[[[[2.0, 3.0, 5.0, 7.0]]]]], requires_grad=True)
    output = splat_sum(points, probabilities, features, [0, 0, 0, 2, 2, 1], [2, 2, 1])
    expected = torch.tensor([[[[0.5, 5.25], [0, 0]]]])
    torch.testing.assert_close(output, expected)
    output.sum().backward()
    torch.testing.assert_close(probabilities.grad, torch.tensor([[[[[2.0, 3.0, 5.0, 0.0]]]]]))
    torch.testing.assert_close(features.grad, torch.tensor([[[[[0.25, 0.5, 0.75, 0.0]]]]]))


def test_chunked_lifting_matches_full_depth_and_updates_learned_depth():
    torch.manual_seed(2)
    kwargs = dict(in_channels=3, context_channels=2, depth_bounds=[1, 5, 1],
                  pc_range=[0, 0, 0, 8, 8, 6], grid_shape=[8, 8, 2])
    chunked = LiftSplat(**kwargs, depth_chunk_size=1)
    full = LiftSplat(**kwargs, depth_chunk_size=4)
    full.load_state_dict(chunked.state_dict())
    features = torch.randn(1, 2, 3, 2, 2, requires_grad=True)
    projection = torch.eye(4)[None, None].repeat(1, 2, 1, 1)
    projection[:, :, 0, 0] = 2
    projection[:, :, 1, 1] = 2
    actual = chunked(features, projection, [4, 4])
    expected = full(features, projection, [4, 4])
    torch.testing.assert_close(actual, expected)
    spatial_weights = torch.arange(64).reshape(1, 1, 8, 8)
    (actual * spatial_weights).sum().backward()
    assert features.grad.abs().sum() > 0
    assert chunked.depth_net.weight.grad[:4].abs().sum() > 0


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, 4, 1)

    def forward(self, value):
        value = self.projection(value)
        return [F.avg_pool2d(value, 16), F.avg_pool2d(value, 32)]


def tiny_frontend():
    return OCCPerception(dict(image_hw=[32, 64], num_cams=2, image_feature_channels=[4, 4],
        image_channels=4, context_channels=2, bev_channels=4, head_channels=4,
        depth_bounds=[1, 5, 1], pc_range=[0, 0, 0, 8, 8, 6], grid_shape=[8, 8, 2]),
        backbone=TinyBackbone()).eval()


def test_raw_images_produce_xyz_logits_with_gradients_and_validate_calibration():
    torch.manual_seed(3)
    model = tiny_frontend()
    images = torch.randn(1, 2, 3, 32, 64, requires_grad=True)
    projection = torch.eye(4)[None, None].repeat(1, 2, 1, 1)
    projection[:, :, 0, 0] = 32
    projection[:, :, 1, 1] = 16
    image_wh = torch.tensor([[[64.0, 32.0], [64.0, 32.0]]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        logits = model(images, projection, image_wh)
    assert logits.shape == (1, 11, 8, 8, 2)
    assert logits.dtype == torch.float32
    torch.testing.assert_close(model.predict_labels(images, projection, image_wh), logits.argmax(1))
    logits.square().sum().backward()
    assert images.grad.abs().sum() > 0
    assert model.img_view_transformer.depth_net.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="image_wh"):
        model(images, projection, image_wh + 1)
    with pytest.raises(ValueError, match="homogeneous final row"):
        bad = projection.clone()
        bad[..., 3, 0] = 1
        model(images, bad)


def test_backbone_loading_is_complete_and_rejects_invalid_state_before_mutation(tmp_path):
    model = tiny_frontend()
    state = {key: value.clone() for key, value in model.img_backbone.state_dict().items()}
    checkpoint = tmp_path / "backbone.pt"
    torch.save({"state_dict": {"module.backbone." + key: value + 1 for key, value in state.items()}}, checkpoint)
    load_backbone_weights(model, checkpoint)
    for key, value in model.img_backbone.state_dict().items():
        torch.testing.assert_close(value, state[key] + 1)
    before = {key: value.clone() for key, value in model.img_backbone.state_dict().items()}
    torch.save({"projection.weight": torch.zeros(1)}, checkpoint)
    with pytest.raises(ValueError, match="Incompatible R50 checkpoint"):
        load_backbone_weights(model, checkpoint)
    for key, value in model.img_backbone.state_dict().items():
        torch.testing.assert_close(value, before[key])
