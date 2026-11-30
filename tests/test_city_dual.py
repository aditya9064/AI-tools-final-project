"""CNN branch separation and runtime stop-head wiring, with no runtime teaching rule."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurodrive.models.city_dual import (  # noqa: E402
    DUAL_OUTER_PREPROCESSING,
    DUAL_PREPROCESSING,
    DUAL_REGRESSION_PREPROCESSING,
    CameraTrafficCNN,
    DualCityCNN,
    RouteSteeringCNN,
    initialize_traffic,
)
from neurodrive.models.city_navigation import (  # noqa: E402
    CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
    CityNavigationCNN,
)
from neurodrive.models.city_policy import CityPolicy  # noqa: E402


def test_route_cnn_has_mirror_symmetry_and_exact_straight_zero():
    model = RouteSteeringCNN().eval()
    points = torch.randn(4, 5, 2)
    reflected = points * torch.tensor([1.0, -1.0])
    with torch.inference_mode():
        assert torch.allclose(model(points.flatten(1)), -model(reflected.flatten(1)))
        points[:, :, 1] = 0
        assert torch.equal(model(points.flatten(1)), torch.zeros(4))


def test_camera_warm_start_preserves_speed_and_initializes_learnable_stop_head():
    original = CityNavigationCNN().eval()
    new = CameraTrafficCNN().eval()
    initialize_traffic(
        new,
        {
            "state_dict": original.state_dict(),
            "preprocessing": CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
        },
    )
    args = (
        torch.randn(3, 15, 64, 128),
        torch.tensor([0.0, 10.0, 18.0]),
        torch.arange(3),
        torch.randn(3, 50),
    )
    with torch.inference_mode():
        expected, actual = original(*args), new(*args)
    assert torch.allclose(expected, actual[:, :2])
    assert torch.equal(actual[:, 2], torch.full((3,), -2.0))


def test_dual_policy_uses_trained_stop_head_and_requires_local_path(tmp_path):
    model = DualCityCNN()
    for parameter in model.parameters():
        parameter.data.zero_()
    for branch in model.traffic.branches:
        branch[-1].bias.data[:] = torch.tensor([0.0, 0.75, 2.0])
    checkpoint = tmp_path / "dual.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": DUAL_PREPROCESSING,
            "control_mode": "target-speed",
        },
        checkpoint,
    )
    image = np.zeros((90, 160, 3), np.uint8)
    navigation = np.full(10, 0.5)
    with pytest.raises(ValueError, match="waypoint"):
        CityPolicy(checkpoint)(image, 10, "left", navigation=navigation)
    policy = CityPolicy(checkpoint)
    assert policy(image, 10, "left", navigation, np.tile([5.0, 0.0], 5)) == [0.0, -1.0]
    assert policy.last_target_speed == 0
    assert policy.last_stop_probability == pytest.approx(0.880797)
    # Speed comes from the network once its stop classification clears.
    for branch in policy.model.traffic.branches:
        branch[-1].bias.data[2] = -2
    assert policy(image, 10, "left", navigation, np.tile([5.0, 0.0], 5)) == pytest.approx(
        [0.0, 0.7]
    )


@pytest.mark.parametrize("preprocessing", [DUAL_REGRESSION_PREPROCESSING, DUAL_OUTER_PREPROCESSING])
def test_regression_variants_ignore_the_unused_stop_logit(tmp_path, preprocessing):
    model = DualCityCNN()
    for parameter in model.parameters():
        parameter.data.zero_()
    for branch in model.traffic.branches:
        branch[-1].bias.data[:] = torch.tensor([0.0, 0.75, 2.0])
    path = tmp_path / "regression.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": preprocessing,
            "control_mode": "target-speed",
        },
        path,
    )
    policy = CityPolicy(path)
    assert policy.requires_local_route and not policy.learned_stop_head
    assert policy(
        np.zeros((90, 160, 3), np.uint8), 10, "left", np.full(10, 0.5), np.tile([5.0, 0.0], 5)
    ) == pytest.approx([0.0, 0.7])
    assert policy.last_stop_probability is None
    assert policy.route_lane_preference == preprocessing.get(
        "route_lane_preference", "initial lane"
    )
