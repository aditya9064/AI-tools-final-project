"""Current-pose supervision cannot use recorded future or off-view vehicle centers."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurodrive.models.city_multiview import MultiViewTrafficCNN  # noqa: E402
from neurodrive.models.traffic_occupancy import (  # noqa: E402
    OccupancyAuxiliary,
    angular_occupancy,
    angular_occupancy_and_motion,
)


def scene(points, heading=0):
    return {
        "position": [0, 0],
        "training_only_privileged_scene": {
            "ego_heading": heading,
            "traffic": [{"position": p} for p in points],
        },
    }


def test_current_targets_follow_camera_bearings_and_ignore_far_or_rear_centers():
    row = scene([[8, 0], [0, 12], [0, -12], [-10, 0], [60, 0]])
    target = angular_occupancy(row).reshape(3, 5, 6)
    assert target.sum() == 3
    assert target[0, 1, 3] == 1
    assert target[1, 2].sum() == 1
    assert target[2, 2].sum() == 1
    row["recorded_future"] = {"traffic": [[1, 0]]}
    assert np.array_equal(angular_occupancy(row).reshape(3, 5, 6), target)
    turned = angular_occupancy(scene([[0, 8]], math.pi / 2))
    assert np.array_equal(turned, angular_occupancy(scene([[8, 0]])))


def test_only_nearest_center_in_same_sector_is_supervised():
    target = angular_occupancy(scene([[8, 1], [20, 2], [35, 3]]))
    assert target.sum() == 1
    assert angular_occupancy(scene([])).sum() == 0
    with pytest.raises(ValueError, match="recorded current scene"):
        angular_occupancy({})


def test_auxiliary_keeps_control_outputs_identical_and_trains_shared_visual_features():
    torch.set_num_threads(2)
    model = MultiViewTrafficCNN()
    wrapper = OccupancyAuxiliary(model)
    images = torch.randn(2, 45, 64, 128)
    speeds, commands, navigation = torch.zeros(2), torch.tensor([0, 2]), torch.zeros(2, 50)
    control, logits = wrapper(images, speeds, commands, navigation)
    assert torch.equal(control, model(images, speeds, commands, navigation))
    assert logits.shape == (2, 3, 30)
    torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.ones_like(logits)).backward()
    assert model.vision[0].weight.grad.abs().sum() > 0
    assert not any(k.startswith("head.") for k in model.state_dict())


def test_motion_targets_use_current_relative_velocity_and_preserve_lateral_sign():
    row = scene([[8, 0]])
    row["speed_kmh"] = 18.0
    row["training_only_privileged_scene"]["traffic"][0]["velocity"] = [0, 6]
    occupancy, velocity = angular_occupancy_and_motion(row)
    cell = occupancy.astype(bool)
    assert cell.sum() == 1
    assert np.allclose(velocity[cell], [[-5 / 15, 6 / 15]])
    row["recorded_future"] = {"velocity": [999, 999]}
    assert np.array_equal(angular_occupancy_and_motion(row)[1], velocity)
    row["training_only_privileged_scene"]["traffic"][0]["velocity"] = [0, -6]
    assert np.allclose(angular_occupancy_and_motion(row)[1][cell], [[-5 / 15, -6 / 15]])
    with pytest.raises(ValueError, match="current velocities"):
        angular_occupancy_and_motion(scene([[8, 0]]))


def test_motion_auxiliary_keeps_driving_outputs_identical_and_is_not_exported():
    model = MultiViewTrafficCNN()
    wrapper = OccupancyAuxiliary(model, motion=True)
    images = torch.randn(2, 45, 64, 128)
    speeds, commands, navigation = torch.zeros(2), torch.tensor([0, 2]), torch.zeros(2, 50)
    control, occupancy, velocity = wrapper(images, speeds, commands, navigation)
    assert torch.equal(control, model(images, speeds, commands, navigation))
    assert occupancy.shape == (2, 3, 30)
    assert velocity.shape == (2, 3, 30, 2)
    velocity.square().mean().backward()
    assert model.vision[0].weight.grad.abs().sum() > 0
    assert not any(k.startswith("head.") for k in model.state_dict())
