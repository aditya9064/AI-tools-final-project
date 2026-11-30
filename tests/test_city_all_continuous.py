import torch

from neurodrive.models.city_maneuver_vision import (
    WideAllManeuverVisionTrafficCNN,
    initialize_all_continuous,
)
from neurodrive.models.city_residual_left import ResidualLeftManeuverVisionTrafficCNN
from neurodrive.models.train_city_all_continuous import actor_loss, continuous_targets


def test_expansion_keeps_continuous_branch_functions_and_both_visual_encoders():
    source = ResidualLeftManeuverVisionTrafficCNN().eval()
    model = WideAllManeuverVisionTrafficCNN().eval()
    initialize_all_continuous(model, source)
    features = torch.randn(12, 435)
    for index in range(3):
        torch.testing.assert_close(
            model.branches[index](features), source.branches[index](features), atol=1e-6, rtol=1e-6
        )
    for name, value in source.state_dict().items():
        if name.startswith(("vision.", "left_vision.")):
            assert torch.equal(value, model.state_dict()[name])
    assert all(branch[0].out_features == 128 for branch in model.branches)


def test_continuous_targets_apply_every_maneuver_correction_and_keep_source_stops():
    previous = torch.tensor([[0.0, 0.8, 2.0], [0.0, 0.7, -2.0], [0.0, 0.6, -2.0]])
    desired, stopped = continuous_targets(previous, torch.tensor([0, 1, 4]))
    torch.testing.assert_close(desired, torch.tensor([0.0, 0.0, 14 / 18]))
    assert stopped.tolist() == [1.0, 1.0, 0.0]


def test_executed_stop_target_trains_both_continuous_speed_and_stop_output():
    prediction = torch.tensor([[0.0, 0.8, -2.0]], requires_grad=True)
    loss = actor_loss(
        prediction,
        torch.tensor([0.0]),
        torch.tensor([1.0]),
        torch.tensor([True]),
        {"stopped_speed_margin": 0.1, "correction_loss_weight": 4, "stop_loss_multiplier": 3},
    )
    loss.backward()
    assert prediction.grad[0, 1] > 0 and prediction.grad[0, 2] < 0
