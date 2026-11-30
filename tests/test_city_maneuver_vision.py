import pytest
import torch

from neurodrive.models.city_maneuver_vision import (
    ContextManeuverVisionCityCNN,
    ContextManeuverVisionTrafficCNN,
    DiscreteLeftManeuverVisionCityCNN,
    DiscreteLeftManeuverVisionTrafficCNN,
    ManeuverVisionCityCNN,
    ManeuverVisionTrafficCNN,
    WideContextManeuverVisionCityCNN,
    WideContextManeuverVisionTrafficCNN,
    initialize_learned_maneuvers,
    initialize_left_categories,
    initialize_wide_forward,
)
from neurodrive.models.city_multiview import MULTIVIEW_PREPROCESSING, MultiViewTrafficCNN
from neurodrive.models.city_policy import CityPolicy


def sources():
    torch.set_num_threads(2)
    torch.manual_seed(617)
    retained, left = MultiViewTrafficCNN().eval(), MultiViewTrafficCNN().eval()
    with torch.no_grad():
        for branch in retained.branches:
            branch[0].weight[:, -50:].zero_()
    model = ManeuverVisionTrafficCNN().eval()
    initialize_learned_maneuvers(model, retained, left)
    return model, retained, left


def test_conditional_visual_model_preserves_each_learned_maneuver_function():
    model, retained, left = sources()
    images = torch.randn(3, 45, 64, 128)
    speeds = torch.tensor([0.0, 9.0, 18.0])
    commands = torch.tensor([0, 1, 2])
    navigation = torch.randn(3, 50)
    with torch.inference_mode():
        expected = retained(images, speeds, commands, torch.zeros_like(navigation))
        expected[1] = left(images[1:2], speeds[1:2], commands[1:2], navigation[1:2])[0]
        actual = model(images, speeds, commands, navigation)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert all(
        torch.equal(value, retained.vision.state_dict()[key])
        for key, value in model.vision.state_dict().items()
    )
    assert all(
        torch.equal(value, left.vision.state_dict()[key])
        for key, value in model.left_vision.state_dict().items()
    )


def test_retained_nonleft_function_is_independent_of_navigation_even_when_nan():
    model, retained, _ = sources()
    images = torch.randn(2, 45, 64, 128)
    speeds, commands = torch.ones(2), torch.tensor([0, 2])
    with torch.inference_mode():
        actual = model(images, speeds, commands, torch.full((2, 50), float("nan")))
        expected = retained(images, speeds, commands, torch.zeros(2, 50))
    assert torch.isfinite(actual).all()
    assert torch.allclose(actual, expected, atol=1e-6)


def test_visual_branch_initialization_rejects_incompatible_nonleft_source():
    model, _, left = sources()
    with pytest.raises(ValueError, match="navigation ablation"):
        initialize_learned_maneuvers(model, left, left)


@pytest.mark.parametrize(
    "model_cls",
    [
        ManeuverVisionCityCNN,
        ContextManeuverVisionCityCNN,
        WideContextManeuverVisionCityCNN,
        DiscreteLeftManeuverVisionCityCNN,
    ],
)
def test_runtime_factory_loads_the_new_model_without_changing_observation_requirements(
    tmp_path, model_cls
):
    model = model_cls()
    path = tmp_path / "independent.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": model_cls.__name__,
            "preprocessing": MULTIVIEW_PREPROCESSING,
            "control_mode": "target-speed",
            "traffic_navigation_used": True,
        },
        path,
    )
    policy = CityPolicy(path)
    assert type(policy.model) is model_cls
    assert policy.requires_side_views and policy.requires_local_route
    assert policy.control_mode == "target-speed" and policy.learned_stop_head


def test_forward_context_preserves_initial_function_and_learns_without_other_head_updates():
    from neurodrive.models.train_city_context_retention import (
        cached_runtime_features,
        configure_maneuver_training,
    )
    from neurodrive.models.train_city_retention import head_prediction

    original, _, _ = sources()
    model = ContextManeuverVisionTrafficCNN()
    model.load_state_dict(original.state_dict())
    images = torch.randn(3, 45, 64, 128)
    speeds, commands, navigation = torch.ones(3), torch.arange(3), torch.randn(3, 50)
    with torch.no_grad():
        before_output = model(images, speeds, commands, navigation)
        assert torch.allclose(
            before_output, original(images, speeds, commands, navigation), atol=1e-6
        )
    model.vision.requires_grad_(False)
    model.left_vision.requires_grad_(False)
    configure_maneuver_training(model, ["forward"])
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        features = cached_runtime_features(model, images, speeds, commands, navigation)
    assert torch.equal(features[0, -50:], navigation[0])
    assert not features[2, -50:].count_nonzero()
    prediction = head_prediction(model.branches, features, commands)
    assert torch.allclose(prediction, before_output, atol=1e-6)
    optimizer = torch.optim.AdamW(model.branches.parameters(), lr=0.01)
    prediction[0].square().mean().backward()
    assert model.branches[0][0].weight.grad[:, -50:].abs().sum() > 0
    optimizer.step()
    assert all(
        torch.equal(value, before[key])
        for key, value in model.state_dict().items()
        if not key.startswith("branches.0.")
    )
    with torch.no_grad():
        after = model(images, speeds, commands, navigation)
    assert torch.equal(before_output[1:], after[1:])
    assert not torch.equal(before_output[0], after[0])


def test_wider_forward_head_preserves_function_and_fixed_policy_targets_match_images():
    from copy import deepcopy

    from neurodrive.models.train_city_context_retention import cached_runtime_features
    from neurodrive.models.train_city_policy_distillation import source_predictions

    retained, _, _ = sources()
    correction = deepcopy(retained)
    with torch.no_grad():
        correction.branches[0][0].weight[:, :384].add_(0.01)
    model = WideContextManeuverVisionTrafficCNN()
    initialize_wide_forward(model, retained, correction)
    images = torch.randn(3, 45, 64, 128)
    speeds, commands, navigation = torch.ones(3), torch.arange(3), torch.randn(3, 50)
    with torch.inference_mode():
        actual = model(images, speeds, commands, navigation)
        expected = retained(images, speeds, commands, navigation)
        features = cached_runtime_features(model, images, speeds, commands, navigation)
        from_cache = source_predictions(correction, features, commands)
        from_images = correction(images, speeds, commands, navigation)
    assert torch.allclose(actual, expected, atol=1e-6)
    assert torch.allclose(from_cache, from_images, atol=1e-6)
    assert torch.equal(model.branches[0][0].weight[64:], correction.branches[0][0].weight)
    assert not model.branches[0][2].weight[:, 64:].count_nonzero()


def test_policy_distillation_selection_ignores_untrained_maneuver_errors():
    from neurodrive.models.train_city_policy_distillation import policy_metrics

    target = torch.tensor([[0.0, 0.3, -5.0], [0.0, 0.3, -5.0], [0.0, 0.5, -5.0]])
    pred = target.clone()
    pred[1:, 1] = 100
    metrics = policy_metrics(pred, target, torch.arange(3), torch.tensor([0, 1, 2]), {0})
    assert metrics["selection_score"] == 0
    pred[0, 1] = 0.5
    metrics = policy_metrics(pred, target, torch.arange(3), torch.tensor([0, 1, 2]), {0})
    assert metrics["selection_score"] > 0


def test_left_categories_preserve_forward_right_and_initialize_nearest_speed_classes():
    from neurodrive.models.train_city_context_retention import cached_runtime_features
    from neurodrive.models.train_city_policy_distillation import source_predictions

    torch.set_num_threads(2)
    torch.manual_seed(821)
    source = WideContextManeuverVisionTrafficCNN().eval()
    model = DiscreteLeftManeuverVisionTrafficCNN().eval()
    initialize_left_categories(model, source)
    images = torch.randn(3, 45, 64, 128)
    speed, commands, navigation = torch.ones(3), torch.arange(3), torch.randn(3, 50)
    with torch.inference_mode():
        old = source(images, speed, commands, navigation)
        new = model(images, speed, commands, navigation)
        features = cached_runtime_features(model, images, speed, commands, navigation)
        cached = source_predictions(model, features, commands)
    assert torch.allclose(new[[0, 2]], old[[0, 2]], atol=1e-6)
    assert torch.allclose(new, cached, atol=1e-6)
    nearest = model.speed_categories[(model.speed_categories - old[1, 1]).abs().argmin()]
    assert new[1, 1] == nearest
    assert torch.allclose(new[1, 2], old[1, 2], atol=1e-6)
    assert torch.equal(model.vision[0].weight, source.vision[0].weight)
    assert set(model.speed_categories.tolist()) == set(
        [0.0, 6 / 18, 10 / 18, 14 / 18, 1.0]
    ) or torch.allclose(model.speed_categories, torch.tensor([0.0, 6.0, 10.0, 14.0, 18.0]) / 18)
