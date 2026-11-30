import torch

from neurodrive.models.city_multiview import MultiViewTrafficCNN
from neurodrive.models.train_city_context_retention import (
    configure_maneuver_training,
    replay_sampling_exclusions,
)
from neurodrive.models.train_city_retention import head_prediction, retention_loss


def test_cached_navigation_heads_match_runtime_model_and_train_without_encoder_updates():
    torch.set_num_threads(2)
    torch.manual_seed(517)
    model = MultiViewTrafficCNN()
    for parameter in model.vision.parameters():
        parameter.requires_grad_(False)
    images = torch.rand(2, 45, 64, 128) - 0.5
    speeds = torch.tensor([0.0, 10.0])
    commands = torch.tensor([0, 1])
    navigation = torch.randn(2, 50)
    with torch.no_grad():
        visual = model.vision(images.reshape(6, 15, 64, 128)).reshape(2, 384)
        features = torch.cat([visual, speeds[:, None] / 30, navigation], dim=1)
    cached = head_prediction(model.branches, features, commands)
    actual = model(images, speeds, commands, navigation)
    assert torch.allclose(cached, actual, atol=1e-6)
    loss = retention_loss(
        cached, torch.tensor([0.0, 0.7]), cached.detach(), torch.tensor([True, True])
    )
    loss.backward()
    assert all(parameter.grad is None for parameter in model.vision.parameters())
    assert any(branch[0].weight.grad[:, -50:].abs().sum() > 0 for branch in model.branches)


def test_maneuver_refinement_preserves_other_heads_even_with_weight_decay():
    torch.manual_seed(517)
    model = MultiViewTrafficCNN()
    selected = configure_maneuver_training(model, ["left"])
    assert selected == [1]
    before = [{k: v.clone() for k, v in branch.state_dict().items()} for branch in model.branches]
    optimizer = torch.optim.AdamW(model.branches.parameters(), lr=0.01, weight_decay=0.1)
    prediction = head_prediction(
        model.branches, torch.randn(4, 435), torch.ones(4, dtype=torch.long)
    )
    prediction.square().mean().backward()
    optimizer.step()
    for index in [0, 2]:
        assert all(
            torch.equal(value, model.branches[index].state_dict()[key])
            for key, value in before[index].items()
        )
    assert any(
        not torch.equal(value, model.branches[1].state_dict()[key])
        for key, value in before[1].items()
    )


def test_failed_policy_replay_exclusion_keeps_new_expert_corrections():
    entries = [
        {
            "episode": "train-replay-old63",
            "split": "train",
            "retained_frames": 2,
            "manifest": {"config": {"map": "TXS", "seed": 63}},
        },
        {
            "episode": "train-priority-correction63",
            "split": "train",
            "retained_frames": 2,
            "manifest": {"config": {"map": "TXS", "seed": 63}},
        },
        {
            "episode": "train-replay-other",
            "split": "train",
            "retained_frames": 1,
            "manifest": {"config": {"map": "TXS", "seed": 73}},
        },
    ]
    result = replay_sampling_exclusions(entries, "train", [{"map": "TXS", "seed": 63}])
    assert result.tolist() == [True, True, False, False, False]


def test_independent_encoder_cache_matches_deployed_features_and_preserves_left_function():
    from neurodrive.models.city_maneuver_vision import ManeuverVisionTrafficCNN
    from neurodrive.models.train_city_context_retention import cached_runtime_features

    torch.set_num_threads(2)
    torch.manual_seed(517)
    model = ManeuverVisionTrafficCNN()
    for name in ("vision", "left_vision"):
        getattr(model, name).requires_grad_(False)
    configure_maneuver_training(model, ["forward", "right"])
    images = torch.rand(3, 45, 64, 128) - 0.5
    speed = torch.tensor([2.0, 7.0, 13.0])
    commands = torch.tensor([0, 1, 2])
    navigation = torch.randn(3, 50)
    navigation[[0, 2]] = float("nan")
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.no_grad():
        features = cached_runtime_features(model, images, speed, commands, navigation)
        actual = model(images, speed, commands, navigation)
    cached = head_prediction(model.branches, features, commands)
    assert torch.isfinite(cached).all()
    assert torch.allclose(cached, actual, atol=1e-6)
    optimizer = torch.optim.AdamW(model.branches.parameters(), lr=0.001)
    cached[[0, 2]].square().mean().backward()
    optimizer.step()
    assert all(
        torch.equal(before[key], value)
        for key, value in model.state_dict().items()
        if key.startswith(("vision.", "left_vision.", "branches.1."))
    )
    assert all(model.branches[i][0].weight.grad[:, -50:].count_nonzero() == 0 for i in (0, 2))
    with torch.no_grad():
        after = model(images, speed, commands, navigation)
    assert torch.equal(actual[1], after[1])
    assert not torch.equal(actual[[0, 2]], after[[0, 2]])


def test_frozen_head_trainer_loads_both_supported_camera_architectures():
    from neurodrive.models.city_maneuver_vision import (
        ContextManeuverVisionTrafficCNN,
        ManeuverVisionTrafficCNN,
    )
    from neurodrive.models.train_city_context_retention import traffic_model_from_saved

    for cls in (MultiViewTrafficCNN, ManeuverVisionTrafficCNN, ContextManeuverVisionTrafficCNN):
        model = cls()
        loaded = traffic_model_from_saved(
            {"architecture": cls.__name__, "state_dict": model.state_dict()}
        )
        assert type(loaded) is cls
        assert all(
            torch.equal(value, loaded.state_dict()[key])
            for key, value in model.state_dict().items()
        )
