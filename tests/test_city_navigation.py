"""Navigation fusion remains learned control, with matching past-only training/runtime inputs."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurodrive.models.city_navigation import (  # noqa: E402
    CITY_NAVIGATION_PREPROCESSING,
    CityNavigationCNN,
    initialize_from_city,
)
from neurodrive.models.city_policy import CityPolicy, TemporalCityCNN  # noqa: E402
from neurodrive.models.train_city_navigation import NavigationSamples  # noqa: E402


def data_fixture(n=24):
    return {
        "images": np.stack([np.full((3, 64, 128), i / 100, np.float32) for i in range(n)]),
        "actions": np.tile([0.2, 1], (n, 1)).astype(np.float32),
        "speeds": np.zeros(n),
        "commands": np.ones(n, dtype=np.int64),
        "episode": np.array([0] * 20 + [1] * (n - 20)),
        "navigation": np.stack([np.full(10, i / 100, np.float32) for i in range(n)]),
    }


def test_navigation_warm_start_preserves_existing_temporal_prediction():
    original = TemporalCityCNN().eval()
    model = CityNavigationCNN().eval()
    initialize_from_city(model, {"state_dict": original.state_dict()})
    images = torch.randn(3, 15, 64, 128)
    speed = torch.tensor([0.0, 10.0, 18.0])
    command = torch.tensor([0, 1, 2])
    with torch.inference_mode():
        expected = original(images[:, -9:], speed, command)
        actual = model(images, speed, command, torch.randn(3, 50))
    assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-5)


def test_navigation_dataset_pads_each_episode_and_never_uses_future_frames():
    samples = NavigationSamples(data_fixture())
    image, _, _, navigation, _ = samples[21]
    assert image[:, 0, 0].tolist() == pytest.approx([0.2] * 12 + [0.21] * 3)
    assert navigation.tolist() == pytest.approx([-0.6] * 40 + [-0.58] * 10)
    assert samples[19][0][:, 0, 0].tolist() == pytest.approx(
        [0] * 3 + [0.09] * 3 + [0.15] * 3 + [0.17] * 3 + [0.19] * 3
    )


def test_navigation_reflection_matches_camera_command_and_steering():
    data = data_fixture()
    data["navigation"][0] = np.linspace(0, 0.9, 10)
    torch.manual_seed(0)
    _, _, command, navigation, action = NavigationSamples(data, True)[0]
    reflected = data["navigation"][0].copy()
    reflected[[1, 3, 6, 8]] = 1 - reflected[[1, 3, 6, 8]]
    assert command == 2 and action[0] == pytest.approx(-0.8)
    assert navigation[:10].tolist() == pytest.approx((2 * reflected - 1).tolist())
    assert action[1] == 1


def test_navigation_policy_reloads_learned_controls_and_requires_route_input(tmp_path):
    model = CityNavigationCNN()
    for p in model.parameters():
        p.data.zero_()
    for branch in model.branches:
        branch[-1].bias.data[:] = torch.tensor([0.8, 0.5])
    path = tmp_path / "navigation.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": CITY_NAVIGATION_PREPROCESSING,
            "control_mode": "target-speed",
        },
        path,
    )
    policy = CityPolicy(path)
    image = np.zeros((90, 160, 3), np.uint8)
    with pytest.raises(ValueError, match="route features"):
        policy(image, 12, "left")
    policy = CityPolicy(path)
    assert policy.requires_navigation
    assert policy(image, 12, "left", navigation=np.full(10, 0.5)) == pytest.approx([0.2, -0.6])


def test_navigation_runtime_history_matches_five_frame_training_offsets(tmp_path):
    model = CityNavigationCNN()
    path = tmp_path / "navigation.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": CITY_NAVIGATION_PREPROCESSING,
            "control_mode": "target-speed",
        },
        path,
    )
    policy = CityPolicy(path)
    seen = []
    hook = policy.model.register_forward_pre_hook(
        lambda module, args: seen.append((args[0].clone(), args[3].clone()))
    )
    for i in range(21):
        policy(np.full((90, 160, 3), i, np.uint8), 10, "forward", navigation=np.full(10, i / 20))
    hook.remove()
    assert seen[-1][0][0, :, 0, 0].tolist() == pytest.approx(
        [v / 255 - 0.5 for v in [0, 10, 16, 18, 20] for _ in range(3)]
    )
    assert seen[-1][1][0].tolist() == pytest.approx(
        [2 * v / 20 - 1 for v in [0, 10, 16, 18, 20] for _ in range(10)]
    )


def test_difference_encoding_warm_start_preserves_network_predictions():
    from neurodrive.models.city_navigation import encode_navigation_history

    original = CityNavigationCNN().eval()
    changed = CityNavigationCNN().eval()
    initialize_from_city(
        changed,
        {"state_dict": original.state_dict(), "preprocessing": CITY_NAVIGATION_PREPROCESSING},
        navigation_differences=True,
    )
    image = torch.randn(3, 15, 64, 128)
    speed = torch.tensor([0.0, 10.0, 18.0])
    command = torch.tensor([0, 1, 2])
    history = torch.rand(3, 5, 10) * 2 - 1
    encoded = torch.stack([encode_navigation_history(h) for h in history])
    with torch.inference_mode():
        a = original(image, speed, command, history.flatten(1))
        b = changed(image, speed, command, encoded)
    assert torch.allclose(a, b, atol=2e-6, rtol=1e-5)


def test_difference_dataset_exposes_current_and_past_changes_only():
    _, _, _, nav, _ = NavigationSamples(data_fixture(), navigation_differences=True)[21]
    assert nav.tolist() == pytest.approx([-0.58] * 10 + [0.1] * 10 + [0] * 30, abs=1e-6)


def test_difference_runtime_matches_training_encoding_and_remains_learned_control(tmp_path):
    from neurodrive.models.city_navigation import CITY_NAVIGATION_DIFFERENCE_PREPROCESSING

    model = CityNavigationCNN()
    path = tmp_path / "difference.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
            "control_mode": "target-speed",
        },
        path,
    )
    policy = CityPolicy(path)
    seen = []
    hook = policy.model.register_forward_pre_hook(lambda m, a: seen.append(a[3].clone()))
    for i in range(21):
        policy(np.full((90, 160, 3), i, np.uint8), 10, "forward", navigation=np.full(10, i / 20))
    hook.remove()
    assert seen[0][0].tolist() == pytest.approx([-1] * 10 + [0] * 40)
    assert seen[-1][0].tolist() == pytest.approx([1] * 50, abs=1e-6)
    with pytest.raises(ValueError, match="matching navigation"):
        initialize_from_city(
            CityNavigationCNN(),
            {
                "state_dict": model.state_dict(),
                "preprocessing": CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
            },
        )
