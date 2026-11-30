"""Mounted-camera fusion preserves pretraining and matches causal runtime history."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurodrive.models.city_dual import CameraTrafficCNN  # noqa: E402
from neurodrive.models.city_multiview import (  # noqa: E402
    MULTIVIEW_PREPROCESSING,
    MultiViewCityCNN,
    MultiViewTrafficCNN,
    initialize_multiview,
)
from neurodrive.models.city_policy import CityPolicy  # noqa: E402
from neurodrive.models.train_city_multiview import MultiViewSamples  # noqa: E402


def test_multiview_warm_start_preserves_front_predictions_with_new_side_views():
    old = CameraTrafficCNN().eval()
    new = MultiViewTrafficCNN().eval()
    initialize_multiview(new, {"state_dict": old.state_dict(), "architecture": "CameraTrafficCNN"})
    image = torch.randn(3, 45, 64, 128)
    speed = torch.tensor([0.0, 10.0, 18.0])
    command = torch.arange(3)
    nav = torch.randn(3, 50)
    with torch.inference_mode():
        expected = old(image[:, :15], speed, command, nav)
        actual = new(image, speed, command, nav)
    assert torch.allclose(expected, actual, atol=2e-6, rtol=1e-5)


def test_multiview_samples_pad_each_episode_and_preserve_view_identity():
    n = 24
    data = {
        "images": np.stack([np.full((3, 64, 128), i / 100, np.float16) for i in range(n)]),
        "left_images": np.stack(
            [np.full((3, 64, 128), i / 100 + 0.1, np.float16) for i in range(n)]
        ),
        "right_images": np.stack(
            [np.full((3, 64, 128), i / 100 + 0.2, np.float16) for i in range(n)]
        ),
        "episode": np.array([0] * 20 + [1] * 4),
        "actions": np.tile([0.0, 1.0], (n, 1)).astype(np.float32),
        "speeds": np.zeros(n),
        "commands": np.zeros(n, dtype=np.int64),
        "navigation": np.full((n, 10), 0.5, np.float32),
    }
    image, *_ = MultiViewSamples(data)[21]
    expected = [
        float(np.float16(value))
        for shift in [0, 0.1, 0.2]
        for value in [v + shift for v in [0.2] * 12 + [0.21] * 3]
    ]
    assert image.shape == (45, 64, 128)
    assert image[:, 0, 0].tolist() == expected


def test_multiview_runtime_requires_both_sides_and_matches_training_precision(tmp_path):
    model = MultiViewCityCNN()
    path = tmp_path / "three-view.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": MULTIVIEW_PREPROCESSING,
            "control_mode": "target-speed",
        },
        path,
    )
    policy = CityPolicy(path)
    with pytest.raises(ValueError, match="Three-view"):
        policy(
            np.zeros((90, 160, 3), np.uint8), 10, "left", np.full(10, 0.5), np.tile([5.0, 0.0], 5)
        )
    seen = []
    hook = policy.model.register_forward_pre_hook(lambda model, args: seen.append(args[0].clone()))
    for i in range(21):
        policy(
            np.full((90, 160, 3), i, np.uint8),
            10,
            "left",
            np.full(10, 0.5),
            np.tile([5.0, 0.0], 5),
            side_views={
                name: np.full((90, 160, 3), i + offset, np.uint8)
                for name, offset in [("left", 30), ("right", 60)]
            },
        )
    hook.remove()
    expected = [
        float(np.float16((i + shift) / 255 - 0.5))
        for shift in [0, 30, 60]
        for i in [0, 10, 16, 18, 20]
        for _ in range(3)
    ]
    assert policy.requires_side_views and policy.learned_stop_head
    assert seen[-1].shape == (1, 45, 64, 128)
    assert seen[-1][0, :, 0, 0].tolist() == expected
