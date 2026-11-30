"""The visual traffic ablation cannot use map-history feature values."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurodrive.models.city_multiview import (  # noqa: E402
    MULTIVIEW_PREPROCESSING,
    MultiViewCityCNN,
    MultiViewTrafficCNN,
)
from neurodrive.models.city_policy import CityPolicy  # noqa: E402
from neurodrive.models.train_camera_traffic import disable_traffic_navigation  # noqa: E402


def test_zero_navigation_weights_stay_zero_and_make_traffic_outputs_invariant():
    model = MultiViewTrafficCNN()
    disable_traffic_navigation(model)
    image = torch.randn(2, 45, 64, 128)
    speed = torch.tensor([0.0, 18.0])
    command = torch.tensor([0, 2])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    model(image, speed, command, torch.zeros(2, 50)).square().mean().backward()
    optimizer.step()
    assert all(torch.count_nonzero(branch[0].weight[:, -50:]) == 0 for branch in model.branches)
    with torch.inference_mode():
        expected = model(image, speed, command, torch.zeros(2, 50))
        actual = model(image, speed, command, torch.randn(2, 50) * 100)
    assert torch.allclose(expected, actual, atol=1e-7, rtol=0)


def test_exported_visual_policy_needs_no_navigation_history_and_rejects_false_metadata(tmp_path):
    model = MultiViewCityCNN()
    path = tmp_path / "visual.pt"
    saved = {
        "state_dict": model.state_dict(),
        "preprocessing": MULTIVIEW_PREPROCESSING,
        "traffic_navigation_used": False,
        "control_mode": "target-speed",
    }
    torch.save(saved, path)
    with pytest.raises(ValueError, match="zero navigation weights"):
        CityPolicy(path)
    disable_traffic_navigation(model.traffic)
    torch.save(saved, path)
    policy = CityPolicy(path)
    image = np.zeros((90, 160, 3), np.uint8)
    result = policy(
        image,
        0,
        "forward",
        navigation=None,
        local_route=np.tile([5.0, 0.0], 5),
        side_views={"left": image, "right": image},
    )
    assert np.isfinite(result).all()
    assert not policy.navigation_history
    assert not any("head." in key for key in saved["state_dict"])
