import hashlib
import json

import numpy as np
import pytest
import torch

from neurodrive.models.city_multiview import MultiViewTrafficCNN
from neurodrive.models.train_city_retention import retention_loss
from neurodrive.models.train_city_retention_pixels import (
    forecast_correction_mask,
    moderate_replay_turns,
    predictions,
)


def test_turn_moderation_changes_only_old_turn_speed_targets():
    previous = torch.tensor([[0.0, 1.0, -2.0]] * 4, requires_grad=True)
    command = torch.tensor([0, 1, 2, 1])
    correction = torch.tensor([False, False, False, True])
    target = moderate_replay_turns(previous, command, correction)
    assert not target.requires_grad
    assert torch.equal(previous[:, 1], torch.ones(4))
    assert torch.allclose(target[:, 1], torch.tensor([1.0, 10 / 18, 10 / 18, 1.0]))
    assert torch.equal(previous[:, 2], target[:, 2])


@pytest.mark.parametrize("navigation_used", [False, True])
def test_pixel_objective_trains_visual_features_with_declared_navigation_mode(navigation_used):
    torch.set_num_threads(2)
    torch.manual_seed(617)
    model = MultiViewTrafficCNN()
    if not navigation_used:
        with torch.no_grad():
            for branch in model.branches:
                branch[0].weight[:, -50:].zero_()
    images = torch.rand(2, 45, 64, 128) - 0.5
    navigation = torch.randn(2, 50) if navigation_used else torch.zeros(2, 50)
    prediction = model(images, torch.ones(2), torch.tensor([0, 1]), navigation)
    loss = retention_loss(
        prediction, torch.zeros(2), prediction.detach(), torch.tensor([False, True])
    )
    loss.backward()
    assert model.vision[0].weight.grad.abs().sum() > 0
    gradients = [b[0].weight.grad[:, -50:].abs().sum() for b in model.branches]
    assert any(value > 0 for value in gradients) if navigation_used else all(
        value == 0 for value in gradients
    )


def test_pixel_prediction_modes_preserve_visual_ablation_and_causal_navigation():
    torch.set_num_threads(2)
    torch.manual_seed(617)
    model = MultiViewTrafficCNN().eval()
    values = {
        key: np.zeros((2, 3, 64, 128), np.float16)
        for key in ("images", "left_images", "right_images")
    }
    values.update(
        navigation=np.full((2, 10), 0.75, np.float32),
        episode=np.zeros(2, np.int64),
        commands=np.zeros(2, np.int64),
        speeds=np.ones(2, np.float32),
        actions=np.zeros((2, 2), np.float32),
    )
    visual_only = predictions(model, values, "cpu")
    contextual = predictions(model, values, "cpu", navigation_used=True)
    assert not np.allclose(visual_only, contextual)
    values["navigation"][1] = 0.1
    changed_future = predictions(model, values, "cpu", navigation_used=True)
    assert np.array_equal(contextual[0], changed_future[0])
    assert not np.allclose(contextual[1], changed_future[1])
    assert np.array_equal(visual_only, predictions(model, values, "cpu"))


def prefix_entry(tmp_path, split="train"):
    content = "".join(
        json.dumps({"training_only_speed_forecast": {"any_safe_candidate": value}}) + "\n"
        for value in [True, False, True]
    )
    (tmp_path / "samples.jsonl").write_text(content)
    return {
        "episode": str(tmp_path),
        "split": split,
        "retained_frames": 3,
        "manifest": {
            "expert_labels_require_safe_forecast": True,
            "samples_sha256": hashlib.sha256(content.encode()).hexdigest(),
        },
    }


def test_unsafe_forecast_switches_target_source_without_removing_history(tmp_path):
    entry = prefix_entry(tmp_path)
    before = (tmp_path / "samples.jsonl").read_bytes()
    mask = forecast_correction_mask([entry], "train")
    assert mask.tolist() == [True, False, True]
    assert len(mask) == entry["retained_frames"]
    assert (tmp_path / "samples.jsonl").read_bytes() == before


@pytest.mark.parametrize("invalid", ["validation", "hash"])
def test_failed_prefix_forecasts_reject_validation_or_modified_labels(tmp_path, invalid):
    entry = prefix_entry(tmp_path, "validation" if invalid == "validation" else "train")
    if invalid == "hash":
        (tmp_path / "samples.jsonl").write_text("modified")
    with pytest.raises(ValueError):
        forecast_correction_mask([entry], entry["split"])


def test_recorded_future_filter_rejects_unsafe_and_unlabeled_terminal_targets(tmp_path):
    rows = [
        {
            "training_only_recorded_future_label": {
                "collision_time_by_target": {
                    str(float(speed)): None if speed == 0 else 1.0 for speed in [0, 6, 10, 14, 18]
                }
            }
        },
        {
            "training_only_recorded_future_label": {
                "collision_time_by_target": {str(float(speed)): 1.0 for speed in [0, 6, 10, 14, 18]}
            }
        },
        {"terminal_label_fallback": "No complete future"},
    ]
    content = "".join(json.dumps(row) + "\n" for row in rows)
    (tmp_path / "samples.jsonl").write_text(content)
    entry = {
        "episode": str(tmp_path),
        "split": "train",
        "retained_frames": 3,
        "manifest": {
            "expert_labels_require_safe_recorded_future": True,
            "samples_sha256": hashlib.sha256(content.encode()).hexdigest(),
        },
    }
    assert forecast_correction_mask([entry], "train").tolist() == [True, False, False]
