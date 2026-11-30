import hashlib
import json

import numpy as np
import pytest
import torch

from neurodrive.models.city_multiview import MultiViewTrafficCNN
from neurodrive.models.train_city_risk_auxiliary import (
    VisualTrafficRiskAuxiliary,
    constant_command_risk_targets,
    forecast_safe_speed_loss,
    masked_risk_loss,
)


def reference(tmp_path):
    row = {
        "training_only_speed_forecast": {
            "future_braking_contingencies": False,
            "calibrated_ego_dynamics": True,
            "horizon_s": 4,
            "collision_time_by_target": {
                "0.0": None,
                "6.0": 2.0,
                "10.0": None,
                "14.0": 1.0,
                "18.0": 0.5,
            },
        }
    }
    raw = json.dumps(row) + "\n"
    (tmp_path / "samples.jsonl").write_text(raw)
    return {
        "episode": str(tmp_path),
        "split": "train",
        "retained_frames": 1,
        "manifest": {
            "constant_command_training_teacher": True,
            "samples_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        },
    }


def test_risk_targets_retain_nonmonotonic_candidate_safety_and_source_hash(tmp_path):
    entry = reference(tmp_path)
    labels, valid, sources = constant_command_risk_targets([entry], "train")
    assert labels.tolist() == [[0, 1, 0, 1, 1]]
    assert valid.tolist() == [True]
    assert sources[str(tmp_path / "samples.jsonl")] == entry["manifest"]["samples_sha256"]


@pytest.mark.parametrize("invalid", ["hash", "braking", "candidate", "horizon"])
def test_risk_targets_reject_changed_or_incompatible_forecasts(tmp_path, invalid):
    entry = reference(tmp_path)
    path = tmp_path / "samples.jsonl"
    row = json.loads(path.read_text())
    forecast = row["training_only_speed_forecast"]
    if invalid == "braking":
        forecast["future_braking_contingencies"] = True
    elif invalid == "candidate":
        del forecast["collision_time_by_target"]["6.0"]
    elif invalid == "horizon":
        forecast["horizon_s"] = 1.6
    raw = json.dumps(row)
    path.write_text(raw)
    if invalid != "hash":
        entry["manifest"]["samples_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    with pytest.raises(ValueError):
        constant_command_risk_targets([entry], "train")


def test_old_replay_never_receives_auxiliary_expert_labels(tmp_path):
    path = tmp_path / "train-replay-prior"
    path.mkdir()
    entry = reference(path)
    labels, valid, sources = constant_command_risk_targets([entry], "train")
    assert not valid.any() and not labels.any() and not sources


@pytest.mark.parametrize("valid_rows", [[True, False], [True, True], [False, False]])
def test_elementwise_mask_matches_selected_rows_including_empty_batches(valid_rows):
    torch.manual_seed(617)
    actual_logits = torch.randn(2, 5, requires_grad=True)
    expected_logits = actual_logits.detach().clone().requires_grad_(True)
    targets = torch.randint(2, (2, 5)).float()
    valid = torch.tensor(valid_rows)
    actual = masked_risk_loss(actual_logits, targets, valid)
    expected = (
        torch.nn.functional.binary_cross_entropy_with_logits(
            expected_logits[valid], targets[valid], pos_weight=torch.full((5,), 4.0)
        )
        if valid.any()
        else expected_logits.sum() * 0
    )
    assert torch.allclose(actual, expected)
    actual.backward()
    expected.backward()
    assert torch.allclose(actual_logits.grad, expected_logits.grad)


def test_auxiliary_trains_vision_without_navigation_or_exporting_a_runtime_head():
    torch.set_num_threads(2)
    torch.manual_seed(617)
    model, auxiliary = MultiViewTrafficCNN(), VisualTrafficRiskAuxiliary()
    keys = set(model.state_dict())
    before = {key: value.clone() for key, value in model.state_dict().items()}
    visual = model.vision(torch.rand(6, 15, 64, 128) - 0.5).reshape(2, 384)
    logits = auxiliary(visual, torch.tensor([0.0, 10.0]), torch.tensor([0, 1]))
    loss = masked_risk_loss(logits, torch.ones(2, 5), torch.tensor([True, True]))
    optimizer = torch.optim.AdamW([*model.parameters(), *auxiliary.parameters()], lr=0.01)
    loss.backward()
    assert model.vision[0].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.branches.parameters())
    optimizer.step()
    assert set(model.state_dict()) == keys
    assert not torch.equal(before["vision.0.weight"], model.vision[0].weight)
    assert all(
        torch.equal(value, model.state_dict()[key])
        for key, value in before.items()
        if key.startswith("branches.")
    )
    assert np.isfinite(float(loss.detach()))


def test_forecast_speed_objective_can_require_acceleration_instead_of_braking():
    prediction = torch.tensor([[0.0, 10 / 18, -3.0]], requires_grad=True)
    loss = forecast_safe_speed_loss(
        prediction, torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]]), torch.tensor([True])
    )
    loss.backward()
    assert prediction.grad[0, 1] < 0
    assert prediction.grad[0, 2] > 0


def test_forecast_speed_objective_learns_to_resume_when_stopping_is_unsafe():
    prediction = torch.tensor([[0.0, 10 / 18, 2.0]], requires_grad=True)
    loss = forecast_safe_speed_loss(
        prediction, torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]]), torch.tensor([True])
    )
    loss.backward()
    assert loss > 0 and prediction.grad[0, 2] > 0


def test_forecast_speed_objective_brakes_when_only_slower_commands_are_safe():
    prediction = torch.tensor([[0.0, 14 / 18, -3.0]], requires_grad=True)
    loss = forecast_safe_speed_loss(
        prediction, torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0]]), torch.tensor([True])
    )
    loss.backward()
    assert prediction.grad[0, 1] > 0


@pytest.mark.parametrize("risk", [[0.0, 0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0, 1.0]])
def test_forecast_speed_objective_skips_nondiscriminating_or_impossible_forecasts(risk):
    prediction = torch.tensor([[0.0, 0.5, -2.0]], requires_grad=True)
    loss = forecast_safe_speed_loss(prediction, torch.tensor([risk]), torch.tensor([True]))
    loss.backward()
    assert loss == 0 and not prediction.grad.any()


@pytest.mark.parametrize(
    ("speed", "stop", "risks"),
    [(1.0, 2.0, [0.0, 1.0, 1.0, 1.0, 1.0]), (2.0, -2.0, [1.0, 1.0, 1.0, 1.0, 0.0])],
)
def test_training_speed_objective_matches_native_hard_stop_and_clip(speed, stop, risks):
    prediction = torch.tensor([[0.0, speed, stop]], requires_grad=True)
    loss = forecast_safe_speed_loss(prediction, torch.tensor([risks]), torch.tensor([True]))
    assert loss == 0
