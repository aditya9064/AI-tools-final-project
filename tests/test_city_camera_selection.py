"""Validation selects effective controls while giving complete episodes equal weight."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurodrive.models.train_camera_traffic import evaluate  # noqa: E402


def corpus(first_episode_frames):
    values = [0.0] * first_episode_frames + [1.0]
    n = len(values)
    return {
        "images": np.stack([np.full((3, 64, 128), value, np.float32) for value in values]),
        "actions": np.zeros((n, 2), np.float32),
        "speeds": np.zeros(n, np.float32),
        "commands": np.zeros(n, np.int64),
        "navigation": np.full((n, 10), 0.5, np.float32),
        "episode": np.asarray([0] * first_episode_frames + [1]),
    }


class FixedTrafficPrediction(torch.nn.Module):
    def __init__(self, stop=False):
        super().__init__()
        self.stop = stop

    def forward(self, image, speed, command, navigation):
        desired = image[:, -1, 0, 0]
        return torch.stack(
            [torch.zeros_like(desired), desired, torch.full_like(desired, 1 if self.stop else -1)],
            dim=1,
        )


def test_long_easy_episode_cannot_dilute_macro_validation_error():
    short = evaluate(FixedTrafficPrediction(), corpus(1), "cpu")
    long = evaluate(FixedTrafficPrediction(), corpus(10), "cpu")
    assert long["speed_mae"] < short["speed_mae"]
    assert short["episode_macro_speed_score"] == pytest.approx(0.65)
    assert long["episode_macro_speed_score"] == pytest.approx(short["episode_macro_speed_score"])


def test_validation_scores_the_learned_stop_decision_and_effective_speed():
    metrics = evaluate(FixedTrafficPrediction(stop=True), corpus(1), "cpu")
    assert metrics["speed_mae"] == 0
    assert metrics["episode_macro_speed_score"] == 0
    assert metrics["stop_recall"] == 1
