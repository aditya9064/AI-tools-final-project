import torch
from torch import nn

from neurodrive.models.city_residual_left import ResidualLeftManeuverVisionTrafficCNN
from neurodrive.models.train_city_left_stops import retention_loss, validation_metrics


def test_extra_stop_weight_amplifies_only_the_executed_stop_correction():
    teacher = torch.zeros(2, 6)
    labels = torch.tensor([1, 3])
    corrected = torch.ones(2, dtype=torch.bool)
    first = teacher.clone().requires_grad_()
    second = teacher.clone().requires_grad_()
    retention_loss(first, teacher, labels, corrected, 4, 1).backward()
    retention_loss(second, teacher, labels, corrected, 4, 3).backward()
    torch.testing.assert_close(second.grad[0], 3 * first.grad[0])
    torch.testing.assert_close(second.grad[1], first.grad[1])


def test_validation_explicitly_counts_a_missed_stop_among_speed_corrections():
    class FixedGate(nn.Module):
        def __init__(self, choices):
            super().__init__()
            self.choices = choices

        def forward(self, values):
            logits = values.new_full((4, 6), -4)
            logits[torch.arange(4), self.choices] = 4
            return logits

    model = ResidualLeftManeuverVisionTrafficCNN().eval()
    values = {
        "gate_features": torch.zeros(4, 437),
        "source_left": torch.tensor([[0, 0, -4.0]] * 4),
        "commands": torch.ones(4, dtype=torch.long),
        "correction_mask": torch.tensor([False, False, True, True]),
        "new": torch.tensor([False, False, True, True]),
        "episode_ids": torch.tensor([0, 0, 1, 1]),
        "expected": torch.tensor([0, 0, 0, 10 / 18]),
        "teacher_choices": torch.zeros(4, dtype=torch.long),
        "labels": torch.tensor([0, 0, 1, 3]),
    }
    model.left_gate = FixedGate([0, 0, 3, 3])
    missed = validation_metrics(model, values)
    model.left_gate = FixedGate([0, 0, 1, 3])
    stopped = validation_metrics(model, values)
    assert missed["validation_stop_corrections"] == 1
    assert missed["missed_stop_rate"] == 1 and stopped["missed_stop_rate"] == 0
    assert missed["selection_score"] > stopped["selection_score"] + 2
