"""Frozen learned driving functions with a learned, observation-only left correction gate."""

import torch
from torch import nn

from neurodrive.models.city_maneuver_vision import (
    WideContextManeuverVisionCityCNN,
    WideContextManeuverVisionTrafficCNN,
)


class ResidualLeftManeuverVisionTrafficCNN(WideContextManeuverVisionTrafficCNN):
    def __init__(self):
        super().__init__()
        self.left_gate = nn.Sequential(nn.Linear(437, 64), nn.ELU(), nn.Linear(64, 6))
        self.register_buffer(
            "correction_speeds", torch.tensor([0.0, 6.0, 10.0, 14.0, 18.0]) / 18, persistent=False
        )

    @staticmethod
    def gate_features(features, source):
        desired = torch.where(source[:, 2] >= 0, 0.0, source[:, 1].clamp(0, 1))
        return torch.cat([features, desired[:, None], source[:, 2].sigmoid()[:, None]], dim=1)

    def decode_left(self, source, logits):
        choice = logits.argmax(dim=1)
        speed = self.correction_speeds[(choice - 1).clamp(min=0)]
        stop_logit = logits[:, 1] - torch.logsumexp(
            torch.cat([logits[:, :1], logits[:, 2:]], dim=1), dim=1
        )
        correction = torch.stack([source[:, 0], speed, stop_logit], dim=1)
        return torch.where((choice == 0)[:, None], source, correction)

    def heads_from_features(self, features, commands):
        source = self.branches[1](features)
        left = self.decode_left(source, self.left_gate(self.gate_features(features, source)))
        outputs = torch.stack([self.branches[0](features), left, self.branches[2](features)], dim=1)
        selected = (commands[:, None] == torch.arange(3, device=commands.device)).to(outputs.dtype)
        return (outputs * selected[:, :, None]).sum(dim=1)

    def forward(self, images, speeds, commands, navigation):
        batch = len(images)
        views = images.reshape(batch * 3, 15, 64, 128)
        base = self.vision(views).reshape(batch, 384)
        left = self.left_vision(views).reshape(batch, 384)
        visual = torch.where((commands == 1)[:, None], left, base)
        navigation = torch.where(self.navigation_enabled(commands)[:, None], navigation, 0.0)
        features = torch.cat([visual, speeds.reshape(-1, 1) / 30, navigation], dim=1)
        return self.heads_from_features(features, commands)


class ResidualLeftManeuverVisionCityCNN(WideContextManeuverVisionCityCNN):
    def __init__(self):
        super().__init__()
        self.traffic = ResidualLeftManeuverVisionTrafficCNN()


def initialize_residual_left(model, source):
    result = model.load_state_dict(source.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert set(result.missing_keys) == {
        "left_gate.0.weight",
        "left_gate.0.bias",
        "left_gate.2.weight",
        "left_gate.2.bias",
    }
    with torch.no_grad():
        model.left_gate[0].weight[:, :435].copy_(source.branches[1][0].weight)
        model.left_gate[0].weight[:, 435:].zero_()
        model.left_gate[0].bias.copy_(source.branches[1][0].bias)
        model.left_gate[2].weight.zero_()
        model.left_gate[2].bias.zero_()
        model.left_gate[2].bias[0] = 6
