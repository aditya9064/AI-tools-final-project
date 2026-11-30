"""Three mounted RGB views share a temporal CNN encoder; route steering remains learned."""

import torch
from torch import nn

from neurodrive.models.city_dual import (
    DUAL_OUTER_STOP_PREPROCESSING,
    CameraTrafficCNN,
    DualCityCNN,
    initialize_traffic,
)

MULTIVIEW_PREPROCESSING = {
    **DUAL_OUTER_STOP_PREPROCESSING,
    "camera_views": ["front", "left", "right"],
    "side_bearings_degrees": [60.0, -60.0],
    "side_horizontal_fov_degrees": 90.0,
    "camera_channel_order": "five front frames, five left frames, five right frames",
    "camera_normalization_roundtrip": "float16 then float32, identically in training and inference",
    "speed_branch": "shared temporal Conv2D encoder over three RGB views; learned speed/stop",
}


class MultiViewTrafficCNN(CameraTrafficCNN):
    def __init__(self):
        super().__init__()
        for branch in self.branches:
            branch[0] = nn.Linear(435, 64)

    def forward(self, images, speeds, commands, navigation):
        batch = len(images)
        visual = self.vision(images.reshape(batch * 3, 15, 64, 128)).reshape(batch, 384)
        features = torch.cat([visual, speeds.reshape(-1, 1) / 30.0, navigation], dim=1)
        outputs = torch.stack([branch(features) for branch in self.branches], dim=1)
        selected = (commands[:, None] == torch.arange(3, device=images.device)).to(outputs.dtype)
        return (outputs * selected[:, :, None]).sum(dim=1)


def initialize_multiview(model, saved):
    if saved.get("architecture") == "MultiViewTrafficCNN":
        model.load_state_dict(saved["state_dict"])
        return
    base = CameraTrafficCNN()
    if saved.get("architecture") == "CameraTrafficCNN":
        base.load_state_dict(saved["state_dict"])
    else:
        initialize_traffic(base, saved)
    state = base.state_dict()
    for i in range(3):
        key = f"branches.{i}.0.weight"
        original = state[key]
        expanded = torch.zeros(64, 435)
        expanded[:, :128] = original[:, :128]
        expanded[:, 384:] = original[:, 128:]
        state[key] = expanded
    model.load_state_dict(state)


class MultiViewCityCNN(DualCityCNN):
    def __init__(self):
        super().__init__()
        self.traffic = MultiViewTrafficCNN()
