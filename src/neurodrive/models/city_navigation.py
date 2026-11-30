"""Navigation-aided CNN: camera/route history in, learned steering and speed out."""

import numpy as np
import torch
from torch import nn

from neurodrive.models.city_policy import CITY_SPEED_PREPROCESSING, CityCNN

FRAME_OFFSETS = [-20, -10, -4, -2, 0]
NAVIGATION_FIELDS = [
    "current_checkpoint_forward",
    "current_checkpoint_right",
    "current_road_radius",
    "current_road_bend_direction",
    "current_road_bend_angle",
    "next_checkpoint_forward",
    "next_checkpoint_right",
    "next_road_radius",
    "next_road_bend_direction",
    "next_road_bend_angle",
]
CITY_NAVIGATION_PREPROCESSING = {
    **CITY_SPEED_PREPROCESSING,
    "frame_offsets": FRAME_OFFSETS,
    "episode_start_padding": "repeat first observation",
    "navigation_fields": NAVIGATION_FIELDS,
    "navigation_normalization": "2 * simulator navi_info - 1",
    "navigation_history_offsets": FRAME_OFFSETS,
}
CITY_NAVIGATION_DIFFERENCE_PREPROCESSING = {
    **CITY_NAVIGATION_PREPROCESSING,
    "navigation_encoding": "current_and_backward_differences",
}


def encode_navigation_history(history):
    """Invertible conditioning of past route observations; no new information or controls."""
    parts = [
        history[4],
        (history[4] - history[3]) / 0.2,
        (history[3] - history[2]) / 0.2,
        (history[2] - history[1]) / 0.6,
        history[1] - history[0],
    ]
    return torch.stack(parts).flatten() if torch.is_tensor(history) else np.stack(parts).reshape(-1)


class CityNavigationCNN(CityCNN):
    def __init__(self):
        super().__init__(channels=15)
        self.branches = nn.ModuleList(
            [nn.Sequential(nn.Linear(179, 64), nn.ELU(), nn.Linear(64, 2)) for _ in range(3)]
        )

    def forward(self, images, speeds, commands, navigation):
        features = torch.cat([self.vision(images), speeds.reshape(-1, 1) / 30.0, navigation], dim=1)
        outputs = torch.stack([branch(features) for branch in self.branches], dim=1)
        selected = (commands[:, None] == torch.arange(3, device=images.device)).to(outputs.dtype)
        return (outputs * selected[:, :, None]).sum(dim=1)


def initialize_from_city(model, saved, navigation_differences=False):
    if (
        saved.get("preprocessing", {}).get("navigation_encoding")
        == "current_and_backward_differences"
        and not navigation_differences
    ):
        raise ValueError("Difference-encoded checkpoint requires matching navigation encoding")
    state = dict(saved["state_dict"])
    expected = model.state_dict()
    old = state["vision.0.weight"]
    if old.shape != expected["vision.0.weight"].shape:
        expanded = torch.zeros_like(expected["vision.0.weight"])
        expanded[:, -old.shape[1] :] = old
        state["vision.0.weight"] = expanded
    for i in range(3):
        name = f"branches.{i}.0.weight"
        if state[name].shape != expected[name].shape:
            expanded = torch.zeros_like(expected[name])
            expanded[:, : state[name].shape[1]] = state[name]
            state[name] = expanded
        if (
            navigation_differences
            and saved.get("preprocessing", {}).get("navigation_encoding")
            != "current_and_backward_differences"
        ):
            weight = state[name].clone()
            old = weight[:, 129:].reshape(64, 5, 10)
            transformed = torch.stack(
                [
                    old.sum(dim=1),
                    -0.2 * old[:, :4].sum(dim=1),
                    -0.2 * old[:, :3].sum(dim=1),
                    -0.6 * old[:, :2].sum(dim=1),
                    -old[:, 0],
                ],
                dim=1,
            )
            weight[:, 129:] = transformed.reshape(64, 50)
            state[name] = weight
    model.load_state_dict(state)
