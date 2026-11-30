"""Two learned CNN branches: local-route steering and camera-based traffic speed/stop."""

import torch
from torch import nn

from neurodrive.models.city_navigation import (
    CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
    CityNavigationCNN,
    initialize_from_city,
)

DUAL_PREPROCESSING = {
    **CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
    "local_route_points_m": [3.0, 5.0, 8.0, 12.0, 20.0],
    "local_route_scale_m": 5.0,
    "local_route_coordinates": "forward, left; selected lane centerline",
    "learned_stop_head": True,
    "stop_logit_threshold": 0.0,
    "steering_branch": "Conv1D over local planned waypoints",
    "speed_branch": "Conv2D over camera history plus route context",
}
DUAL_REGRESSION_PREPROCESSING = {
    **DUAL_PREPROCESSING,
    "learned_stop_head": False,
    "speed_branch": "Conv2D camera desired speed regression; no stop classifier",
}
DUAL_OUTER_PREPROCESSING = {
    **DUAL_REGRESSION_PREPROCESSING,
    "route_lane_preference": "outer legal lane; fixed before drive, no traffic-state input",
}
DUAL_OUTER_STOP_PREPROCESSING = {
    **DUAL_OUTER_PREPROCESSING,
    "learned_stop_head": True,
    "speed_branch": DUAL_PREPROCESSING["speed_branch"],
}


class RouteSteeringCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(2, 32, 3, padding=1),
            nn.ELU(),
            nn.Conv1d(32, 32, 3, padding=1),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(160, 64),
            nn.ELU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, points):
        x = points.reshape(-1, 5, 2).transpose(1, 2)
        reflection = x * torch.tensor([1.0, -1.0], device=x.device).reshape(1, 2, 1)
        output = self.net(torch.cat([x, reflection], dim=0)).flatten()
        n = len(points)
        return (output[:n] - output[n:]) / 2


class CameraTrafficCNN(CityNavigationCNN):
    def __init__(self):
        super().__init__()
        for branch in self.branches:
            branch[-1] = nn.Linear(64, 3)


def initialize_traffic(model, saved):
    temporary = CityNavigationCNN()
    initialize_from_city(temporary, saved, navigation_differences=True)
    state = temporary.state_dict()
    for i in range(3):
        weight = torch.zeros(3, 64)
        bias = torch.zeros(3)
        weight[:2] = state[f"branches.{i}.2.weight"]
        bias[:2] = state[f"branches.{i}.2.bias"]
        bias[2] = -2
        state[f"branches.{i}.2.weight"] = weight
        state[f"branches.{i}.2.bias"] = bias
    model.load_state_dict(state)


class DualCityCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.traffic = CameraTrafficCNN()
        self.route = RouteSteeringCNN()

    def forward(self, images, speeds, commands, navigation, local_route):
        traffic = self.traffic(images, speeds, commands, navigation)
        steering = self.route(local_route) * 4
        return torch.stack([steering, traffic[:, 1], traffic[:, 2]], dim=1)
