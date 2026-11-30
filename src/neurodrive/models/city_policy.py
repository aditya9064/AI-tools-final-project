"""Navigation-conditioned city CNN predicting steering and throttle/brake from vision."""

from collections import deque
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

COMMANDS = {"forward": 0, "left": 1, "right": 2}
CITY_PREPROCESSING = {
    "input_size": [160, 90],
    "crop_top": 22,
    "resize": [128, 64],
    "normalization": "RGB / 255 - 0.5",
    "speed_divisor": 30,
    "outputs": ["normalized_steering", "normalized_throttle_brake"],
}
CITY_SPEED_PREPROCESSING = {
    **CITY_PREPROCESSING,
    "outputs": ["normalized_steering", "learned_target_speed_kmh"],
    "target_speed_scale": 18.0,
    "speed_tracker": "clip(0.2 * (CNN target speed - measured speed), -1, 1)",
}
CITY_TEMPORAL_PREPROCESSING = {
    **CITY_SPEED_PREPROCESSING,
    "frame_offsets": [-4, -2, 0],
    "episode_start_padding": "repeat first observation",
}


def city_preprocess(image):
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    if image.mode != "RGB" or image.size != (160, 90):
        raise ValueError("City CNN requires a 160x90 RGB observation.")
    return (
        np.asarray(
            image.crop((0, 22, 160, 90)).resize((128, 64), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ).transpose(2, 0, 1)
        / 255.0
        - 0.5
    )


class CityCNN(nn.Module):
    def __init__(self, channels=3):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(channels, 24, 5, 2),
            nn.ELU(),
            nn.Conv2d(24, 36, 5, 2),
            nn.ELU(),
            nn.Conv2d(36, 48, 3, 2),
            nn.ELU(),
            nn.Conv2d(48, 64, 3, 2),
            nn.ELU(),
            nn.Flatten(),
            nn.Linear(768, 128),
            nn.ELU(),
        )
        self.branches = nn.ModuleList(
            [nn.Sequential(nn.Linear(129, 64), nn.ELU(), nn.Linear(64, 2)) for _ in range(3)]
        )

    def forward(self, images, speeds, commands):
        features = torch.cat([self.vision(images), speeds.reshape(-1, 1) / 30.0], dim=1)
        outputs = torch.stack([branch(features) for branch in self.branches], dim=1)
        return outputs[torch.arange(len(images), device=images.device), commands]


class TemporalCityCNN(CityCNN):
    def __init__(self):
        super().__init__(channels=9)

    def forward(self, images, speeds, commands):
        features = torch.cat([self.vision(images), speeds.reshape(-1, 1) / 30.0], dim=1)
        outputs = torch.stack([branch(features) for branch in self.branches], dim=1)
        selected = (commands[:, None] == torch.arange(3, device=images.device)).to(outputs.dtype)
        return (outputs * selected[:, :, None]).sum(dim=1)


class CityPolicy:
    def __init__(self, checkpoint):
        from neurodrive.models.city_dual import (
            DUAL_OUTER_PREPROCESSING,
            DUAL_OUTER_STOP_PREPROCESSING,
            DUAL_PREPROCESSING,
            DUAL_REGRESSION_PREPROCESSING,
            DualCityCNN,
        )
        from neurodrive.models.city_multiview import MULTIVIEW_PREPROCESSING, MultiViewCityCNN
        from neurodrive.models.city_navigation import (
            CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
            CITY_NAVIGATION_PREPROCESSING,
            CityNavigationCNN,
        )

        saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if saved["preprocessing"] not in (
            CITY_PREPROCESSING,
            CITY_SPEED_PREPROCESSING,
            CITY_TEMPORAL_PREPROCESSING,
            CITY_NAVIGATION_PREPROCESSING,
            CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
            DUAL_PREPROCESSING,
            DUAL_REGRESSION_PREPROCESSING,
            DUAL_OUTER_PREPROCESSING,
            DUAL_OUTER_STOP_PREPROCESSING,
            MULTIVIEW_PREPROCESSING,
        ):
            raise ValueError("City preprocessing differs from the checkpoint.")
        self.control_mode = saved.get("control_mode", "direct")
        self.traffic_navigation_used = saved.get("traffic_navigation_used", True)
        self.last_target_speed = None
        self.last_speed_head_kmh = None
        self.requires_local_route = saved["preprocessing"] in (
            DUAL_PREPROCESSING,
            DUAL_REGRESSION_PREPROCESSING,
            DUAL_OUTER_PREPROCESSING,
            DUAL_OUTER_STOP_PREPROCESSING,
            MULTIVIEW_PREPROCESSING,
        )
        self.requires_side_views = saved["preprocessing"] == MULTIVIEW_PREPROCESSING
        self.learned_stop_head = saved["preprocessing"].get("learned_stop_head", False)
        self.last_stop_probability = None
        self.requires_navigation = saved["preprocessing"] in (
            CITY_NAVIGATION_PREPROCESSING,
            CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
            DUAL_PREPROCESSING,
            DUAL_REGRESSION_PREPROCESSING,
            DUAL_OUTER_PREPROCESSING,
            DUAL_OUTER_STOP_PREPROCESSING,
            MULTIVIEW_PREPROCESSING,
        )
        self.route_lane_preference = saved["preprocessing"].get(
            "route_lane_preference", "initial lane"
        )
        self.navigation_encoding = saved["preprocessing"].get(
            "navigation_encoding", "raw_history" if self.requires_navigation else None
        )
        self.frame_offsets = saved["preprocessing"].get("frame_offsets", [0])
        self.history_size = 1 - min(self.frame_offsets)
        self.temporal = len(self.frame_offsets) > 1
        self.history = deque(maxlen=self.history_size)
        self.navigation_history = deque(maxlen=self.history_size)
        self.side_history = {name: deque(maxlen=self.history_size) for name in ["left", "right"]}
        if saved.get("architecture") == "ResidualLeftManeuverVisionCityCNN":
            if not self.requires_side_views:
                raise ValueError("Residual visual policy requires three mounted camera views")
            from neurodrive.models.city_residual_left import ResidualLeftManeuverVisionCityCNN

            self.model = ResidualLeftManeuverVisionCityCNN().eval()
        elif saved.get("architecture") in {
            "ManeuverVisionCityCNN",
            "ContextManeuverVisionCityCNN",
            "WideContextManeuverVisionCityCNN",
            "DiscreteLeftManeuverVisionCityCNN",
            "WideAllManeuverVisionCityCNN",
        }:
            if not self.requires_side_views:
                raise ValueError("Independent visual branches require the three-view preprocessing")
            from neurodrive.models.city_maneuver_vision import (
                ContextManeuverVisionCityCNN,
                DiscreteLeftManeuverVisionCityCNN,
                ManeuverVisionCityCNN,
                WideAllManeuverVisionCityCNN,
                WideContextManeuverVisionCityCNN,
            )

            cls = {
                "ManeuverVisionCityCNN": ManeuverVisionCityCNN,
                "ContextManeuverVisionCityCNN": ContextManeuverVisionCityCNN,
                "WideContextManeuverVisionCityCNN": WideContextManeuverVisionCityCNN,
                "DiscreteLeftManeuverVisionCityCNN": DiscreteLeftManeuverVisionCityCNN,
                "WideAllManeuverVisionCityCNN": WideAllManeuverVisionCityCNN,
            }[saved["architecture"]]
            self.model = cls().eval()
        else:
            self.model = (
                MultiViewCityCNN()
                if self.requires_side_views
                else DualCityCNN()
                if self.requires_local_route
                else CityNavigationCNN()
                if self.requires_navigation
                else TemporalCityCNN()
                if self.temporal
                else CityCNN()
            ).eval()
        self.model.load_state_dict(saved["state_dict"])
        if not self.traffic_navigation_used:
            if not self.requires_local_route or any(
                torch.count_nonzero(branch[0].weight[:, -50:])
                for branch in self.model.traffic.branches
            ):
                raise ValueError("Traffic navigation ablation requires zero navigation weights")

    def __call__(self, image, speed, command, navigation=None, local_route=None, side_views=None):
        if command not in COMMANDS or not np.isfinite(speed) or speed < 0:
            raise ValueError("Invalid city policy speed or navigation instruction.")
        if self.requires_side_views and (
            not isinstance(side_views, dict) or set(side_views) != {"left", "right"}
        ):
            raise ValueError(
                "Three-view CNN requires synchronized left and right mounted RGB views"
            )
        current = city_preprocess(image)
        if self.requires_side_views:
            current = current.astype(np.float16).astype(np.float32)
        if self.temporal:
            if not self.history:
                self.history.extend([current.copy() for _ in range(self.history_size - 1)])
            self.history.append(current)
            current = np.concatenate(
                [self.history[self.history_size - 1 + i] for i in self.frame_offsets], axis=0
            )
        if self.requires_side_views:
            views = [current]
            for name in ["left", "right"]:
                view = city_preprocess(side_views[name]).astype(np.float16).astype(np.float32)
                history = self.side_history[name]
                if not history:
                    history.extend([view.copy() for _ in range(self.history_size - 1)])
                history.append(view)
                views.append(
                    np.concatenate(
                        [history[self.history_size - 1 + i] for i in self.frame_offsets], axis=0
                    )
                )
            current = np.concatenate(views, axis=0)
        x = torch.from_numpy(current[None])
        features = None
        if self.requires_navigation and not self.traffic_navigation_used:
            features = torch.zeros(1, 50)
        elif self.requires_navigation:
            n = np.asarray(navigation, dtype=np.float32)
            if n.shape != (10,) or not np.isfinite(n).all() or (n < 0).any() or (n > 1).any():
                raise ValueError("Navigation-aided CNN requires ten normalized route features")
            n = 2 * n - 1
            if not self.navigation_history:
                self.navigation_history.extend([n.copy() for _ in range(self.history_size - 1)])
            self.navigation_history.append(n.copy())
            history = np.stack(
                [self.navigation_history[self.history_size - 1 + i] for i in self.frame_offsets]
            )
            if self.navigation_encoding == "current_and_backward_differences":
                from neurodrive.models.city_navigation import encode_navigation_history

                history = encode_navigation_history(history)
            features = torch.from_numpy(history.reshape(1, -1))
        with torch.inference_mode():
            inputs = [
                x,
                torch.tensor([speed], dtype=torch.float32),
                torch.tensor([COMMANDS[command]]),
            ]
            if features is not None:
                inputs.append(features)
            if self.requires_local_route:
                points = np.asarray(local_route, dtype=np.float32)
                if points.shape != (10,) or not np.isfinite(points).all():
                    raise ValueError("Route CNN requires ten finite local waypoint coordinates")
                inputs.append(torch.from_numpy(points.reshape(1, 10) / 5))
            result = self.model(*inputs)[0].numpy()
        result[0] /= 4.0
        if not np.isfinite(result).all():
            raise RuntimeError("Non-finite city policy action.")
        if self.control_mode == "target-speed":
            self.last_target_speed = float(np.clip(result[1], 0, 1) * 18.0)
            self.last_speed_head_kmh = self.last_target_speed
            if self.learned_stop_head:
                self.last_stop_probability = float(1 / (1 + np.exp(-np.clip(result[2], -40, 40))))
                if result[2] >= 0:
                    self.last_target_speed = 0.0
            result[1] = np.clip(0.2 * (self.last_target_speed - speed), -1, 1)
        return np.clip(result[:2], -1, 1).astype(float).tolist()
