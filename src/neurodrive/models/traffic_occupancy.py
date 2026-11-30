"""Training-only angular occupancy targets; no simulator-state input at inference."""

import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

DEPTH_EDGES = np.array([0.0, 5.0, 10.0, 18.0, 30.0, 45.0])
VIEW_FOV_DEGREES = [65.0, 90.0, 90.0]
ANGLE_BINS = 6
VIEW_BEARINGS = [0.0, math.pi / 3, -math.pi / 3]
GRID_SIZE = (len(DEPTH_EDGES) - 1) * ANGLE_BINS


def _angular_targets(row, motion=False):
    """Approximate per-view nearest vehicle centers, without claiming pixel visibility.

    Current pre-action poses alone supply supervision. Vertical visibility,
    occlusion and finite body size are not modeled. Only the nearest center in
    each angular sector is retained. The pinned mounted sensor is 0.8 m forward.
    """
    scene = row.get("training_only_privileged_scene")
    if scene is None:
        raise ValueError("Angular supervision requires a recorded current scene")
    ego = np.asarray(row["position"], dtype=float)
    heading = float(scene["ego_heading"])
    points = np.asarray([v["position"] for v in scene["traffic"]], dtype=float).reshape(-1, 2)
    camera = ego + 0.8 * np.array([math.cos(heading), math.sin(heading)])
    offsets = points - camera
    distances = np.linalg.norm(offsets, axis=1)
    bearings = np.arctan2(offsets[:, 1], offsets[:, 0]) - heading
    target = np.zeros((3, len(DEPTH_EDGES) - 1, ANGLE_BINS), np.float32)
    velocities = np.zeros((*target.shape, 2), np.float32)
    if motion:
        if "speed_kmh" not in row or any("velocity" not in v for v in scene["traffic"]):
            raise ValueError(
                "Motion supervision requires recorded current velocities and ego speed"
            )
        ego_velocity = (
            float(row["speed_kmh"]) / 3.6 * np.array([math.cos(heading), math.sin(heading)])
        )
    for view, yaw in enumerate(VIEW_BEARINGS):
        angle_edges = np.radians(np.linspace(-0.5, 0.5, ANGLE_BINS + 1) * VIEW_FOV_DEGREES[view])
        angle = (bearings - yaw + np.pi) % (2 * np.pi) - np.pi
        sectors = np.searchsorted(angle_edges, angle, side="right") - 1
        depths = np.searchsorted(DEPTH_EDGES, distances, side="right") - 1
        for sector in range(ANGLE_BINS):
            indices = np.flatnonzero(
                (sectors == sector) & (depths >= 0) & (depths < len(DEPTH_EDGES) - 1)
            )
            if len(indices):
                nearest = indices[np.argmin(distances[indices])]
                target[view, depths[nearest], sector] = 1
                if motion:
                    ray = offsets[nearest] / max(distances[nearest], 1e-6)
                    relative = np.asarray(scene["traffic"][nearest]["velocity"]) - ego_velocity
                    tangent = np.array([-ray[1], ray[0]])
                    velocities[view, depths[nearest], sector] = np.clip(
                        np.array([relative @ ray, relative @ tangent]) / 15.0, -1, 1
                    )
    return target.reshape(3, GRID_SIZE), velocities.reshape(3, GRID_SIZE, 2)


def angular_occupancy(row):
    return _angular_targets(row)[0]


def angular_occupancy_and_motion(row):
    """Approximate current relative radial/tangential velocity, not future or optical flow."""
    return _angular_targets(row, motion=True)


class OccupancySamples(Dataset):
    def __init__(self, samples, targets, motions=None):
        if len(samples) != len(targets):
            raise ValueError("Occupancy labels and observations differ")
        self.samples, self.targets = samples, targets
        if motions is not None and len(motions) != len(targets):
            raise ValueError("Motion and occupancy counts differ")
        self.motions = motions

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = (*self.samples[index], torch.from_numpy(self.targets[index]))
        return (
            (*sample, torch.from_numpy(self.motions[index])) if self.motions is not None else sample
        )


class OccupancyAuxiliary(nn.Module):
    """Shared visual training head; excluded from exported driving weights."""

    def __init__(self, traffic, motion=False):
        super().__init__()
        self.traffic = traffic
        self.motion = motion
        self.head = nn.Linear(128, GRID_SIZE * (3 if motion else 1))
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[:GRID_SIZE].fill_(-2.0)

    def forward(self, images, speeds, commands, navigation):
        batch = len(images)
        encoded = self.traffic.vision(images.reshape(batch * 3, 15, 64, 128))
        visual = encoded.reshape(batch, 384)
        features = torch.cat([visual, speeds.reshape(-1, 1) / 30.0, navigation], dim=1)
        outputs = torch.stack([branch(features) for branch in self.traffic.branches], dim=1)
        selected = (commands[:, None] == torch.arange(3, device=images.device)).to(outputs.dtype)
        traffic = (outputs * selected[:, :, None]).sum(dim=1)
        auxiliary = self.head(encoded).reshape(batch, 3, -1)
        result = (traffic, auxiliary[:, :, :GRID_SIZE])
        return (
            (*result, auxiliary[:, :, GRID_SIZE:].reshape(batch, 3, GRID_SIZE, 2))
            if self.motion
            else result
        )
