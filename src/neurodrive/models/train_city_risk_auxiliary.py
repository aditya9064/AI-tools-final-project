"""Training-only visual supervision from recorded constant-command forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

RISK_SPEEDS_KMH = (0.0, 6.0, 10.0, 14.0, 18.0)


def masked_risk_loss(logits, targets, valid):
    """Equivalent to selecting valid rows, without nondeterministic MPS scatter backward."""
    if logits.shape != targets.shape or logits.shape[1] != 5 or valid.shape != logits.shape[:1]:
        raise ValueError("Risk logits, targets and validity shapes differ")
    weights = valid.to(logits.dtype).reshape(-1, 1)
    per_candidate = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=logits.new_full((5,), 4), reduction="none"
    )
    return (per_candidate * weights).sum() / (weights.sum() * 5).clamp(min=1)


def forecast_safe_speed_loss(prediction, risks, valid):
    """Train toward a forecast-safe command; no projection is added at inference."""
    probability = prediction[:, 2].sigmoid()
    soft_go = 1 - probability
    # Exact native stop/clip forward values, with a straight-through gate gradient.
    go = (prediction[:, 2] < 0).to(prediction.dtype) + (soft_go - soft_go.detach())
    desired = prediction[:, 1].clamp(0, 1) * go
    grid = desired.new_tensor(RISK_SPEEDS_KMH) / 18
    safe = risks < 0.5
    eligible = valid & safe.any(dim=1) & (~safe).any(dim=1)
    with torch.no_grad():
        distance = (desired.detach().reshape(-1, 1) - grid).square()
        choice = torch.where(safe, distance, distance.new_full(distance.shape, 2)).argmin(dim=1)
        target = (F.one_hot(choice, num_classes=5).to(grid.dtype) * grid).sum(dim=1)
    loss = F.smooth_l1_loss(desired, target, beta=0.15, reduction="none")
    weights = eligible.to(loss.dtype)
    return (loss * weights).sum() / weights.sum().clamp(min=1)


def constant_command_risk_targets(entries, split):
    labels, validity, sources = [], [], {}
    for entry in entries:
        if entry["split"] != split:
            continue
        count = entry["retained_frames"]
        values = np.zeros((count, 5), np.float32)
        valid = np.zeros(count, bool)
        manifest = entry["manifest"]
        if (
            manifest.get("constant_command_training_teacher") is True
            and "replay-" not in Path(entry["episode"]).name
        ):
            path = Path(entry["episode"]) / "samples.jsonl"
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != manifest["samples_sha256"]:
                raise ValueError("Risk-label source hash mismatch")
            rows = [json.loads(line) for line in raw.splitlines()][:count]
            if len(rows) != count:
                raise ValueError("Risk-label observation count mismatch")
            for index, row in enumerate(rows):
                forecast = row["training_only_speed_forecast"]
                if forecast.get("future_braking_contingencies") is not False:
                    raise ValueError("Risk targets require constant commands without later braking")
                if (
                    not np.isclose(forecast.get("horizon_s", 0), 4)
                    or forecast.get("calibrated_ego_dynamics") is not True
                ):
                    raise ValueError("Risk targets require calibrated four-second forecasts")
                risks = forecast["collision_time_by_target"]
                if set(risks) != {str(speed) for speed in RISK_SPEEDS_KMH}:
                    raise ValueError("Incomplete five-speed risk targets")
                for column, speed in enumerate(RISK_SPEEDS_KMH):
                    time = risks[str(speed)]
                    if time is not None and (
                        isinstance(time, bool)
                        or not isinstance(time, (float, int))
                        or not np.isfinite(time)
                        or time < 0
                    ):
                        raise ValueError("Invalid collision-time target")
                    values[index, column] = time is not None
                valid[index] = True
            sources[str(path)] = sha
        labels.append(values)
        validity.append(valid)
    return np.concatenate(labels), np.concatenate(validity), sources


class VisualTrafficRiskAuxiliary(nn.Module):
    """No navigation, world state or future input; this head is discarded at export."""

    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(388, 64), nn.ReLU(), nn.Linear(64, 5))

    def forward(self, visual, speed, command):
        turn = F.one_hot(command.long(), num_classes=3).to(visual.dtype)
        return self.head(torch.cat([visual, speed.reshape(-1, 1) / 30, turn], dim=1))
