"""Training-only counterfactual speed labels from recorded future NPC footprints.

NPC futures are privileged labels, never CNN inputs. They remain fixed to the
recorded behavior and are not a guarantee of counterfactual safe execution.
"""

import math

import numpy as np

from neurodrive.data.city_speed_dynamics import (
    MAXIMUM_DECELERATION,
    NEGATIVE_ACTION_GAIN,
    POSITIVE_ACTION_GAIN,
)

TARGETS = np.array([0.0, 6.0, 10.0, 14.0, 18.0])
TIMES = np.arange(21) * 0.2


class RoutePolyline:
    def __init__(self, points, headings):
        self.points = np.asarray(points, dtype=float)
        self.headings = np.unwrap(np.asarray(headings, dtype=float))
        segments = np.diff(self.points, axis=0)
        lengths = np.linalg.norm(segments, axis=1)
        if len(self.points) < 2 or (lengths <= 1e-9).any():
            raise ValueError("Route needs distinct ordered centerline samples")
        self.segments, self.lengths = segments, lengths
        self.arc = np.r_[0.0, np.cumsum(lengths)]

    def project(self, position):
        position = np.asarray(position)
        fractions = np.clip(
            ((position - self.points[:-1]) * self.segments).sum(axis=1) / self.lengths**2, 0, 1
        )
        centers = self.points[:-1] + fractions[:, None] * self.segments
        index = int(np.argmin(((centers - position) ** 2).sum(axis=1)))
        arc = self.arc[index] + fractions[index] * self.lengths[index]
        return arc, centers[index], float(np.interp(arc, self.arc, self.headings))

    def pose(self, arc):
        arc = np.asarray(arc, dtype=float)
        points = np.stack([np.interp(arc, self.arc, self.points[:, k]) for k in [0, 1]], axis=-1)
        heading = np.interp(arc, self.arc, self.headings)
        # Match the original planned-lane forecast's straight extrapolation at
        # the route endpoint rather than inventing a stop at the last sample.
        beyond = np.maximum(0, arc - self.arc[-1])
        points += beyond[..., None] * np.array(
            [math.cos(self.headings[-1]), math.sin(self.headings[-1])]
        )
        return points, heading


def candidate_distances(speed_mps):
    targets = np.repeat(TARGETS, 3)
    brake_at = np.tile([1.0, 2.0, 4.2], 5)
    speed = np.full(15, speed_mps, dtype=float)
    distance = np.zeros(15)
    history = [distance.copy()]
    for tick in range(1, 41):
        desired = np.where(tick * 0.1 <= brake_at, targets, 0)
        action = np.clip(0.2 * (desired - speed * 3.6), -1, 1)
        acceleration = np.where(
            action >= 0,
            POSITIVE_ACTION_GAIN * action,
            np.maximum(-MAXIMUM_DECELERATION, NEGATIVE_ACTION_GAIN * action),
        )
        next_speed = np.maximum(0, speed + acceleration * 0.1)
        distance += (speed + next_speed) * 0.05
        speed = next_speed
        if tick % 2 == 0:
            history.append(distance.copy())
    return np.stack(history, axis=1)


def overlaps_future(positions, headings, ego_size, traffic_frames):
    """Batch the same 0.25m-margin SAT test over candidate/time/vehicle axes."""
    candidates, times = headings.shape
    count = max(len(frame) for frame in traffic_frames)
    if count == 0:
        return np.zeros((candidates, times), dtype=bool)
    centers = np.zeros((times, count, 2))
    angles = np.zeros((times, count))
    extents = np.zeros((times, count, 2))
    valid = np.zeros((times, count), dtype=bool)
    for tick, frame in enumerate(traffic_frames):
        for index, (position, heading, length, width) in enumerate(frame):
            centers[tick, index] = position
            angles[tick, index] = heading
            extents[tick, index] = [length / 2 + 0.25, width / 2 + 0.25]
            valid[tick, index] = True
    cosine, sine = np.cos(headings), np.sin(headings)
    ego_axes = np.stack([np.stack([cosine, sine], -1), np.stack([-sine, cosine], -1)], -2)
    cosine, sine = np.cos(angles), np.sin(angles)
    npc_axes = np.stack([np.stack([cosine, sine], -1), np.stack([-sine, cosine], -1)], -2)
    shape = (candidates, times, count, 2, 2)
    axes = np.concatenate(
        [np.broadcast_to(ego_axes[:, :, None], shape), np.broadcast_to(npc_axes[None], shape)],
        axis=-2,
    )
    delta = centers[None] - positions[:, :, None]
    projection = abs(np.einsum("ctnkd,ctnd->ctnk", axes, delta))
    ego_extent = np.asarray(ego_size) / 2 + 0.25
    radius_ego = (abs(np.einsum("ctnkd,ctad->ctnka", axes, ego_axes)) * ego_extent).sum(axis=-1)
    radius_npc = (
        abs(np.einsum("ctnkd,tnad->ctnka", axes, npc_axes)) * extents[None, :, :, None]
    ).sum(axis=-1)
    return (((projection <= radius_ego + radius_npc).all(axis=-1)) & valid[None]).any(axis=-1)


def future_speed_label(route, rows, index, allow_future_braking=False):
    if index + 40 >= len(rows):
        raise ValueError("A complete four-second recorded future is required")
    row = rows[index]
    scene = row["training_only_privileged_scene"]
    arc, center, route_heading = route.project(row["position"])
    distances = candidate_distances(row["speed_kmh"] / 3.6)
    positions, headings = route.pose(arc + distances)
    offset = np.asarray(row["position"]) - center
    heading_error = (scene["ego_heading"] - route_heading + math.pi) % (2 * math.pi) - math.pi
    positions += offset * np.exp(-distances[..., None] / 5)
    headings += heading_error * np.exp(-distances / 3)
    traffic = []
    for tick in range(21):
        observed = rows[index + tick * 2]["training_only_privileged_scene"]["traffic"]
        traffic.append([(v["position"], v["heading"], *v["size"]) for v in observed])
    collisions = overlaps_future(positions, headings, scene["ego_size"], traffic)
    risks = np.where(collisions.any(axis=1), np.argmax(collisions, axis=1) * 0.2, np.inf)
    risk_by_target = []
    exposure_by_target = []
    progress_by_target = []
    for start in range(0, 15, 3):
        group = np.arange(start, start + 3)
        if not allow_future_braking:
            group = group[-1:]
        safe = group[np.isinf(risks[group])]
        best = (
            max(safe, key=lambda k: distances[k, -1])
            if len(safe)
            else max(group, key=lambda k: (risks[k], -int(collisions[k].sum()), distances[k, -1]))
        )
        risk_by_target.append(risks[best])
        exposure_by_target.append(int(collisions[best].sum()))
        progress_by_target.append(float(distances[best, -1]))
    point, _ = route.pose(arc + 5)
    left = np.array([-math.sin(scene["ego_heading"]), math.cos(scene["ego_heading"])])
    preferred = 18.0 if abs((point - row["position"]) @ left) > 0.15 else 10.0
    safe = [i for i, risk in enumerate(risk_by_target) if np.isinf(risk)]
    selected = (
        min(safe, key=lambda i: (abs(TARGETS[i] - preferred), -TARGETS[i]))
        if safe
        else max(
            range(5),
            key=lambda i: (risk_by_target[i], -exposure_by_target[i], progress_by_target[i]),
        )
    )
    return float(TARGETS[selected]), {
        "method": "recorded-future NPC footprints; training labels only; fixed NPC response",
        "horizon_s": 4.0,
        "future_braking_contingencies": allow_future_braking,
        "preferred_speed_kmh": preferred,
        "fallback_if_all_forecasts_overlap": (
            "latest first overlap, then least overlap duration, then progress"
        ),
        "collision_time_by_target": {
            str(float(target)): None if np.isinf(risk) else float(risk)
            for target, risk in zip(TARGETS, risk_by_target, strict=True)
        },
    }
