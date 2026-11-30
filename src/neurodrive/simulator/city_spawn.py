"""Opt-in reset-only repair of physical ego/NPC body overlap; no driving controls."""

import math

import numpy as np


def valid_initial_scene_report(report):
    if not report.get("config", {}).get("ensure_clear_spawn", False):
        return True
    initial = report.get("initial_spawn_protocol", {})
    count = initial.get("traffic_count_before")
    return (
        type(count) is int
        and count >= 0
        and initial.get("traffic_count_after") == count
        and initial.get("initial_ego_overlap_after") is False
    )


def bodies_overlap(a, b):
    """Exact planar rectangle SAT with no teaching safety margin."""
    axes = []
    for v in (a, b):
        h = float(v.heading_theta)
        axes.append(np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]]))
    delta = np.asarray(b.position) - np.asarray(a.position)
    for axis in np.concatenate(axes):
        radius_a = abs(axes[0] @ axis) @ np.array([a.LENGTH / 2, a.WIDTH / 2])
        radius_b = abs(axes[1] @ axis) @ np.array([b.LENGTH / 2, b.WIDTH / 2])
        if abs(delta @ axis) > radius_a + radius_b:
            return False
    return True


def separate_initial_overlaps(env):
    """Keep every NPC, moving only penetrating bodies to a free slot on the same lane.

    Called exactly once at reset before the first controller observation/action.
    Traffic behavior, speed, vehicle types and population remain unchanged.
    """
    if env.episode_step != 0:
        raise ValueError("Spawn repair is forbidden after the first decision")
    ego = env.agent
    traffic = list(env.engine.traffic_manager.traffic_vehicles)
    repairs = []
    for vehicle in traffic:
        if not bodies_overlap(ego, vehicle):
            continue
        original = np.asarray(vehicle.position).copy()
        lane = vehicle.lane
        longitude, lateral = lane.local_coordinates(original)
        candidates = np.arange(10.0, lane.length - vehicle.LENGTH / 2, 10.0)
        candidates = sorted(candidates, key=lambda x: (abs(x - longitude), x < longitude, x))
        for candidate in candidates:
            vehicle.set_position(lane.position(candidate, lateral))
            if all(
                not bodies_overlap(other, vehicle)
                for other in [ego, *traffic]
                if other is not vehicle
            ):
                repairs.append(
                    {
                        "from": original.tolist(),
                        "to": np.asarray(vehicle.position).tolist(),
                        "lane_index": list(lane.index),
                        "length": vehicle.LENGTH,
                        "width": vehicle.WIDTH,
                    }
                )
                break
        else:
            vehicle.set_position(original)
            raise RuntimeError("No collision-free initial slot; no vehicle may be removed")
    assert len(traffic) == len(env.engine.traffic_manager.traffic_vehicles)
    assert not any(bodies_overlap(ego, v) for v in traffic)
    return {
        "protocol": "reset-only exact body overlap repair; no safety halo or driving intervention",
        "traffic_count_before": len(traffic),
        "traffic_count_after": len(traffic),
        "relocations": repairs,
        "initial_ego_overlap_after": False,
    }
