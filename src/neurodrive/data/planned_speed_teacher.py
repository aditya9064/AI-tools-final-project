"""Privileged multi-speed trajectory comparisons for training labels only."""

import math

import numpy as np

from neurodrive.data.city_teacher import (
    planned_route_pose,
    rectangles_overlap_any,
    traffic_route_pose,
)


def choose_speed(
    env,
    lane_index,
    preferred_speed=18.0,
    horizon=4.0,
    dt=0.2,
    calibrated_dynamics=False,
    allow_future_braking=True,
):
    ego = env.agent
    times = np.arange(0, horizon + 0.001, dt)
    nearby = [
        v
        for v in env.engine.traffic_manager.traffic_vehicles
        if np.linalg.norm(np.asarray(v.position) - np.asarray(ego.position)) < 65
    ]
    forecasts = []
    for t in times:
        hypotheses = []
        for v in nearby:
            # Both hypotheses are retained: fast NPCs can cut beyond their lane centerline.
            hypotheses.append(
                (
                    np.asarray(v.position) + np.asarray(v.velocity) * t,
                    float(v.heading_theta),
                    v.LENGTH,
                    v.WIDTH,
                )
            )
            p, h = traffic_route_pose(v, float(t))
            hypotheses.append((p, h, v.LENGTH, v.WIDTH))
            straight = np.asarray(v.position) + np.asarray(v.velocity) * t
            angle_error = (h - v.heading_theta + math.pi) % (2 * math.pi) - math.pi
            hypotheses.append(
                ((straight + p) / 2, v.heading_theta + angle_error / 2, v.LENGTH, v.WIDTH)
            )
        forecasts.append(hypotheses)
    current_center, current_heading = planned_route_pose(ego, lane_index, 0)
    offset = np.asarray(ego.position) - current_center
    heading_error = (ego.heading_theta - current_heading + math.pi) % (2 * math.pi) - math.pi
    candidates = [0.0, 6.0, 10.0, 14.0, 18.0]
    risks = {}
    distances = {}
    brake_times = {}
    for target in candidates:
        rollouts = []
        for brake_at in [1.0, 2.0, horizon + dt] if allow_future_braking else [horizon + dt]:
            speed = float(ego.speed)
            distance = 0.0
            impact = None
            for i, t in enumerate(times):
                if i:
                    desired = target if t <= brake_at else 0.0
                    if calibrated_dynamics:
                        from neurodrive.data.city_speed_dynamics import forecast_speed_step

                        next_speed, traveled = forecast_speed_step(speed, desired, dt)
                        distance += traveled
                    else:
                        acceleration = float(np.clip(1.5 * (desired / 3.6 - speed), -8.0, 2.5))
                        next_speed = max(0.0, speed + acceleration * dt)
                        distance += (speed + next_speed) * dt / 2
                    speed = next_speed
                position, heading = planned_route_pose(ego, lane_index, distance)
                position += offset * math.exp(-distance / 5.0)
                heading += heading_error * math.exp(-distance / 3.0)
                if rectangles_overlap_any(position, heading, ego.LENGTH, ego.WIDTH, forecasts[i]):
                    impact = float(t)
                    break
            rollouts.append((impact, distance, brake_at))
        safe_rollouts = [r for r in rollouts if r[0] is None]
        best = (
            max(safe_rollouts, key=lambda r: r[1])
            if safe_rollouts
            else max(rollouts, key=lambda r: r[0])
        )
        risks[target], distances[target], brake_times[target] = best
    safe = [v for v in candidates if risks[v] is None]
    if safe:
        selected = min(safe, key=lambda v: (abs(v - preferred_speed), -v))
    else:
        # A stop can itself be hit by oncoming traffic. Compare it to moving through.
        selected = max(candidates, key=lambda v: (risks[v], -v))
    return selected, {
        "collision_time_by_target": {str(k): v for k, v in risks.items()},
        "predicted_distance_m": {str(k): v for k, v in distances.items()},
        "planned_brake_time_s": {str(k): v for k, v in brake_times.items()},
        "any_safe_candidate": bool(safe),
        "preferred_speed_kmh": preferred_speed,
        "horizon_s": horizon,
        "forecast_dt_s": dt,
        "calibrated_ego_dynamics": calibrated_dynamics,
        "future_braking_contingencies": allow_future_braking,
    }
