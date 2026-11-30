"""Privileged collision lookahead for training labels only; never used by the CNN evaluator."""

import math

import numpy as np


def rectangles_overlap(a, heading_a, length_a, width_a, b, heading_b, length_b, width_b):
    axes_a = np.array(
        [[math.cos(heading_a), math.sin(heading_a)], [-math.sin(heading_a), math.cos(heading_a)]]
    )
    axes_b = np.array(
        [[math.cos(heading_b), math.sin(heading_b)], [-math.sin(heading_b), math.cos(heading_b)]]
    )
    extent_a = np.array([length_a / 2 + 0.25, width_a / 2 + 0.25])
    extent_b = np.array([length_b / 2 + 0.25, width_b / 2 + 0.25])
    delta = np.asarray(b) - np.asarray(a)
    for axis in [*axes_a, *axes_b]:
        radius_a = np.abs(axes_a @ axis) @ extent_a
        radius_b = np.abs(axes_b @ axis) @ extent_b
        if abs(delta @ axis) > radius_a + radius_b:
            return False
    return True


def rectangles_overlap_any(a, heading, length, width, others):
    """Batch the same separating-axis check across forecast traffic hypotheses."""
    if not others:
        return False
    positions = np.asarray([o[0] for o in others], dtype=float)
    angles = np.asarray([o[1] for o in others], dtype=float)
    extents = np.asarray([[o[2] / 2 + 0.25, o[3] / 2 + 0.25] for o in others])
    ego_axes = np.array(
        [[math.cos(heading), math.sin(heading)], [-math.sin(heading), math.cos(heading)]]
    )
    cosine, sine = np.cos(angles), np.sin(angles)
    other_axes = np.stack(
        [np.stack([cosine, sine], axis=1), np.stack([-sine, cosine], axis=1)], axis=1
    )
    axes = np.concatenate([np.broadcast_to(ego_axes, (len(others), 2, 2)), other_axes], axis=1)
    delta = positions - np.asarray(a)
    projection = abs(np.einsum("hkd,hd->hk", axes, delta))
    radius_a = (
        abs(np.einsum("hkd,ad->hka", axes, ego_axes))
        * np.array([length / 2 + 0.25, width / 2 + 0.25])
    ).sum(axis=2)
    radius_b = (abs(np.einsum("hkd,had->hka", axes, other_axes)) * extents[:, None, :]).sum(axis=2)
    return bool(((projection <= radius_a + radius_b).all(axis=1)).any())


def route_point(vehicle, initial_lane, distance):
    lane = initial_lane
    longitude, lateral = lane.local_coordinates(vehicle.position)
    longitude += distance
    checkpoints = vehicle.navigation.checkpoints
    roads = list(zip(checkpoints[:-1], checkpoints[1:], strict=True))
    if tuple(lane.index[:2]) in roads:
        index = roads.index(tuple(lane.index[:2]))
        while longitude > lane.length and index + 1 < len(roads):
            longitude -= lane.length
            index += 1
            start, end = roads[index]
            lanes = vehicle.engine.current_map.road_network.graph[start][end]
            lane = lanes[min(initial_lane.index[2], len(lanes) - 1)]
    return lane.position(longitude, lateral * math.exp(-distance / 5)), lane.heading_theta_at(
        longitude
    )


def planned_route_pose(vehicle, lane_index, distance):
    from neurodrive.simulator.route_guidance import local_route_points

    local = local_route_points(vehicle, lane_index, distances=(distance, distance + 0.2)).reshape(
        2, 2
    )
    forward = np.asarray(vehicle.heading, dtype=float)
    left = np.array([-forward[1], forward[0]])
    # MetaDrive Vector overloads addition elementwise; convert BEFORE matrix broadcasting.
    world = np.asarray(vehicle.position, dtype=float) + local[:, :1] * forward + local[:, 1:] * left
    tangent = world[1] - world[0]
    return world[0], math.atan2(tangent[1], tangent[0])


def traffic_route_pose(vehicle, t):
    speed = float(vehicle.speed)
    if speed < 0.1:
        return np.asarray(vehicle.position, dtype=float), float(vehicle.heading_theta)
    lane_index = int(vehicle.lane_index[-1])
    current_center, current_heading = planned_route_pose(vehicle, lane_index, 0)
    position, heading = planned_route_pose(vehicle, lane_index, speed * t)
    position += (np.asarray(vehicle.position) - current_center) * math.exp(-speed * t / 5.0)
    error = (vehicle.heading_theta - current_heading + math.pi) % (2 * math.pi) - math.pi
    return position, heading + error * math.exp(-speed * t / 3.0)


def collision_lookahead(
    env, expert, horizon=3.0, search_radius=35, planned_lane_index=None, traffic_routes=False
):
    ego = env.agent
    current_speed = max(float(ego.speed), 0)
    cruise = max(current_speed, expert.target_speed / 3.6)
    transition = max(0.0, (cruise - current_speed) / 2.5)
    traffic = [
        v
        for v in env.engine.traffic_manager.traffic_vehicles
        if np.linalg.norm(np.asarray(v.position) - ego.position) < search_radius
    ]
    for t in np.arange(0, horizon + 0.01, 0.25):
        acceleration_time = min(t, transition)
        distance = (
            current_speed * acceleration_time
            + 1.25 * acceleration_time**2
            + cruise * max(0, t - transition)
        )
        if planned_lane_index is None:
            position, heading = route_point(ego, expert.routing_target_lane, distance)
        else:
            position, heading = planned_route_pose(ego, planned_lane_index, distance)
        forward = np.array([math.cos(heading), math.sin(heading)])
        for vehicle in traffic:
            hypotheses = [
                (
                    np.asarray(vehicle.position) + np.asarray(vehicle.velocity) * t,
                    vehicle.heading_theta,
                )
            ]
            if traffic_routes:
                hypotheses.append(traffic_route_pose(vehicle, float(t)))
            for other, other_heading in hypotheses:
                if (other - position) @ forward < -3:
                    continue
                if rectangles_overlap(
                    position,
                    heading,
                    ego.LENGTH,
                    ego.WIDTH,
                    other,
                    other_heading,
                    vehicle.LENGTH,
                    vehicle.WIDTH,
                ):
                    return float(t)
    return None
