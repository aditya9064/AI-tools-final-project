"""Lane-level route observation: local planned waypoints, never steering or traffic controls."""

import numpy as np

DISTANCES_M = (3.0, 5.0, 8.0, 12.0, 20.0)


def route_anchor(vehicle, lane_index):
    """Closest connected centerline segment on the selected planned lane."""
    navigation = vehicle.navigation
    roads = list(zip(navigation.checkpoints[:-1], navigation.checkpoints[1:], strict=True))
    current = navigation._target_checkpoints_index[0]
    graph = vehicle.engine.current_map.road_network.graph
    candidates = []
    for index in range(max(0, current - 1), min(len(roads), current + 2)):
        start, end = roads[index]
        lanes = graph[start][end]
        lane = lanes[min(lane_index, len(lanes) - 1)]
        longitude, _ = lane.local_coordinates(vehicle.position)
        longitude = float(np.clip(longitude, 0, lane.length))
        distance = float(np.linalg.norm(lane.position(longitude, 0) - vehicle.position))
        candidates.append((distance, -index, lane, longitude))
    _, negative_index, lane, longitude = min(candidates, key=lambda item: (item[0], item[1]))
    return roads, graph, -negative_index, lane, longitude


def local_route_points(vehicle, lane_index, distances=DISTANCES_M):
    roads, graph, index, lane, longitude = route_anchor(vehicle, lane_index)
    heading = np.asarray(vehicle.heading, dtype=float)
    left = np.array([-heading[1], heading[0]])
    points = []
    for distance in distances:
        target_lane = lane
        target_longitude = longitude + distance
        road_index = index
        while target_longitude > target_lane.length and road_index + 1 < len(roads):
            target_longitude -= target_lane.length
            road_index += 1
            start, end = roads[road_index]
            lanes = graph[start][end]
            target_lane = lanes[min(lane_index, len(lanes) - 1)]
        delta = target_lane.position(target_longitude, 0) - vehicle.position
        points.extend([float(delta @ heading), float(delta @ left)])
    return np.asarray(points, dtype=np.float32)
