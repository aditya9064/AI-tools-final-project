"""Training-only forecasting geometry uses numeric world-coordinate broadcasting."""

from types import SimpleNamespace

import numpy as np
import pytest

from neurodrive.data.city_teacher import (
    collision_lookahead,
    planned_route_pose,
    rectangles_overlap,
    rectangles_overlap_any,
)


def test_local_forecast_translation_handles_metadrive_vector_semantics(monkeypatch):
    class LegacyVector(tuple):
        def __add__(self, other):
            raise AssertionError("Convert the simulator vector before matrix addition")

    vehicle = SimpleNamespace(position=LegacyVector((60.0, 7.0)), heading=(0.0, 1.0))
    monkeypatch.setattr(
        "neurodrive.simulator.route_guidance.local_route_points",
        lambda *args, **kwargs: np.array([5.0, 2.0, 5.2, 2.0]),
    )
    position, heading = planned_route_pose(vehicle, 0, 5)
    assert position.tolist() == pytest.approx([58.0, 12.0])
    assert heading == pytest.approx(np.pi / 2)


def test_rectangles_detect_crossing_truck_at_impact():
    assert rectangles_overlap([58.7, 6.3], 0.48, 4.515, 1.852, [59.2, 8.3], -2.08, 5.74, 2.3)
    assert not rectangles_overlap([58.7, 6.3], 0.48, 4.515, 1.852, [69.2, 18.3], -2.08, 5.74, 2.3)


def test_route_forecast_keeps_linear_motion_hazard_as_uncertainty(monkeypatch):
    ego = SimpleNamespace(speed=0.0, position=np.array([0.0, 0.0]), LENGTH=4.5, WIDTH=1.8)
    traffic = SimpleNamespace(
        position=np.array([8.0, 5.0]),
        velocity=np.array([0.0, -2.0]),
        heading_theta=-np.pi / 2,
        LENGTH=5.7,
        WIDTH=2.3,
    )
    env = SimpleNamespace(
        agent=ego,
        engine=SimpleNamespace(traffic_manager=SimpleNamespace(traffic_vehicles=[traffic])),
    )
    expert = SimpleNamespace(target_speed=18)
    monkeypatch.setattr(
        "neurodrive.data.city_teacher.planned_route_pose",
        lambda vehicle, lane, distance: (np.array([distance, 0.0]), 0.0),
    )
    monkeypatch.setattr(
        "neurodrive.data.city_teacher.traffic_route_pose",
        lambda v, t: (np.array([100.0, 100.0]), 0.0),
    )
    assert collision_lookahead(env, expert, planned_lane_index=0, traffic_routes=True) is not None


def test_batched_forecast_geometry_matches_scalar_sat():
    rng = np.random.default_rng(1002)
    for _ in range(60):
        position = rng.uniform(-10, 10, 2)
        heading = float(rng.uniform(-np.pi, np.pi))
        others = [
            (
                rng.uniform(-20, 20, 2),
                float(rng.uniform(-np.pi, np.pi)),
                float(rng.uniform(4, 6)),
                float(rng.uniform(1.5, 2.5)),
            )
            for j in range(42)
        ]
        expected = any(rectangles_overlap(position, heading, 4.515, 1.852, *o) for o in others)
        assert rectangles_overlap_any(position, heading, 4.515, 1.852, others) == expected
