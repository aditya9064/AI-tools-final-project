"""Training planner compares the consequences of stopping and continuing."""

from types import SimpleNamespace

import numpy as np

from neurodrive.data.planned_speed_teacher import choose_speed


def test_planner_can_move_when_staying_still_is_the_hazard(monkeypatch):
    ego = SimpleNamespace(speed=0.0, position=np.zeros(2), heading_theta=0.0, LENGTH=4.5, WIDTH=1.8)
    npc = SimpleNamespace(
        position=np.array([10.0, 0.0]),
        velocity=np.array([0.0, 1.0]),
        heading_theta=0.0,
        LENGTH=4.5,
        WIDTH=1.8,
    )
    env = SimpleNamespace(
        agent=ego, engine=SimpleNamespace(traffic_manager=SimpleNamespace(traffic_vehicles=[npc]))
    )
    monkeypatch.setattr(
        "neurodrive.data.planned_speed_teacher.planned_route_pose",
        lambda vehicle, lane, distance: (np.array([distance, 0.0]), 0.0),
    )
    monkeypatch.setattr(
        "neurodrive.data.planned_speed_teacher.traffic_route_pose",
        lambda vehicle, t: (np.array([10.0, t]), 0.0),
    )
    monkeypatch.setattr(
        "neurodrive.data.planned_speed_teacher.rectangles_overlap_any",
        lambda ego_position, ego_heading, ego_length, ego_width, forecasts: (
            forecasts[0][0][1] > 2 and ego_position[0] < 1
        ),
    )
    speed, forecast = choose_speed(env, 0, preferred_speed=10.0)
    assert speed == 10.0
    assert forecast["collision_time_by_target"]["0.0"] is not None
    assert forecast["collision_time_by_target"]["10.0"] is None


def test_stopped_rollout_does_not_teleport_towards_adjacent_lane(monkeypatch):
    ego = SimpleNamespace(
        speed=0.0, position=np.array([0.0, 3.5]), heading_theta=0.0, LENGTH=4.5, WIDTH=1.8
    )
    npc = SimpleNamespace(
        position=np.array([10.0, 10.0]),
        velocity=np.zeros(2),
        heading_theta=0.0,
        LENGTH=4.5,
        WIDTH=1.8,
    )
    env = SimpleNamespace(
        agent=ego, engine=SimpleNamespace(traffic_manager=SimpleNamespace(traffic_vehicles=[npc]))
    )
    monkeypatch.setattr(
        "neurodrive.data.planned_speed_teacher.planned_route_pose",
        lambda vehicle, lane, distance: (np.array([distance, 0.0]), 0.0),
    )
    monkeypatch.setattr(
        "neurodrive.data.planned_speed_teacher.traffic_route_pose",
        lambda vehicle, t: (np.array([10.0, 10.0]), 0.0),
    )
    stationary = []

    def overlap(position, *args):
        if abs(position[0]) < 1e-8:
            stationary.append(position.copy())
        return False

    monkeypatch.setattr("neurodrive.data.planned_speed_teacher.rectangles_overlap_any", overlap)
    choose_speed(env, 1, preferred_speed=10.0)
    assert len(stationary) >= 63
    assert all(np.array_equal(position, [0.0, 3.5]) for position in stationary)


def test_short_constant_command_teacher_does_not_assume_later_braking(monkeypatch):
    ego = SimpleNamespace(speed=0.0, position=np.zeros(2), heading_theta=0.0, LENGTH=4.5, WIDTH=1.8)
    env = SimpleNamespace(
        agent=ego, engine=SimpleNamespace(traffic_manager=SimpleNamespace(traffic_vehicles=[]))
    )
    monkeypatch.setattr(
        "neurodrive.data.planned_speed_teacher.planned_route_pose",
        lambda vehicle, lane, distance: (np.array([distance, 0.0]), 0.0),
    )
    speed, forecast = choose_speed(
        env,
        1,
        preferred_speed=18.0,
        horizon=1.6,
        calibrated_dynamics=True,
        allow_future_braking=False,
    )
    assert speed == 18.0
    assert forecast["horizon_s"] == 1.6
    assert not forecast["future_braking_contingencies"]
    assert all(t > 1.6 for t in forecast["planned_brake_time_s"].values())


def test_short_teacher_waits_for_a_close_stationary_vehicle(monkeypatch):
    ego = SimpleNamespace(speed=0.0, position=np.zeros(2), heading_theta=0.0, LENGTH=4.5, WIDTH=1.8)
    npc = SimpleNamespace(
        position=np.array([6.0, 0.0]),
        velocity=np.zeros(2),
        heading_theta=0.0,
        LENGTH=4.5,
        WIDTH=1.8,
    )
    env = SimpleNamespace(
        agent=ego, engine=SimpleNamespace(traffic_manager=SimpleNamespace(traffic_vehicles=[npc]))
    )
    monkeypatch.setattr(
        "neurodrive.data.planned_speed_teacher.planned_route_pose",
        lambda vehicle, lane, distance: (np.array([distance, 0.0]), 0.0),
    )
    monkeypatch.setattr(
        "neurodrive.data.planned_speed_teacher.traffic_route_pose",
        lambda vehicle, t: (vehicle.position.copy(), 0.0),
    )
    speed, forecast = choose_speed(
        env,
        1,
        preferred_speed=18.0,
        horizon=1.6,
        calibrated_dynamics=True,
        allow_future_braking=False,
    )
    assert speed == 0.0
    assert forecast["collision_time_by_target"]["0.0"] is None
    assert forecast["collision_time_by_target"]["18.0"] is not None
