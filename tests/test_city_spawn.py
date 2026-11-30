"""Reset-only physical overlap repair preserves valid starts and traffic population."""

from types import SimpleNamespace

import numpy as np
import pytest

from neurodrive.simulator.city_spawn import (
    bodies_overlap,
    separate_initial_overlaps,
    valid_initial_scene_report,
)


class Lane:
    length = 50.0
    index = ("a", "b", 0)

    def local_coordinates(self, position):
        return tuple(position)

    def position(self, longitude, lateral):
        return np.array([longitude, lateral])


class Vehicle:
    def __init__(self, x, length=4.515):
        self.position = np.array([float(x), 0.0])
        self.heading_theta = 0.0
        self.LENGTH, self.WIDTH = length, 1.852
        self.lane = Lane()

    def set_position(self, position):
        self.position = np.asarray(position).copy()


def environment(ego, traffic):
    return SimpleNamespace(
        agent=ego,
        episode_step=0,
        engine=SimpleNamespace(traffic_manager=SimpleNamespace(traffic_vehicles=traffic)),
    )


def test_only_penetrating_body_moves_to_an_unoccupied_slot_on_its_existing_lane():
    ego, truck, other = Vehicle(5), Vehicle(10, 5.74), Vehicle(20)
    assert bodies_overlap(ego, truck)
    result = separate_initial_overlaps(environment(ego, [truck, other]))
    assert result["traffic_count_before"] == result["traffic_count_after"] == 2
    assert len(result["relocations"]) == 1
    assert truck.position.tolist() == [30.0, 0.0]
    assert other.position.tolist() == [20.0, 0.0]
    assert ego.position.tolist() == [5.0, 0.0]


def test_no_safety_halo_and_no_repair_after_driving_starts():
    ego, car = Vehicle(5), Vehicle(10, 4.6)
    env = environment(ego, [car])
    assert not bodies_overlap(ego, car)
    assert separate_initial_overlaps(env)["relocations"] == []
    env.episode_step = 1
    with pytest.raises(ValueError, match="forbidden"):
        separate_initial_overlaps(env)


def test_failure_restores_position_and_never_removes_a_vehicle():
    ego, truck = Vehicle(5), Vehicle(10, 5.74)
    truck.lane.length = 10
    env = environment(ego, [truck])
    with pytest.raises(RuntimeError, match="No collision-free"):
        separate_initial_overlaps(env)
    assert truck.position.tolist() == [10.0, 0.0]
    assert len(env.engine.traffic_manager.traffic_vehicles) == 1


def test_valid_start_gate_requires_retained_population_and_a_clear_initial_state():
    report = {"config": {"ensure_clear_spawn": True}}
    assert not valid_initial_scene_report(report)
    report["initial_spawn_protocol"] = {
        "traffic_count_before": 8,
        "traffic_count_after": 8,
        "initial_ego_overlap_after": False,
    }
    assert valid_initial_scene_report(report)
    report["initial_spawn_protocol"]["traffic_count_after"] = 7
    assert not valid_initial_scene_report(report)
    report["config"]["ensure_clear_spawn"] = False
    assert valid_initial_scene_report(report)
