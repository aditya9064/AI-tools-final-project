import json
import math
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from neurodrive.evaluation import obstacle_stop
from neurodrive.evaluation.obstacle_stop import StopCriteria, StopTracker


@pytest.mark.parametrize(
    "values",
    [
        {"max_steps": 0},
        {"hold_steps": True},
        {"hold_steps": 301},
        {"minimum_clearance_m": 0},
        {"stopped_speed_kmh": math.nan},
        {"minimum_peak_speed_kmh": math.inf},
    ],
)
def test_invalid_stop_criteria(values):
    with pytest.raises(ValueError):
        StopCriteria(**values)


def tracker_after_approach():
    tracker = StopTracker(StopCriteria(hold_steps=3))
    assert not tracker.update(
        speed_kmh=5.0,
        clearance_m=12.0,
        approach_m=2.0,
        longitudinal_action=0.3,
        detected=True,
    )
    return tracker


def update_stopped(tracker, **changes):
    measurements = {
        "speed_kmh": 0.5,
        "clearance_m": 2.0,
        "approach_m": 3.0,
        "longitudinal_action": -0.1,
        "detected": True,
    }
    measurements.update(changes)
    return tracker.update(**measurements)


def test_exact_speed_clearance_and_duration_thresholds():
    tracker = tracker_after_approach()
    assert not update_stopped(tracker)
    assert not update_stopped(tracker)
    assert update_stopped(tracker)
    assert tracker.consecutive_stopped_steps == 3


@pytest.mark.parametrize(
    "changes",
    [{"speed_kmh": 0.5001}, {"clearance_m": 1.9999}, {"approach_m": 1.9999}],
)
def test_near_miss_threshold_is_not_success(changes):
    tracker = tracker_after_approach()
    for _ in range(4):
        assert not update_stopped(tracker, **changes)


def test_hold_steps_must_be_consecutive():
    tracker = tracker_after_approach()
    assert not update_stopped(tracker)
    assert not update_stopped(tracker)
    assert not update_stopped(tracker, speed_kmh=0.6)
    assert tracker.consecutive_stopped_steps == 0
    assert not update_stopped(tracker)
    assert not update_stopped(tracker)
    assert update_stopped(tracker)


def test_initial_rest_without_approach_and_braking_is_not_success():
    tracker = StopTracker(StopCriteria(hold_steps=2))
    for _ in range(3):
        assert not tracker.update(
            speed_kmh=0,
            clearance_m=20,
            approach_m=0,
            longitudinal_action=0,
            detected=True,
        )


def test_obstacle_detection_is_required():
    tracker = tracker_after_approach()
    tracker.obstacle_detected = False
    for _ in range(3):
        assert not update_stopped(tracker, detected=False)


def test_previous_unsafe_clearance_cannot_be_hidden_by_later_stop():
    tracker = tracker_after_approach()
    assert not update_stopped(tracker, clearance_m=1)
    for _ in range(3):
        assert not update_stopped(tracker, clearance_m=3)


def test_nonfinite_measurements_rejected():
    with pytest.raises(ValueError, match="finite"):
        update_stopped(tracker_after_approach(), speed_kmh=math.nan)


@pytest.fixture
def stopping_scene(monkeypatch):
    lane = SimpleNamespace(length=100.0, width=3.5, local_coordinates=lambda position: position)
    blocker = SimpleNamespace(
        id="stationary-blocker",
        position=np.array([30.0, 0.0]),
        LENGTH=4.0,
        speed_km_h=0.0,
        body=SimpleNamespace(setMass=Mock()),
        set_static=Mock(),
    )
    ego = SimpleNamespace(
        position=np.array([5.0, 0.0]),
        lane=lane,
        lane_index=(">>", ">>>", 0),
        LENGTH=4.0,
        speed_km_h=0.0,
        lidar=SimpleNamespace(get_surrounding_objects=lambda vehicle: [blocker]),
    )
    env = SimpleNamespace(
        agent=ego,
        episode_step=0,
        close=Mock(),
        reset=Mock(),
        engine=SimpleNamespace(spawn_object=Mock(return_value=blocker), clear_objects=Mock()),
        crash=False,
        off_road=False,
        keep_moving=False,
        move_obstacle=False,
    )

    def advance(action):
        env.episode_step += 1
        ego.position[0] += 1
        ego.speed_km_h = 5.0 if env.keep_moving or env.episode_step == 1 else 0.4
        if env.move_obstacle:
            blocker.position[0] += 0.1
        return (
            {},
            0,
            False,
            False,
            {
                "steering": action[0],
                "acceleration": action[1],
                "crash": env.crash,
                "out_of_road": env.off_road,
            },
        )

    env.step = Mock(side_effect=advance)
    expert = SimpleNamespace(act=Mock(return_value=[0.0, -0.1]), destroy=Mock())
    factory = Mock(return_value=env)
    definitions = {
        "metadrive": {"MetaDriveEnv": factory},
        "metadrive.component.vehicle.vehicle_type": {"TrafficDefaultVehicle": object},
        "metadrive.constants": {"DEFAULT_AGENT": "default_agent"},
        "metadrive.policy.idm_policy": {"IDMPolicy": lambda vehicle, random_seed: expert},
    }
    for name, attributes in definitions.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(obstacle_stop, "verify_installation", lambda: "verified-test-revision")
    monkeypatch.setattr(obstacle_stop, "environment_config", lambda config: {})
    monkeypatch.setattr(
        obstacle_stop, "capture_image", lambda *args: np.zeros((90, 160, 3), dtype=np.uint8)
    )
    return env, expert, blocker, factory


def test_reference_run_passes_and_cleans_up(stopping_scene, tmp_path):
    env, expert, blocker, factory = stopping_scene
    output = tmp_path / "run"
    report = obstacle_stop.run(output, criteria=StopCriteria(max_steps=6, hold_steps=2))
    assert report["status"] == "passed"
    assert report["steps"] == 3
    assert report["held_stop_sim_seconds"] == pytest.approx(0.2)
    assert expert.act.call_count == env.step.call_count == 3
    assert factory.call_args.args[0]["random_spawn_lane_index"] is False
    assert factory.call_args.args[0]["agent_configs"]["default_agent"]["spawn_lane_index"] == (
        ">>",
        ">>>",
        0,
    )
    blocker.body.setMass.assert_called_once_with(0.0)
    blocker.set_static.assert_called_once_with(True)
    env.engine.clear_objects.assert_called_once_with([blocker.id], force_destroy=True)
    env.close.assert_called_once()
    expert.destroy.assert_called_once()
    rows = [json.loads(line) for line in (output / "trajectory.jsonl").read_text().splitlines()]
    assert len(rows) == 3
    assert all(row["obstacle_displacement_m"] == 0 for row in rows)
    assert (output / "rgb-stopped.png").is_file()
    assert json.loads((output / "report.json").read_text())["status"] == "passed"


@pytest.mark.parametrize(
    ("flag", "outcome"),
    [("crash", "collision"), ("off_road", "out_of_road"), ("keep_moving", "timeout")],
)
def test_failed_scenario_never_reports_success(stopping_scene, tmp_path, flag, outcome):
    env, expert, blocker, _ = stopping_scene
    setattr(env, flag, True)
    output = tmp_path / "run"
    report = obstacle_stop.run(output, criteria=StopCriteria(max_steps=6, hold_steps=2))
    assert report["status"] == "failed"
    assert report["outcome"] == outcome
    assert not (output / "rgb-stopped.png").exists()
    env.engine.clear_objects.assert_called_once_with([blocker.id], force_destroy=True)
    env.close.assert_called_once()
    expert.destroy.assert_called_once()


def test_moving_obstacle_is_explicit_error_with_failed_report(stopping_scene, tmp_path):
    env, expert, blocker, _ = stopping_scene
    env.move_obstacle = True
    output = tmp_path / "run"
    with pytest.raises(RuntimeError, match="Obstacle moved"):
        obstacle_stop.run(output, criteria=StopCriteria(max_steps=6, hold_steps=2))
    report = json.loads((output / "report.json").read_text())
    assert report["status"] == "failed"
    assert "Obstacle moved" in report["error"]
    env.engine.clear_objects.assert_called_once_with([blocker.id], force_destroy=True)
    env.close.assert_called_once()
    expert.destroy.assert_called_once()


def test_short_lane_rejected_before_spawning(stopping_scene, tmp_path):
    env, _, _, _ = stopping_scene
    env.agent.lane.length = 20
    with pytest.raises(RuntimeError, match="too short"):
        obstacle_stop.run(tmp_path / "run")
    env.engine.spawn_object.assert_not_called()
    env.close.assert_called_once()


def test_interrupt_marks_failure_and_cleans_up(stopping_scene, tmp_path):
    env, expert, blocker, _ = stopping_scene
    env.step.side_effect = KeyboardInterrupt()
    output = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        obstacle_stop.run(output)
    assert json.loads((output / "report.json").read_text())["status"] == "failed"
    env.engine.clear_objects.assert_called_once_with([blocker.id], force_destroy=True)
    env.close.assert_called_once()
    expert.destroy.assert_called_once()


def test_cli_returns_failure_for_unsuccessful_stop(monkeypatch, tmp_path, caplog):
    monkeypatch.setattr(
        obstacle_stop, "run", lambda *args, **kwargs: {"status": "failed", "outcome": "timeout"}
    )
    assert obstacle_stop.main(["--output", str(tmp_path / "run")]) == 1
    assert "timeout" in caplog.text
