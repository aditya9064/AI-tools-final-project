import copy
import json
import queue
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from neurodrive.simulator import demo
from neurodrive.simulator.client import SimulatorError


@pytest.mark.parametrize(
    "values",
    [
        {"width": 0},
        {"height": -1},
        {"width": True},
        {"steps": 1.5},
        {"steps": 0},
        {"spawn_index": -1},
        {"fixed_delta_seconds": 0.11},
        {"fixed_delta_seconds": float("nan")},
        {"sensor_timeout": float("inf")},
        {"sensor_timeout": 0},
        {"throttle": -0.1},
        {"throttle": 1.1},
        {"steer": 2},
        {"fov": 180},
        {"vehicle_blueprint": "walker.pedestrian.0001"},
    ],
)
def test_invalid_demo_configuration(values):
    with pytest.raises(ValueError):
        demo.DemoConfig(**values)


@pytest.mark.parametrize("contents", ['{"unknown": 2}', "[]", '{"throttle": "bad"}', "{"])
def test_bad_json_configuration(tmp_path, contents):
    path = tmp_path / "config.json"
    path.write_text(contents)
    with pytest.raises(ValueError):
        demo.DemoConfig.from_json(path)


def test_repository_config_is_valid():
    config = demo.DemoConfig.from_json(Path(__file__).parents[1] / "config/simulator.json")
    assert config == demo.DemoConfig()


def test_wait_for_exact_frame_discards_stale():
    images = queue.Queue()
    images.put(SimpleNamespace(frame=4))
    expected = SimpleNamespace(frame=5)
    images.put(expected)
    assert demo.wait_for_frame(images, 5, 0.01) is expected


def test_future_frame_fails():
    images = queue.Queue()
    images.put(SimpleNamespace(frame=6))
    with pytest.raises(SimulatorError, match="future frame"):
        demo.wait_for_frame(images, 5, 0.01)


def test_camera_timeout_is_explicit():
    with pytest.raises(SimulatorError, match="Timed out"):
        demo.wait_for_frame(queue.Queue(), 5, 0.001)


class FakeWorld:
    def __init__(self):
        self.settings = SimpleNamespace(
            synchronous_mode=False,
            fixed_delta_seconds=None,
            substepping=False,
            max_substep_delta_time=0.02,
            max_substeps=2,
            no_rendering_mode=False,
        )
        self.original = copy.copy(self.settings)
        self.applied = []
        self.frame = 0
        self.callback = None
        self.controls = []
        self.failure = None
        self.bad_buffer = False
        self.bad_timestamp = False
        self.bad_dimensions = False
        self.no_save = False
        self.control = None
        self.vehicle = Mock(id=100)
        self.vehicle.destroy.return_value = True
        self.vehicle.apply_control.side_effect = self.controls.append
        self.vehicle.get_velocity.return_value = SimpleNamespace(x=1.0, y=0.0, z=0.0)
        self.vehicle.get_transform.return_value = SimpleNamespace(
            location=SimpleNamespace(x=0.0, y=1.0, z=2.0),
            rotation=SimpleNamespace(pitch=0.0, yaw=90.0, roll=0.0),
        )
        self.camera = Mock(id=101)
        self.camera.destroy.return_value = True
        self.camera.listen.side_effect = self.listen
        self.blueprints = Mock()
        self.map = SimpleNamespace(name="TownTest", get_spawn_points=lambda: ["spawn"])
        self.try_spawn_actor = Mock(return_value=self.vehicle)
        self.spawn_actor = Mock(return_value=self.camera)

    def get_settings(self):
        return copy.copy(self.settings)

    def apply_settings(self, settings):
        self.applied.append(copy.copy(settings))
        self.settings = copy.copy(settings)

    def get_blueprint_library(self):
        return self.blueprints

    def get_map(self):
        return self.map

    def get_weather(self):
        return "ClearNoon"

    def listen(self, callback):
        self.callback = callback

    def tick(self, timeout):
        if self.failure:
            raise self.failure
        self.frame += 1
        image = SimpleNamespace(
            frame=self.frame,
            timestamp=self.frame * 0.1 + (0.01 if self.bad_timestamp else 0),
            width=1 if self.bad_dimensions else 160,
            height=90,
            raw_data=b"" if self.bad_buffer else bytes(160 * 90 * 4),
            save_to_disk=lambda filename: (
                None if self.no_save else Path(filename).write_bytes(b"png")
            ),
        )
        self.callback(image)
        return self.frame

    def get_snapshot(self):
        return SimpleNamespace(
            frame=self.frame, timestamp=SimpleNamespace(elapsed_seconds=self.frame * 0.1)
        )


@pytest.fixture
def world(monkeypatch):
    world = FakeWorld()
    api = SimpleNamespace(
        VehicleControl=lambda **kwargs: SimpleNamespace(**kwargs),
        Transform=lambda location: location,
        Location=lambda **kwargs: SimpleNamespace(**kwargs),
    )
    monkeypatch.setattr(demo, "load_carla", lambda: api)
    return world


def assert_cleaned_up(world):
    world.camera.stop.assert_called_once()
    world.camera.destroy.assert_called_once()
    world.vehicle.destroy.assert_called_once()
    assert world.controls[-1].brake == 1
    assert vars(world.settings) == vars(world.original)


def test_demo_records_exact_frames_and_scripted_controls(world, tmp_path):
    output = tmp_path / "run"
    summary = demo.run_demo(world, demo.DemoConfig(steps=2), output, exclusive_server=True)
    assert summary["frames"] == 12
    assert summary["status"] == "completed"
    records = [json.loads(line) for line in (output / "frames.jsonl").read_text().splitlines()]
    assert [row["frame"] for row in records] == list(range(1, 13))
    assert [row["phase"] for row in records] == ["brake"] * 5 + ["drive"] * 2 + ["brake"] * 5
    for row, control in zip(records, world.controls, strict=False):
        assert row["throttle"] == control.throttle
        assert row["steer"] == control.steer
        assert row["brake"] == control.brake
        assert row["speed_kmh"] == pytest.approx(3.6)
        assert row["timestamp"] == pytest.approx(row["frame"] * 0.1)
        assert (output / row["image"]).is_file()
    metadata = json.loads((output / "metadata.json").read_text())
    assert metadata["mode"] == "scripted_control_smoke_test_not_training_data"
    assert json.loads((output / "summary.json").read_text()) == summary
    settings = world.applied[0]
    assert settings.synchronous_mode
    assert settings.fixed_delta_seconds <= settings.max_substep_delta_time * settings.max_substeps
    world.vehicle.set_autopilot.assert_not_called()
    assert_cleaned_up(world)


@pytest.mark.parametrize("failure", [RuntimeError("tick failed"), KeyboardInterrupt()])
def test_runtime_failure_and_interrupt_restore_settings(world, tmp_path, failure):
    world.failure = failure
    output = tmp_path / "run"
    with pytest.raises(type(failure)):
        demo.run_demo(world, demo.DemoConfig(), output, exclusive_server=True)
    assert_cleaned_up(world)
    assert not (output / "summary.json").exists()


@pytest.mark.parametrize(
    ("flag", "message"),
    [
        ("bad_buffer", "BGRA"),
        ("bad_dimensions", "dimensions"),
        ("bad_timestamp", "timestamps"),
        ("no_save", "not saved"),
    ],
)
def test_sensor_data_failures_are_not_success(world, tmp_path, flag, message):
    setattr(world, flag, True)
    output = tmp_path / "run"
    with pytest.raises(SimulatorError, match=message):
        demo.run_demo(world, demo.DemoConfig(), output, exclusive_server=True)
    assert_cleaned_up(world)
    assert not (output / "summary.json").exists()


def test_cleanup_failure_prevents_success(world, tmp_path):
    world.camera.destroy.return_value = False
    output = tmp_path / "run"
    with pytest.raises(SimulatorError, match="destroy"):
        demo.run_demo(world, demo.DemoConfig(), output, exclusive_server=True)
    assert_cleaned_up(world)
    assert not (output / "summary.json").exists()


def test_existing_output_is_never_overwritten(world, tmp_path):
    with pytest.raises(FileExistsError):
        demo.run_demo(world, demo.DemoConfig(), tmp_path, exclusive_server=True)
    assert world.applied == []
    world.try_spawn_actor.assert_not_called()


@pytest.mark.parametrize("flag", ["synchronous_mode", "no_rendering_mode"])
def test_incompatible_world_is_not_modified(world, tmp_path, flag):
    setattr(world.settings, flag, True)
    with pytest.raises(SimulatorError):
        demo.run_demo(world, demo.DemoConfig(), tmp_path / "run", exclusive_server=True)
    assert world.applied == []
    world.try_spawn_actor.assert_not_called()


def test_exclusive_server_acknowledgment_required(world, tmp_path):
    with pytest.raises(SimulatorError, match="dedicated"):
        demo.run_demo(world, demo.DemoConfig(), tmp_path / "run", exclusive_server=False)
    assert world.applied == []


@pytest.mark.parametrize("spawn_index", [0, 1])
def test_spawn_failures_restore_settings(world, tmp_path, spawn_index):
    world.try_spawn_actor.return_value = None
    with pytest.raises(SimulatorError, match="spawn"):
        demo.run_demo(
            world, demo.DemoConfig(spawn_index=spawn_index), tmp_path / "run", exclusive_server=True
        )
    assert vars(world.settings) == vars(world.original)
    world.vehicle.destroy.assert_not_called()


def test_camera_spawn_failure_destroys_vehicle(world, tmp_path):
    world.spawn_actor.side_effect = RuntimeError("sensor spawn failed")
    with pytest.raises(RuntimeError, match="sensor spawn failed"):
        demo.run_demo(world, demo.DemoConfig(), tmp_path / "run", exclusive_server=True)
    world.vehicle.destroy.assert_called_once()
    assert world.controls[-1].brake == 1
    assert vars(world.settings) == vars(world.original)
