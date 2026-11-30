import copy
import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from neurodrive.data import collector, validation
from neurodrive.data.preprocessing import metadrive_camera_to_rgb
from neurodrive.simulator import metadrive_support


@pytest.mark.parametrize(
    "values",
    [
        {"map": ""},
        {"map": "X"},
        {"seed": -1},
        {"frames": 1},
        {"frames": True},
        {"warmup_steps": -1},
        {"width": 0},
        {"height": 0},
        {"target_speed_kmh": float("nan")},
        {"target_speed_kmh": 0},
        {"target_speed_kmh": 31},
    ],
)
def test_invalid_collection_config(values):
    with pytest.raises(ValueError):
        collector.CollectionConfig(**values)


def test_selected_action_clamps_and_calls_expert_once():
    expert = SimpleNamespace(act=Mock(return_value=[2.0, -3.0]))
    action, raw = collector.selected_action(expert)
    assert action == [1.0, -1.0]
    assert raw == [2.0, -3.0]
    expert.act.assert_called_once()


@pytest.mark.parametrize("action", [[float("nan"), 0], [float("inf"), 0], [0], [0, 0, 0]])
def test_invalid_expert_action_is_not_applied(action):
    with pytest.raises(RuntimeError, match="invalid"):
        collector.selected_action(SimpleNamespace(act=lambda: action))


def make_episode(path, count=3):
    path.mkdir()
    (path / "images").mkdir()
    manifest = {
        "schema_version": 1,
        "status": "complete",
        "mode": "expert_behavioral_cloning",
        "camera_native_color_space": "BGR",
        "color_space": "RGB",
        "episode_id": "episode",
        "route_id": "route",
        "frames": count,
        "width": 4,
        "height": 3,
        "first_observation_step": 5,
        "decision_dt_s": 0.1,
        "visual_navigation_overlays": False,
        "label_timing": "observation_before_selected_action",
        "outcome": "frame_limit",
    }
    rows = []
    for index in range(count):
        image = np.full((3, 4, 3), 30 + index, dtype=np.uint8)
        image[0, 0] = 200
        filename = path / f"images/{index:06d}.png"
        Image.fromarray(image).save(filename)
        rows.append(
            {
                "episode_id": "episode",
                "route_id": "route",
                "observation_step": 5 + index,
                "next_step": 6 + index,
                "sim_time_s": (5 + index) * 0.1,
                "image": f"images/{index:06d}.png",
                "image_sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
                "speed_kmh": 20.0,
                "position": [index * 1.0, 0.0],
                "heading_rad": 0.0,
                "navigation_command": "forward",
                "steer": 0.1 * index,
                "throttle_brake": 0.2,
                "expert_raw_steer": 0.1 * index,
                "expert_raw_throttle_brake": 0.2,
                "applied_steer": 0.1 * index,
                "applied_throttle_brake": 0.2,
                "next_route_completion": 0.1,
                "next_terminated": False,
                "next_truncated": False,
                "next_crash": False,
                "next_out_of_road": False,
                "next_arrived": False,
            }
        )
    save_episode(path, manifest, rows)
    return manifest, rows


def save_episode(path, manifest, rows):
    (path / "episode.json").write_text(json.dumps(manifest))
    (path / "samples.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_episode_validates_images_and_summarizes_steering(tmp_path):
    path = tmp_path / "episode"
    make_episode(path)
    report = validation.validate_episode(path)
    assert report["status"] == "valid"
    assert report["frames"] == 3
    assert report["unique_images"] == 3
    assert report["turning_frames_abs_steer_ge_0_05"] == 2
    assert report["steering_mean"] == pytest.approx(0.1)
    assert report["observed_path_distance_m"] == pytest.approx(2.0)
    assert report["positive_steering_frames_ge_0_05"] == 2
    assert report["negative_steering_frames_le_minus_0_05"] == 0
    assert report["crash_transitions"] == report["off_road_transitions"] == 0
    assert report["failed_expert_episode"] is False


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("episode_id", "another"),
        ("route_id", "another"),
        ("observation_step", 8),
        ("observation_step", True),
        ("next_step", 9),
        ("sim_time_s", 0.6),
        ("image", "../other.png"),
        ("steer", 2),
        ("steer", float("nan")),
        ("applied_steer", 0.5),
        ("speed_kmh", -1),
        ("speed_kmh", True),
        ("expert_raw_steer", float("inf")),
        ("navigation_command", "unknown"),
        ("navigation_command", []),
        ("expert_raw_steer", 0.7),
        ("position", [1]),
        ("next_terminated", 1),
        ("next_route_completion", 1.5),
        ("image_sha256", "wrong"),
    ],
)
def test_invalid_sample_rejected(tmp_path, field, value):
    path = tmp_path / "episode"
    manifest, rows = make_episode(path)
    rows[0][field] = value
    save_episode(path, manifest, rows)
    with pytest.raises(ValueError):
        validation.validate_episode(path)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "failed"),
        ("mode", "scripted_control_smoke_test"),
        ("frames", 4),
        ("frames", True),
        ("width", 0),
        ("first_observation_step", -1),
        ("visual_navigation_overlays", True),
        ("label_timing", "after_action"),
        ("decision_dt_s", float("nan")),
        ("outcome", "arrived"),
        ("outcome", {}),
        ("schema_version", True),
    ],
)
def test_invalid_manifest_rejected(tmp_path, field, value):
    path = tmp_path / "episode"
    manifest, rows = make_episode(path)
    manifest[field] = value
    save_episode(path, manifest, rows)
    with pytest.raises(ValueError):
        validation.validate_episode(path)


def test_corrupt_image_hash_rejected(tmp_path):
    path = tmp_path / "episode"
    make_episode(path)
    (path / "images/000000.png").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        validation.validate_episode(path)


def test_missing_image_is_explicit(tmp_path):
    path = tmp_path / "episode"
    make_episode(path)
    (path / "images/000000.png").unlink()
    with pytest.raises(FileNotFoundError):
        validation.validate_episode(path)


def test_episode_cannot_continue_after_termination(tmp_path):
    path = tmp_path / "episode"
    manifest, rows = make_episode(path)
    rows[0]["next_terminated"] = True
    save_episode(path, manifest, rows)
    with pytest.raises(ValueError, match="continues"):
        validation.validate_episode(path)


def test_failed_expert_episode_is_retained_and_flagged(tmp_path):
    path = tmp_path / "episode"
    manifest, rows = make_episode(path)
    manifest["outcome"] = "out_of_road"
    rows[-1].update(next_terminated=True, next_out_of_road=True)
    save_episode(path, manifest, rows)
    assert validation.validate_episode(path)["failed_expert_episode"] is True


def test_identical_camera_images_rejected(tmp_path):
    path = tmp_path / "episode"
    manifest, rows = make_episode(path)
    contents = (path / "images/000000.png").read_bytes()
    for index, row in enumerate(rows):
        (path / f"images/{index:06d}.png").write_bytes(contents)
        row["image_sha256"] = hashlib.sha256(contents).hexdigest()
    save_episode(path, manifest, rows)
    with pytest.raises(ValueError, match="never changed"):
        validation.validate_episode(path)


@pytest.fixture
def fake_simulator(monkeypatch):
    class FakeEnv:
        def __init__(self):
            self.episode_step = 0
            self.agent = SimpleNamespace(
                position=np.array([0.0, 0.0]),
                speed_km_h=0.0,
                heading_theta=0.0,
                lane_index=("start", "end", 0),
                navigation=SimpleNamespace(checkpoints=["start", "end"]),
            )
            self.sensor = SimpleNamespace(
                cam=SimpleNamespace(getPos=lambda: [0, 1, 2], getHpr=lambda: [0, 0, 0]),
                perceive=self.perceive,
            )
            self.engine = SimpleNamespace(
                graphicsEngine=SimpleNamespace(renderFrame=Mock()),
                get_sensor=lambda name: self.sensor,
            )
            self.current_map = SimpleNamespace(
                get_meta_data=lambda: {"block_sequence": [{"length": 50}]}
            )
            self.close = Mock()
            self.step = Mock(side_effect=self.advance)
            self.config = None

        def reset(self, seed):
            return {}, self.info([0, 0])

        def info(self, action):
            return {
                "navigation_command": "forward",
                "steering": action[0],
                "acceleration": action[1],
                "crash": False,
                "out_of_road": False,
                "arrive_dest": False,
                "route_completion": 0.1,
            }

        def advance(self, action):
            self.episode_step += 1
            self.agent.position[0] += 1
            self.agent.speed_km_h = self.episode_step
            return {}, 0, False, False, self.info(action)

        def perceive(self, to_float):
            assert to_float is False
            pixels = np.full((90, 160, 3), 20 + self.episode_step, dtype=np.uint8)
            pixels[0, 0] = 200
            return pixels

    env = FakeEnv()
    expert = SimpleNamespace(act=Mock(return_value=[0.1, 0.3]), destroy=Mock(), target_speed=None)

    def factory(config):
        env.config = copy.deepcopy(config)
        return env

    definitions = {
        "metadrive": {"MetaDriveEnv": factory},
        "metadrive.component.sensors.rgb_camera": {"RGBCamera": type("RGBCamera", (), {})},
        "metadrive.policy.env_input_policy": {"EnvInputPolicy": type("EnvInputPolicy", (), {})},
        "metadrive.policy.idm_policy": {"IDMPolicy": lambda agent, random_seed: expert},
    }
    for name, attributes in definitions.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(collector, "verify_installation", lambda: metadrive_support.SOURCE_REVISION)
    return env, expert


def test_collector_pairs_pre_action_image_and_speed_with_next_applied_action(
    fake_simulator, tmp_path
):
    env, expert = fake_simulator
    path = tmp_path / "episode"
    report = collector.collect(path, collector.CollectionConfig(frames=3))
    assert report["status"] == "valid"
    rows = [json.loads(line) for line in (path / "samples.jsonl").read_text().splitlines()]
    assert [row["observation_step"] for row in rows] == [5, 6, 7]
    assert [row["speed_kmh"] for row in rows] == [5, 6, 7]
    assert [row["next_step"] for row in rows] == [6, 7, 8]
    for row in rows:
        with Image.open(path / row["image"]) as image:
            assert image.getpixel((1, 1))[0] == 20 + row["observation_step"]
        assert row["steer"] == row["applied_steer"] == 0.1
    assert expert.act.call_count == 8  # Five warmup steps and three recorded actions.
    assert env.config["vehicle_config"]["show_navi_mark"] is False
    assert env.config["vehicle_config"]["show_line_to_navi_mark"] is False
    assert env.config["agent_policy"].__name__ == "EnvInputPolicy"
    env.close.assert_called_once()
    expert.destroy.assert_called_once()


def test_collection_failure_cleans_up_and_marks_manifest_failed(fake_simulator, tmp_path):
    env, expert = fake_simulator
    env.step.side_effect = RuntimeError("physics failed")
    path = tmp_path / "episode"
    with pytest.raises(RuntimeError, match="physics failed"):
        collector.collect(path, collector.CollectionConfig(frames=3))
    assert json.loads((path / "episode.json").read_text())["status"] == "failed"
    assert not (path / "quality.json").exists()
    env.close.assert_called_once()
    expert.destroy.assert_called_once()


def test_camera_render_must_not_advance_state(fake_simulator):
    env, _ = fake_simulator
    env.engine.graphicsEngine.renderFrame.side_effect = lambda: setattr(
        env, "episode_step", env.episode_step + 1
    )
    with pytest.raises(RuntimeError, match="advanced"):
        collector.capture_image(env, 160, 90)


def test_camera_color_order_is_rgb_not_native_bgr():
    image = np.array([[[10, 20, 30], [40, 50, 60]]], dtype=np.uint8)
    converted = metadrive_camera_to_rgb(image)
    assert converted.tolist() == [[[30, 20, 10], [60, 50, 40]]]
    assert converted.flags.c_contiguous
    assert image.tolist() == [[[10, 20, 30], [40, 50, 60]]]


@pytest.mark.parametrize(
    "image",
    [
        np.zeros((3, 4), dtype=np.uint8),
        np.zeros((3, 4, 4), dtype=np.uint8),
        np.zeros((3, 4, 3), dtype=np.int32),
        np.full((3, 4, 3), float("nan"), dtype=np.float32),
        np.full((3, 4, 3), 2.0, dtype=np.float32),
    ],
)
def test_invalid_camera_conversion_rejected(image):
    with pytest.raises(ValueError):
        metadrive_camera_to_rgb(image)


def test_old_color_format_recording_is_rejected(tmp_path):
    path = tmp_path / "episode"
    manifest, rows = make_episode(path)
    del manifest["color_space"]
    save_episode(path, manifest, rows)
    with pytest.raises(ValueError, match="BGR-to-RGB"):
        validation.validate_episode(path)


def test_existing_episode_is_not_overwritten(fake_simulator, tmp_path):
    env, _ = fake_simulator
    with pytest.raises(FileExistsError):
        collector.collect(tmp_path, collector.CollectionConfig(frames=3))
    env.close.assert_not_called()


@pytest.mark.parametrize(
    "source",
    [None, json.dumps({"vcs_info": {"commit_id": "old"}})],
)
def test_unverified_metadrive_source_rejected(monkeypatch, source):
    installation = SimpleNamespace(read_text=lambda name: source)
    monkeypatch.setattr(
        metadrive_support.importlib.metadata, "distribution", lambda name: installation
    )
    with pytest.raises(RuntimeError):
        metadrive_support.verify_installation()


def test_verified_metadrive_source_accepted(monkeypatch):
    source = json.dumps({"vcs_info": {"commit_id": metadrive_support.SOURCE_REVISION}})
    installation = SimpleNamespace(read_text=lambda name: source)
    monkeypatch.setattr(
        metadrive_support.importlib.metadata, "distribution", lambda name: installation
    )
    assert metadrive_support.verify_installation() == metadrive_support.SOURCE_REVISION


def test_validation_cli_rejects_corrupt_data(tmp_path, caplog):
    path = tmp_path / "episode"
    manifest, rows = make_episode(path)
    rows[0]["applied_steer"] = 0.9
    save_episode(path, manifest, rows)
    assert validation.main([str(path)]) == 1
    assert "Dataset validation failed" in caplog.text
