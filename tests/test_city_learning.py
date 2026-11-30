"""City learned-control checks: both outputs are checkpoint predictions, never expert actions."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from neurodrive.models.city_policy import CITY_PREPROCESSING, CityCNN, CityPolicy, city_preprocess  # noqa: E402
from neurodrive.models.train_city import CitySamples  # noqa: E402


def test_city_learned_speed_is_tracked_without_expert_controls(tmp_path):
    from neurodrive.models.city_policy import CITY_SPEED_PREPROCESSING

    model = CityCNN().eval()
    for parameter in model.parameters():
        parameter.data.zero_()
    model.branches[1][-1].bias.data[:] = torch.tensor([0.8, 0.5])
    path = tmp_path / "target-speed.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": CITY_SPEED_PREPROCESSING,
            "control_mode": "target-speed",
        },
        path,
    )
    policy = CityPolicy(path)
    action = policy(np.zeros((90, 160, 3), dtype=np.uint8), 12, "left")
    assert policy.last_target_speed == pytest.approx(9.0)
    assert action == pytest.approx([0.2, -0.6])


def test_city_cnn_routes_commands_to_separate_learned_control_heads():
    model = CityCNN().eval()
    for i, branch in enumerate(model.branches):
        for parameter in branch.parameters():
            parameter.data.zero_()
        branch[-1].bias.data[:] = torch.tensor([float(i), -0.1 * i])
    with torch.inference_mode():
        actions = model(torch.zeros(3, 3, 64, 128), torch.zeros(3), torch.tensor([0, 1, 2]))
    assert torch.allclose(actions, torch.tensor([[0.0, 0.0], [1.0, -0.1], [2.0, -0.2]]))


def test_city_policy_reloads_both_controls_and_preserves_braking(tmp_path):
    model = CityCNN().eval()
    for parameter in model.parameters():
        parameter.data.zero_()
    model.branches[1][-1].bias.data[:] = torch.tensor([0.8, -0.6])
    path = tmp_path / "city.pt"
    torch.save({"state_dict": model.state_dict(), "preprocessing": CITY_PREPROCESSING}, path)
    policy = CityPolicy(path)
    action = policy(np.zeros((90, 160, 3), dtype=np.uint8), 18, "left")
    assert action == pytest.approx([0.2, -0.6])


def test_city_policy_rejects_changed_preprocessing(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"state_dict": CityCNN().state_dict(), "preprocessing": {}}, path)
    with pytest.raises(ValueError, match="preprocessing"):
        CityPolicy(path)


def test_city_augmentation_flips_turn_and_steering_but_not_braking():
    data = {
        "images": np.zeros((1, 3, 64, 128), dtype=np.float32),
        "actions": np.array([[0.2, -0.5]], dtype=np.float32),
        "commands": np.array([1]),
        "speeds": np.array([18.0], dtype=np.float32),
    }
    torch.manual_seed(0)
    _, speed, command, action = CitySamples(data, True)[0]
    assert command == 2 and speed == 18
    assert action.tolist() == pytest.approx([-0.8, -0.5])


def test_city_preprocessing_does_not_accept_world_state():
    image = np.zeros((90, 160, 3), dtype=np.uint8)
    assert city_preprocess(image).shape == (3, 64, 128)
    with pytest.raises(ValueError):
        city_preprocess(np.zeros((89, 160, 3), dtype=np.uint8))


def test_failed_learner_prefix_excludes_terminal_region_and_preserves_expert_labels(
    tmp_path, monkeypatch
):
    import hashlib
    import json

    from neurodrive.models.train_city import load_corpus

    monkeypatch.chdir(tmp_path)
    base = tmp_path / "episodes"
    base.mkdir()
    for name, mode, outcome, frames in [
        ("train-recovery", "expert_annotated_learner", "crash", 130),
        ("train-failed-teacher", "expert_demonstration", "crash", 130),
        ("validation-empty", "expert_demonstration", "arrived", 2),
    ]:
        folder = base / name
        folder.mkdir()
        actions = np.tile([0.2, 0.1], (frames, 1)).astype(np.float32)
        actions[-40:, 0] = 0.9
        np.savez(
            folder / "frames.npz",
            images=np.zeros((frames, 90, 160, 3), dtype=np.uint8),
            actions=actions,
            speeds=np.ones(frames),
            commands=np.full(frames, "left"),
        )
        rows = [{"learner_action": [-0.3, 0.8], "expert_action": a.tolist()} for a in actions]
        (folder / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        (folder / "episode.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "training_mode": mode,
                    "outcome": outcome,
                    "frames": frames,
                    "data_sha256": hashlib.sha256((folder / "frames.npz").read_bytes()).hexdigest(),
                }
            )
        )
    data, manifests = load_corpus(base)
    assert len(data["train"]["images"]) == 90
    assert np.allclose(data["train"]["actions"][:, 0], 0.2)
    assert np.allclose(data["train"]["recovery_error"], 0.5)
    recovery = next(m for m in manifests if m["episode"].endswith("train-recovery"))
    assert recovery["manifest"]["outcome"] == "crash"
    assert recovery["failed_learner_prefix_only"] and recovery["excluded_terminal_decisions"] == 40
    teacher = next(m for m in manifests if m["episode"].endswith("train-failed-teacher"))
    assert teacher["split"] == "diagnostic_excluded"
    with_teacher, _ = load_corpus(base, teacher_prefixes=True)
    assert len(with_teacher["train"]["images"]) == 180


def test_temporal_samples_use_only_past_frames_and_do_not_cross_episode_boundaries():
    data = {
        "images": np.stack([np.full((3, 64, 128), i, dtype=np.float32) for i in range(6)]),
        "actions": np.zeros((6, 2), dtype=np.float32),
        "speeds": np.zeros(6),
        "commands": np.zeros(6, dtype=np.int64),
        "episode": np.array([0, 0, 0, 1, 1, 1]),
    }
    samples = CitySamples(data, False, temporal=True)
    assert samples[3][0][:, 0, 0].tolist() == [3] * 9
    assert samples[5][0][:, 0, 0].tolist() == [3] * 6 + [5] * 3


def test_temporal_policy_matches_training_frame_offsets(tmp_path):
    from neurodrive.models.city_policy import CITY_TEMPORAL_PREPROCESSING, TemporalCityCNN

    model = TemporalCityCNN()
    path = tmp_path / "temporal.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": CITY_TEMPORAL_PREPROCESSING,
            "control_mode": "target-speed",
        },
        path,
    )
    policy = CityPolicy(path)
    seen = []
    hook = policy.model.vision[0].register_forward_pre_hook(
        lambda module, args: seen.append(args[0].clone())
    )
    for value in [0, 20, 40, 60, 80]:
        policy(np.full((90, 160, 3), value, dtype=np.uint8), 10, "forward")
    hook.remove()
    assert seen[0].shape == (1, 9, 64, 128)
    assert seen[-1][0, :, 0, 0].tolist() == pytest.approx(
        [-0.5] * 3 + [40 / 255 - 0.5] * 3 + [80 / 255 - 0.5] * 3
    )


def test_temporal_masked_branch_selection_matches_indexed_outputs_and_gradients():
    from neurodrive.models.city_policy import TemporalCityCNN

    indexed = CityCNN(channels=9)
    masked = TemporalCityCNN()
    masked.load_state_dict(indexed.state_dict())
    images = torch.randn(3, 9, 64, 128)
    speeds = torch.tensor([0.0, 10.0, 18.0])
    commands = torch.tensor([0, 1, 2])
    expected = indexed(images, speeds, commands)
    actual = masked(images, speeds, commands)
    assert torch.allclose(actual, expected, atol=1e-7, rtol=1e-6)
    expected.square().mean().backward()
    actual.square().mean().backward()
    for a, b in zip(masked.parameters(), indexed.parameters(), strict=True):
        assert torch.allclose(a.grad, b.grad, atol=1e-7, rtol=1e-5)


def test_reserved_layouts_and_traffic_cannot_enter_training():
    from neurodrive.models.train_city import verify_holdout

    plan = {"reserved_final": [{"map": "XST", "map_seed": 61, "traffic_seed": 2051}]}

    def episode(seed, traffic):
        return [
            {
                "episode": "training",
                "manifest": {"config": {"map": "XST", "seed": seed}, "traffic_seed": traffic},
            }
        ]

    verify_holdout(episode(31, 1051), plan)
    with pytest.raises(ValueError, match="leaked"):
        verify_holdout(episode(61, 1051), plan)
    with pytest.raises(ValueError, match="leaked"):
        verify_holdout(episode(31, 2051), plan)


def test_training_collision_teacher_distinguishes_adjacent_lanes_and_crossing_footprints():
    from neurodrive.data.city_teacher import rectangles_overlap

    assert not rectangles_overlap([0, 0], 0, 4.5, 1.8, [0, 3.5], 0, 4.5, 1.8)
    assert rectangles_overlap([0, 0], 0, 4.5, 1.8, [1, 1], np.pi / 2, 4.5, 1.8)
    assert not rectangles_overlap([0, 0], 0, 4.5, 1.8, [10, 10], np.pi / 2, 4.5, 1.8)


def test_explicit_training_yield_labels_override_idm_acceleration_without_future_inputs():
    from neurodrive.models.train_city import target_speed_labels

    rows = [
        {"expert_raw": [0, 1]},
        {"expert_raw": [0, 0]},
        {"expert_raw": [0, 1], "target_speed_label_kmh": 0},
    ]
    assert target_speed_labels(np.array([0, 9, 0]), rows).tolist() == pytest.approx([1, 0.5, 0])
    assert target_speed_labels(np.array([0]), rows[:1], 14).tolist() == pytest.approx([14 / 18])
    with pytest.raises(ValueError, match="Invalid training"):
        target_speed_labels(np.array([0]), [{"expert_raw": [0, 1], "target_speed_label_kmh": 25}])


def test_stop_margin_encodes_only_zero_speed_targets_and_keeps_original_labels():
    data = {
        "images": np.zeros((2, 3, 64, 128), np.float32),
        "actions": np.array([[0.2, 0], [0.1, 1]], np.float32),
        "commands": np.zeros(2, dtype=np.int64),
        "speeds": np.zeros(2),
    }
    samples = CitySamples(data, False, stop_margin=0.1)
    assert samples[0][3].tolist() == pytest.approx([0.8, -0.1])
    assert samples[1][3].tolist() == pytest.approx([0.4, 1])
    assert data["actions"][0, 1] == 0


def test_speed_validation_uses_the_same_zero_clamp_as_runtime():
    from neurodrive.models.train_city import evaluate

    model = CityCNN()
    for p in model.parameters():
        p.data.zero_()
    for branch in model.branches:
        branch[-1].bias.data[1] = -0.1
    data = {
        "images": np.zeros((2, 3, 64, 128), np.float32),
        "actions": np.zeros((2, 2), np.float32),
        "commands": np.array([0, 1]),
        "speeds": np.zeros(2),
        "episode": np.zeros(2, dtype=np.int64),
    }
    metrics = evaluate(model, data, target_speed=True)
    assert metrics["longitudinal_mae"] == 0
    assert metrics["stopped_target_mae"] == 0 and metrics["stopped_target_frames"] == 2
