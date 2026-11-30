"""Independently verify residual training targets and all frozen source tensors."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from neurodrive.models.city_residual_left import (
    ResidualLeftManeuverVisionTrafficCNN,
    initialize_residual_left,
)
from neurodrive.models.train_city_context_retention import traffic_model_from_saved
from neurodrive.models.train_city_left_residual import SPEEDS, intervention_targets
from neurodrive.models.train_city_policy_distillation import source_predictions


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def audit_residual_training(root, protocol, camera_checkpoint):
    info = protocol["residual_left_training"]
    initial_path = root / protocol["initial_checkpoint"]
    assert digest(initial_path) == protocol["initial_checkpoint_sha256"]
    cache_protocol_path = root / info["feature_cache_protocol"]
    assert digest(cache_protocol_path) == info["feature_cache_protocol_sha256"]
    cache_protocol = read(cache_protocol_path)
    cache_path = cache_protocol_path.parent / "frozen-features.npz"
    assert digest(cache_path) == info["reused_feature_cache_sha256"]
    assert digest(cache_path) == cache_protocol["retention"]["feature_cache_sha256"]
    assert cache_protocol["initial_checkpoint_sha256"] == digest(initial_path)
    assert protocol["episodes"] == cache_protocol["episodes"]
    assert protocol["trainable_modules"] == ["left_gate"]
    assert protocol["all_original_maneuver_heads_frozen"] is True
    assert info["forecast_inputs_or_projection_at_runtime"] is False
    assert info["forecasts_used_for_training"] is False
    assert info["validation_not_used_for_gradient_updates"] is True
    targets_path = camera_checkpoint.parent / "gate-targets.npz"
    assert digest(targets_path) == info["gate_targets_sha256"]
    source = traffic_model_from_saved(
        torch.load(initial_path, map_location="cpu", weights_only=True)
    ).eval()
    saved = torch.load(camera_checkpoint, map_location="cpu", weights_only=True)
    actual = saved["state_dict"]
    for key, value in source.state_dict().items():
        assert torch.equal(value, actual[key]), f"Changed frozen original tensor: {key}"
    model = ResidualLeftManeuverVisionTrafficCNN().eval()
    initialize_residual_left(model, source)
    source_cache = np.load(cache_path, allow_pickle=False)
    targets = np.load(targets_path, allow_pickle=False)
    old_info = cache_protocol["left_categorical_training"]
    old_path = root / old_info["feature_cache_protocol"]
    assert digest(old_path) == old_info["feature_cache_protocol_sha256"]
    old_protocol = read(old_path)
    old_cache_path = old_path.parent / "frozen-features.npz"
    assert digest(old_cache_path) == old_info["reused_feature_cache_sha256"]
    old_cache = np.load(old_cache_path, allow_pickle=False)
    old_initial = torch.load(
        root / old_protocol["initial_checkpoint"], map_location="cpu", weights_only=True
    )["state_dict"]
    assert all(
        torch.equal(value, old_initial[key])
        for key, value in source.state_dict().items()
        if key.startswith(("vision.", "left_vision."))
    )
    counts, sample_sources = {}, {}
    with torch.inference_mode():
        for split in ("train", "validation"):
            features = torch.from_numpy(source_cache[split + "_features"].copy())
            commands = torch.from_numpy(source_cache[split + "_commands"].copy())
            old_count = len(old_cache[split + "_features"])
            assert np.array_equal(features[:old_count].numpy(), old_cache[split + "_features"])
            assert np.array_equal(commands[:old_count].numpy(), old_cache[split + "_commands"])
            previous = source_predictions(source, features, commands)
            torch.testing.assert_close(
                previous,
                torch.from_numpy(source_cache[split + "_previous"].copy()),
                atol=1e-6,
                rtol=1e-5,
            )
            assert torch.equal(previous, model.heads_from_features(features, commands))
            labels, samples = intervention_targets(protocol["episodes"], split)
            sample_sources.update(samples)
            assert np.array_equal(labels.numpy(), targets[split + "_labels"])
            source_left = source.branches[1](features)
            torch.testing.assert_close(
                source_left,
                torch.from_numpy(targets[split + "_source_left"].copy()),
                atol=1e-6,
                rtol=1e-5,
            )
            gate_features = model.gate_features(features, source_left)
            torch.testing.assert_close(
                gate_features,
                torch.from_numpy(targets[split + "_gate_features"].copy()),
                atol=1e-6,
                rtol=1e-5,
            )
            old_desired = torch.where(source_left[:, 2] >= 0, 0.0, source_left[:, 1].clamp(0, 1))
            expected = torch.where(
                labels == 0,
                old_desired,
                (features.new_tensor(SPEEDS) / 18)[(labels - 1).clamp(min=0)],
            )
            torch.testing.assert_close(
                expected,
                torch.from_numpy(targets[split + "_expected"].copy()),
                atol=1e-6,
                rtol=1e-5,
            )
            assert np.array_equal(commands.numpy(), targets[split + "_commands"])
            new = np.arange(len(features)) >= old_count
            assert np.array_equal(new, targets[split + "_new"])
            ids = []
            for index, entry in enumerate(e for e in protocol["episodes"] if e["split"] == split):
                ids.extend([index] * entry["retained_frames"])
            assert np.array_equal(np.asarray(ids), targets[split + "_episode_ids"])
            counts[split] = {
                "observations": len(features),
                "left_corrections": int(((commands == 1) & (labels != 0)).sum()),
            }
    assert sample_sources == info["intervention_source_samples_sha256"]
    return {
        "camera_checkpoint": str(camera_checkpoint.relative_to(root)),
        "sha256": digest(camera_checkpoint),
        "all_original_parameters_equal_source": True,
        "targets_recomputed_from_actual_interventions": True,
        "initial_full_function_exact": True,
        "counts": counts,
    }


def audit_residual_retention_training(root, protocol, camera_checkpoint):
    info = protocol["residual_left_retention_training"]
    if "generalization-leftresidual9-new/" in info.get("target_episode_markers", []):
        from neurodrive.models.train_city_left_stops import intervention_targets
    else:
        from neurodrive.models.train_city_left_residual_retention import intervention_targets
    initial_path = root / protocol["initial_checkpoint"]
    assert digest(initial_path) == protocol["initial_checkpoint_sha256"]
    teacher = traffic_model_from_saved(
        torch.load(initial_path, map_location="cpu", weights_only=True)
    ).eval()
    actual = torch.load(camera_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    assert protocol["trainable_modules"] == ["left_gate"]
    assert protocol["all_original_maneuver_heads_frozen"] is True
    assert all(
        torch.equal(value, actual[key])
        for key, value in teacher.state_dict().items()
        if not key.startswith("left_gate.")
    )
    source_protocol_path = root / info["feature_cache_protocol"]
    assert digest(source_protocol_path) == info["feature_cache_protocol_sha256"]
    source_protocol = read(source_protocol_path)
    old_cache_path = source_protocol_path.parent / "frozen-features.npz"
    assert digest(old_cache_path) == info["reused_feature_cache_sha256"]
    source_cache_info = (
        source_protocol.get("retention") or source_protocol["residual_left_retention_training"]
    )
    assert digest(old_cache_path) == source_cache_info["feature_cache_sha256"]
    for source, expected in source_protocol.get("source_sha256", {}).items():
        assert digest(source_protocol_path.parent / "source" / Path(source).name) == expected
    if source_protocol.get("residual_left_retention_training"):
        audit_residual_retention_training(
            root, source_protocol, source_protocol_path.parent / "best.pt"
        )
    feature_source_path = root / info["feature_source_initial_checkpoint"]
    assert digest(feature_source_path) == info["feature_source_initial_checkpoint_sha256"]
    assert str(feature_source_path.relative_to(root)) == source_protocol["initial_checkpoint"]
    feature_source = traffic_model_from_saved(
        torch.load(feature_source_path, map_location="cpu", weights_only=True)
    ).eval()
    assert all(
        torch.equal(value, feature_source.state_dict()[key])
        for key, value in teacher.state_dict().items()
        if key.startswith(("vision.", "left_vision."))
    )
    assert protocol["episodes"][: len(source_protocol["episodes"])] == source_protocol["episodes"]
    cache_path = camera_checkpoint.parent / "frozen-features.npz"
    assert digest(cache_path) == info["feature_cache_sha256"]
    assert info["forecast_inputs_or_projection_at_runtime"] is False
    assert info["forecasts_used_for_training"] is False
    assert info["validation_not_used_for_gradient_updates"] is True
    new_replay = None
    if info.get("new_observation_replay_checkpoint"):
        replay_path = root / info["new_observation_replay_checkpoint"]
        assert digest(replay_path) == info["new_observation_replay_checkpoint_sha256"]
        new_replay = traffic_model_from_saved(
            torch.load(replay_path, map_location="cpu", weights_only=True)
        ).eval()
        assert all(
            torch.equal(value, new_replay.state_dict()[key])
            for key, value in teacher.state_dict().items()
            if not key.startswith("left_gate.")
        )
        assert info["source_assignment_only_during_training"] is True
    old = np.load(old_cache_path, allow_pickle=False)
    cache = np.load(cache_path, allow_pickle=False)
    counts, sample_sources = {}, {}
    with torch.inference_mode():
        for split in ("train", "validation"):
            features = torch.from_numpy(cache[split + "_features"].copy())
            commands = torch.from_numpy(cache[split + "_commands"].copy())
            old_count = len(old[split + "_features"])
            assert np.array_equal(features[:old_count].numpy(), old[split + "_features"])
            assert np.array_equal(commands[:old_count].numpy(), old[split + "_commands"])
            if split + "_previous" in old:
                old_prediction = source_predictions(
                    feature_source, features[:old_count], commands[:old_count]
                )
                torch.testing.assert_close(
                    old_prediction,
                    torch.from_numpy(old[split + "_previous"].copy()),
                    atol=1e-6,
                    rtol=1e-5,
                )
            else:
                old_left = feature_source.branches[1](features[:old_count])
                old_logits = feature_source.left_gate(
                    feature_source.gate_features(features[:old_count], old_left)
                )
                torch.testing.assert_close(
                    old_left,
                    torch.from_numpy(old[split + "_source_left"].copy()),
                    atol=1e-6,
                    rtol=1e-5,
                )
                torch.testing.assert_close(
                    old_logits,
                    torch.from_numpy(old[split + "_teacher_logits"].copy()),
                    atol=1e-6,
                    rtol=1e-5,
                )
            source_left = teacher.branches[1](features)
            gate_features = teacher.gate_features(features, source_left)
            teacher_logits = teacher.left_gate(gate_features)
            if new_replay is not None:
                teacher_logits[old_count:] = new_replay.left_gate(gate_features[old_count:])
            teacher_choices = teacher_logits.argmax(1)
            for name, expected in [
                ("source_left", source_left),
                ("gate_features", gate_features),
                ("teacher_logits", teacher_logits),
            ]:
                torch.testing.assert_close(
                    expected,
                    torch.from_numpy(cache[split + "_" + name].copy()),
                    atol=1e-6,
                    rtol=1e-5,
                )
            assert np.array_equal(teacher_choices.numpy(), cache[split + "_teacher_choices"])
            corrections, samples = intervention_targets(protocol["episodes"], split)
            sample_sources.update(samples)
            corrected = corrections != 0
            labels = torch.where(corrected, corrections, teacher_choices)
            assert np.array_equal(corrected.numpy(), cache[split + "_correction_mask"])
            assert np.array_equal(labels.numpy(), cache[split + "_labels"])
            base_desired = torch.where(source_left[:, 2] >= 0, 0.0, source_left[:, 1].clamp(0, 1))
            expected = torch.where(
                labels == 0,
                base_desired,
                (features.new_tensor(SPEEDS) / 18)[(labels - 1).clamp(min=0)],
            )
            torch.testing.assert_close(
                expected, torch.from_numpy(cache[split + "_expected"].copy()), atol=1e-6, rtol=1e-5
            )
            assert np.array_equal(np.arange(len(features)) >= old_count, cache[split + "_new"])
            ids = [
                index
                for index, entry in enumerate(
                    e for e in protocol["episodes"] if e["split"] == split
                )
                for _ in range(entry["retained_frames"])
            ]
            assert np.array_equal(np.asarray(ids), cache[split + "_episode_ids"])
            counts[split] = {
                "observations": len(features),
                "left_corrections": int(((commands == 1) & corrected).sum()),
            }
    assert sample_sources == info["intervention_source_samples_sha256"]
    return {
        "camera_checkpoint": str(camera_checkpoint.relative_to(root)),
        "sha256": digest(camera_checkpoint),
        "all_base_parameters_equal_source": True,
        "soft_replay_and_executed_corrections_recomputed": True,
        "counts": counts,
    }
