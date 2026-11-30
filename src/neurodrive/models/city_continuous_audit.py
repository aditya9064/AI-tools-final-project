"""Verify full-controller target coverage and frozen perception in all-maneuver fitting."""

import json

import numpy as np
import torch

from neurodrive.models.city_pixel_cache import digest
from neurodrive.models.city_residual_audit import audit_residual_retention_training
from neurodrive.models.train_city_all_continuous import continuous_targets
from neurodrive.models.train_city_context_retention import traffic_model_from_saved
from neurodrive.models.train_city_left_stops import intervention_targets
from neurodrive.models.train_city_policy_distillation import source_predictions


def read(path):
    return json.loads(path.read_text())


def audit_all_continuous_training(root, protocol, camera_checkpoint):
    info = protocol["all_continuous_training"]
    source_protocol_path = root / info["feature_cache_protocol"]
    assert digest(source_protocol_path) == info["feature_cache_protocol_sha256"]
    source_protocol = read(source_protocol_path)
    source_cache_path = source_protocol_path.parent / "frozen-features.npz"
    assert digest(source_cache_path) == info["source_feature_cache_sha256"]
    assert protocol["episodes"] == source_protocol["episodes"]
    audit_residual_retention_training(
        root, source_protocol, source_protocol_path.parent / "best.pt"
    )
    initial = root / protocol["initial_checkpoint"]
    other = root / info["new_observation_replay_checkpoint"]
    assert digest(initial) == protocol["initial_checkpoint_sha256"]
    assert digest(other) == info["new_observation_replay_checkpoint_sha256"]
    teachers = [
        traffic_model_from_saved(torch.load(path, map_location="cpu", weights_only=True)).eval()
        for path in (initial, other)
    ]
    actual = torch.load(camera_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    assert all(
        torch.equal(value, actual[key])
        for key, value in teachers[0].state_dict().items()
        if key.startswith(("vision.", "left_vision."))
    )
    assert not any(key.startswith("left_gate.") or "auxiliary" in key for key in actual)
    assert protocol["trainable_maneuvers"] == ["forward", "left", "right"]
    assert info["validation_not_used_for_gradient_updates"] is True
    assert info["runtime_donor_selection"] is False
    assert info["runtime_categorical_speed_projection"] is False
    source_cache = np.load(source_cache_path, allow_pickle=False)
    cache_path = camera_checkpoint.parent / "frozen-features.npz"
    assert digest(cache_path) == info["feature_cache_sha256"]
    cache = np.load(cache_path, allow_pickle=False)
    sources, counts = {}, {}
    with torch.inference_mode():
        for split in ("train", "validation"):
            for field in ("features", "commands", "new", "episode_ids"):
                assert np.array_equal(cache[split + "_" + field], source_cache[split + "_" + field])
            features = torch.from_numpy(cache[split + "_features"].copy())
            commands = torch.from_numpy(cache[split + "_commands"].copy())
            new = torch.from_numpy(cache[split + "_new"].copy())
            expected_previous = source_predictions(teachers[0], features, commands)
            expected_previous[new] = source_predictions(teachers[1], features[new], commands[new])
            torch.testing.assert_close(
                expected_previous,
                torch.from_numpy(cache[split + "_previous"].copy()),
                atol=1e-6,
                rtol=1e-5,
            )
            corrections, raw_sources = intervention_targets(protocol["episodes"], split)
            sources.update(raw_sources)
            assert np.array_equal(corrections.numpy(), cache[split + "_correction_classes"])
            assert np.array_equal((corrections != 0).numpy(), cache[split + "_correction"])
            expected, stop = continuous_targets(expected_previous, corrections)
            torch.testing.assert_close(
                expected, torch.from_numpy(cache[split + "_expected"].copy()), atol=1e-6, rtol=1e-5
            )
            assert np.array_equal(stop.numpy(), cache[split + "_stop"])
            counts[split] = {
                name: {
                    "frames": int((commands == index).sum()),
                    "corrections": int(((commands == index) & (corrections != 0)).sum()),
                    "stop_targets": int(((commands == index) & (stop > 0.5)).sum()),
                }
                for index, name in enumerate(("forward", "left", "right"))
            }
    assert sources == info["intervention_source_samples_sha256"]
    assert all(counts["train"][name]["corrections"] > 0 for name in ("forward", "left", "right"))
    return {
        "all_visual_weights_equal_source": True,
        "all_maneuver_targets_recomputed": True,
        "residual_categorical_gate_absent": True,
        "counts": counts,
    }
