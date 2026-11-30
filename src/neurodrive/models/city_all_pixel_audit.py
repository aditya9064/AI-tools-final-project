"""Verify full traffic CNN fitting against the complete target and RGB cache contracts."""

import json

import numpy as np
import torch

from neurodrive.models.city_continuous_audit import audit_all_continuous_training
from neurodrive.models.city_pixel_cache import StreamedLeftSamples, digest, resized_rgb
from neurodrive.models.train_city_all_pixels import all_outputs
from neurodrive.models.train_city_context_retention import traffic_model_from_saved


def read(path):
    return json.loads(path.read_text())


def audit_all_pixel_training(root, protocol, camera_checkpoint):
    info = protocol["all_pixel_training"]
    target_protocol_path = root / info["target_protocol"]
    assert digest(target_protocol_path) == info["target_protocol_sha256"]
    targets_protocol = read(target_protocol_path)
    target_path = target_protocol_path.parent / "frozen-features.npz"
    assert digest(target_path) == info["source_target_cache_sha256"]
    assert protocol["episodes"] == targets_protocol["episodes"]
    audit_all_continuous_training(root, targets_protocol, target_protocol_path.parent / "best.pt")
    initial_path = root / protocol["initial_checkpoint"]
    assert digest(initial_path) == protocol["initial_checkpoint_sha256"]
    source = traffic_model_from_saved(
        torch.load(initial_path, map_location="cpu", weights_only=True)
    ).eval()
    actual = torch.load(camera_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    changes = {
        name: max(
            float((value - actual[key]).abs().max())
            for key, value in source.state_dict().items()
            if key.startswith(name + ".")
        )
        for name in ("vision", "left_vision", "branches.0", "branches.1", "branches.2")
    }
    assert all(change > 0 for change in changes.values())
    assert protocol["trainable_maneuvers"] == ["forward", "left", "right"]
    assert info["validation_not_used_for_gradient_updates"] is True
    assert info["auxiliary_exported"] is False
    assert not any("auxiliary" in key or key.startswith("left_gate.") for key in actual)
    pixel_manifest = root / info["pixel_manifest"]
    assert digest(pixel_manifest) == info["pixel_manifest_sha256"]
    records = read(pixel_manifest)
    assert len(records) == len(protocol["episodes"])
    for record, entry in zip(records, protocol["episodes"], strict=True):
        assert record["episode"] == entry["episode"] and record["split"] == entry["split"]
        assert record["retained_frames"] == entry["retained_frames"]
        original_path = root / entry["episode"] / "frames.npz"
        assert digest(original_path) == record["source_sha256"] == entry["manifest"]["data_sha256"]
        pixels_path = root / record["pixel_file"]
        assert digest(pixels_path) == record["pixel_sha256"]
        pixels = np.load(pixels_path, mmap_mode="r", allow_pickle=False)
        count = entry["retained_frames"]
        assert pixels.dtype == np.uint8 and pixels.shape == (count, 9, 64, 128)
        with np.load(original_path, allow_pickle=False) as raw:
            for view, name in enumerate(("images", "left_images", "right_images")):
                frames = raw[name]
                for frame in {0, count // 2, count - 1}:
                    assert np.array_equal(
                        pixels[frame, 3 * view : 3 * view + 3], resized_rgb(frames[frame])
                    )
    targets = np.load(target_path, allow_pickle=False)
    sampled = {}
    with torch.inference_mode():
        for split in ("train", "validation"):
            commands = targets[split + "_commands"]
            dataset = StreamedLeftSamples(records, split, commands, selected_command=None)
            rows = []
            for command in (0, 1, 2):
                candidates = np.flatnonzero(commands == command)
                rows.extend(
                    [int(candidates[0]), int(candidates[len(candidates) // 2]), int(candidates[-1])]
                )
            samples = [dataset[row] for row in rows]
            images = torch.stack([sample[0] for sample in samples])
            context = torch.from_numpy(targets[split + "_features"][rows, 384:].copy())
            visual, _ = all_outputs(
                source, images, context, torch.from_numpy(commands[rows].copy())
            )
            expected = torch.from_numpy(targets[split + "_features"][rows, :384].copy())
            torch.testing.assert_close(visual, expected, atol=1e-4, rtol=1e-4)
            sampled[split] = {
                "rows": rows,
                "max_embedding_error": float((visual - expected).abs().max()),
            }
    weight = np.where(targets["train_correction"], info["correction_sampling_boost"], 1.0)
    stopped = targets["train_stop"]
    ratio = float((weight * (1 - stopped)).sum() / max(float((weight * stopped).sum()), 1))
    expected_weight = min(max(ratio, 1), 10)
    assert abs(expected_weight - info["stop_auxiliary_positive_weight"]) < 1e-5
    return {
        "all_encoder_and_maneuver_weight_changes": changes,
        "all_maneuver_targets_independently_recomputed": True,
        "pixel_files_verified": len(records),
        "input_contract_probes": sampled,
        "auxiliary_absent_from_driver": True,
    }
