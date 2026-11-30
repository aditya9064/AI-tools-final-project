"""Check visual adaptation, its replay ancestry, and the streamed RGB input contract."""

import json

import numpy as np
import torch

from neurodrive.models.city_pixel_cache import (
    StreamedLeftSamples,
    digest,
    resized_rgb,
)
from neurodrive.models.city_residual_audit import audit_residual_retention_training
from neurodrive.models.train_city_context_retention import traffic_model_from_saved


def read(path):
    return json.loads(path.read_text())


def audit_left_pixel_training(root, protocol, camera_checkpoint):
    info = protocol["left_pixel_retention_training"]
    target_protocol_path = root / info["target_protocol"]
    assert digest(target_protocol_path) == info["target_protocol_sha256"]
    target_protocol = read(target_protocol_path)
    targets_path = target_protocol_path.parent / "frozen-features.npz"
    assert digest(targets_path) == info["source_target_cache_sha256"]
    assert protocol["episodes"] == target_protocol["episodes"]
    audit_residual_retention_training(
        root, target_protocol, target_protocol_path.parent / "best.pt"
    )
    initial = root / protocol["initial_checkpoint"]
    assert digest(initial) == protocol["initial_checkpoint_sha256"]
    source = traffic_model_from_saved(torch.load(initial, map_location="cpu", weights_only=True))
    source.eval()
    actual = torch.load(camera_checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    assert protocol["trainable_modules"] == ["left_vision", "left_gate"]
    assert protocol["all_original_maneuver_heads_frozen"] is True
    assert protocol["visual_encoders_frozen"] == ["vision"]
    assert info["validation_not_used_for_gradient_updates"] is True
    assert info["training_only_stop_auxiliary"]["exported"] is False
    assert info["training_only_stop_auxiliary"]["inputs"] == (
        "RGB feature history and speed; no navigation"
    )
    assert not any("auxiliary" in key for key in actual)
    assert all(
        torch.equal(value, actual[key])
        for key, value in source.state_dict().items()
        if not key.startswith(("left_vision.", "left_gate."))
    )
    delta = max(
        float((value - actual[key]).abs().max())
        for key, value in source.state_dict().items()
        if key.startswith("left_vision.")
    )
    assert delta > 0
    manifest = camera_checkpoint.parent / "pixel-cache/manifest.json"
    assert digest(manifest) == info["pixel_manifest_sha256"]
    records = read(manifest)
    assert len(records) == len(protocol["episodes"])
    bytes_verified = 0
    for record, entry in zip(records, protocol["episodes"], strict=True):
        assert record["episode"] == entry["episode"] and record["split"] == entry["split"]
        assert record["retained_frames"] == entry["retained_frames"]
        raw = root / entry["episode"] / "frames.npz"
        assert digest(raw) == record["source_sha256"] == entry["manifest"]["data_sha256"]
        pixel_path = root / record["pixel_file"]
        assert digest(pixel_path) == record["pixel_sha256"]
        pixels = np.load(pixel_path, mmap_mode="r", allow_pickle=False)
        count = record["retained_frames"]
        assert pixels.shape == (count, 9, 64, 128) and pixels.dtype == np.uint8
        with np.load(raw, allow_pickle=False) as saved:
            for view, name in enumerate(("images", "left_images", "right_images")):
                original = saved[name]
                for frame in {0, count // 2, count - 1}:
                    assert np.array_equal(
                        pixels[frame, 3 * view : 3 * view + 3], resized_rgb(original[frame])
                    )
        bytes_verified += pixel_path.stat().st_size
    target_cache = np.load(targets_path, allow_pickle=False)
    probes = {}
    with torch.inference_mode():
        for split in ("train", "validation"):
            dataset = StreamedLeftSamples(records, split, target_cache[split + "_commands"])
            samples = [dataset[i] for i in (0, len(dataset) // 2, len(dataset) - 1)]
            images = torch.stack([sample[0] for sample in samples])
            rows = [sample[1] for sample in samples]
            expected = torch.from_numpy(target_cache[split + "_features"][rows, :384].copy())
            visual = source.left_vision(images.reshape(-1, 15, 64, 128)).reshape(3, 384)
            torch.testing.assert_close(visual, expected, atol=1e-4, rtol=1e-4)
            probes[split] = {
                "rows": rows,
                "max_embedding_error": float((visual - expected).abs().max()),
            }
    return {
        "forward_right_encoder_and_all_maneuver_weights_equal_source": True,
        "max_left_visual_weight_change": delta,
        "pixel_files_hash_verified": len(records),
        "pixel_bytes_verified": bytes_verified,
        "raw_resize_spot_checks_per_view": "first, middle, last retained frame",
        "initial_encoder_input_contract_probes": probes,
        "auxiliary_absent_from_export": True,
    }
