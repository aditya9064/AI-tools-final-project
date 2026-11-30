"""Learn an RGB/navigation correction gate while freezing every original driving function."""

import argparse
import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from neurodrive.models.city_residual_left import (
    ResidualLeftManeuverVisionTrafficCNN,
    initialize_residual_left,
)
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_context_retention import traffic_model_from_saved
from neurodrive.models.train_city_policy_distillation import source_predictions

SPEEDS = (0, 6, 10, 14, 18)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def intervention_targets(entries, split):
    """Keep the original function except for recorded, executed reference corrections."""
    labels, sources = [], {}
    for entry in entries:
        if entry["split"] != split:
            continue
        count = entry["retained_frames"]
        if "generalization-leftcategories6-new/" not in entry["episode"]:
            labels.extend([0] * count)
            continue
        path = Path(entry["episode"]) / "samples.jsonl"
        sha = digest(path)
        assert sha == entry["manifest"]["samples_sha256"]
        assert entry["manifest"]["outcome"] == "arrived"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) >= count
        for row in rows[:count]:
            target = float(row["target_speed_label_kmh"])
            changed = abs(target - float(row["learner_target_speed_kmh"])) > 0.5
            corrected = bool(row["training_intervention"]) and changed
            assert target in SPEEDS
            labels.append(SPEEDS.index(target) + 1 if corrected else 0)
        sources[str(path)] = sha
    return torch.tensor(labels, dtype=torch.int64), sources


def validation_metrics(model, values):
    with torch.inference_mode():
        logits = model.left_gate(values["gate_features"])
        decoded = model.decode_left(values["source_left"], logits)
        desired = torch.where(decoded[:, 2] >= 0, 0.0, decoded[:, 1].clamp(0, 1))
        selected = values["commands"] == 1
        corrected = selected & (values["labels"] != 0)
        old = selected & ~values["new"]
        errors = []
        for index in values["episode_ids"].unique().tolist():
            mask = (values["episode_ids"] == index) & selected
            if mask.any():
                errors.append(float((desired[mask] - values["expected"][mask]).abs().mean()))
        assert errors and corrected.any() and old.any()
        correction_error = float((desired[corrected] - values["expected"][corrected]).abs().mean())
        old_changes = float((logits[old].argmax(1) != 0).float().mean())
        return {
            "left_episode_macro_speed_mae": float(np.mean(errors)),
            "new_intervention_speed_mae": correction_error,
            "old_left_correction_rate": old_changes,
            "new_intervention_class_accuracy": float(
                (logits[corrected].argmax(1) == values["labels"][corrected]).float().mean()
            ),
            "selection_score": float(np.mean(errors) + 2 * correction_error + 0.5 * old_changes),
        }


def fit(a):
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(827)
    torch.use_deterministic_algorithms(True)
    plan = read(a.plan)
    settings = plan["residual_left"]
    initial = Path(settings["initial_checkpoint"])
    cache_protocol_path = Path(settings["feature_cache_protocol"])
    cache_protocol = read(cache_protocol_path)
    cache_path = cache_protocol_path.parent / "frozen-features.npz"
    assert digest(cache_path) == cache_protocol["retention"]["feature_cache_sha256"]
    assert cache_protocol["initial_checkpoint_sha256"] == digest(initial)
    cache = np.load(cache_path, allow_pickle=False)
    teacher = traffic_model_from_saved(
        torch.load(initial, map_location="cpu", weights_only=True)
    ).eval()
    entries = cache_protocol["episodes"]
    verify_holdout(entries, plan)
    ancestors = []
    path = initial.parent / "protocol.json"
    while str(path) not in ancestors:
        ancestors.append(str(path))
        parent = read(path)
        verify_holdout(parent["episodes"], plan)
        if not parent.get("ancestor_protocol"):
            break
        path = Path(parent["ancestor_protocol"])
    model = ResidualLeftManeuverVisionTrafficCNN().eval()
    initialize_residual_left(model, teacher)
    model.requires_grad_(False)
    model.left_gate.requires_grad_(True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    values, sample_sources = {}, {}
    with torch.no_grad():
        for split in ("train", "validation"):
            features = torch.from_numpy(cache[split + "_features"].copy())
            commands = torch.from_numpy(cache[split + "_commands"].copy())
            previous = source_predictions(teacher, features, commands)
            cached_previous = torch.from_numpy(cache[split + "_previous"].copy())
            torch.testing.assert_close(previous, cached_previous, atol=1e-6, rtol=1e-5)
            # The initialized gate keeps the full original function exactly.
            assert torch.equal(previous, model.heads_from_features(features, commands))
            labels, sources = intervention_targets(entries, split)
            sample_sources.update(sources)
            assert len(labels) == len(features)
            source_left = teacher.branches[1](features)
            base_desired = torch.where(
                source_left[:, 2] >= 0, 0.0, source_left[:, 1].clamp(0, 1)
            )
            grid = features.new_tensor(SPEEDS) / 18
            expected = torch.where(labels == 0, base_desired, grid[(labels - 1).clamp(min=0)])
            values[split] = {
                "features": features,
                "commands": commands,
                "source_left": source_left,
                "gate_features": model.gate_features(features, source_left),
                "labels": labels,
                "expected": expected,
                "new": torch.from_numpy(cache[split + "_new"].copy()),
                "episode_ids": torch.from_numpy(cache[split + "_episode_ids"].copy()),
            }
    a.output.mkdir(exist_ok=False)
    target_path = a.output / "gate-targets.npz"
    np.savez_compressed(
        target_path,
        **{
            split + "_" + key: value.numpy()
            for split, items in values.items()
            for key, value in items.items()
            if key != "features"
        },
    )
    sources = [Path(__file__)] + [
        Path(__file__).with_name(name)
        for name in (
            "city_residual_left.py", "city_maneuver_vision.py", "city_multiview.py",
            "city_dual.py", "city_policy.py", "city_navigation.py", "train_city.py",
            "train_city_context_retention.py", "train_city_policy_distillation.py",
        )
    ]
    (a.output / "source").mkdir()
    for path in sources:
        shutil.copyfile(path, a.output / "source" / path.name)
    protocol = {
        "task": "Learn sparse left corrections; preserve all original continuous actor weights",
        "architecture": type(model).__name__,
        "camera_views": cache_protocol["camera_views"],
        "camera_preprocessing": cache_protocol["camera_preprocessing"],
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {"forward": True, "left": True, "right": False},
        "episodes": entries,
        "holdout_plan": plan,
        "ancestor_protocol": str(initial.parent / "protocol.json"),
        "verified_ancestor_protocols": ancestors,
        "initial_checkpoint": str(initial),
        "initial_checkpoint_sha256": digest(initial),
        "epochs": settings["epochs"],
        "seed": 827,
        "training_device": "CPU gate on verified fixed MPS RGB features",
        "vision_frozen": True,
        "visual_encoders_frozen": ["vision", "left_vision"],
        "trainable_modules": ["left_gate"],
        "trainable_maneuvers": ["left"],
        "all_original_maneuver_heads_frozen": True,
        "sample_counts": {split: len(v["features"]) for split, v in values.items()},
        "residual_left_training": {
            **settings,
            "feature_cache_protocol_sha256": digest(cache_protocol_path),
            "reused_feature_cache_sha256": digest(cache_path),
            "gate_targets_sha256": digest(target_path),
            "intervention_source_samples_sha256": sample_sources,
            "initial_full_function_exact": True,
            "source_predictions_recomputed": True,
            "new_targets": "Executed reference intervention and >0.5km/h desired-speed change",
            "old_targets": "Keep the frozen continuous source actor",
            "forecast_inputs_or_projection_at_runtime": False,
            "forecasts_used_for_training": False,
            "validation_not_used_for_gradient_updates": True,
        },
        "selection": "Left macro speed MAE +2 intervention MAE +0.5 old-left correction rate",
        "source_sha256": {str(path): digest(path) for path in sources},
    }
    (a.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    train = values["train"]
    weights = (train["commands"] == 1).float() * torch.where(
        train["labels"] != 0, float(settings["correction_sampling_boost"]), 1.0
    )
    optimizer = torch.optim.AdamW(
        model.left_gate.parameters(), lr=settings["learning_rate"], weight_decay=0
    )
    history, best = [], float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        losses = []
        order = torch.multinomial(weights, int((weights > 0).sum()), replacement=True)
        for indices in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            logits = model.left_gate(train["gate_features"][indices])
            labels = train["labels"][indices]
            loss = (F.cross_entropy(logits, labels, reduction="none") * torch.where(
                labels != 0, float(settings["correction_loss_weight"]), 1.0
            )).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.left_gate.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = validation_metrics(model, values["validation"])
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **metrics})
        print(json.dumps(history[-1]), flush=True)
        saved = {
            "state_dict": model.state_dict(), "architecture": type(model).__name__,
            "traffic_navigation_used": True, "epoch": epoch, "validation": metrics,
        }
        if metrics["selection_score"] < best:
            best = metrics["selection_score"]
            torch.save(saved, a.output / "best.pt")
        if epoch % 20 == 0 or epoch == settings["epochs"]:
            torch.save(saved, a.output / f"epoch-{epoch}.pt")
        (a.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    assert all(
        torch.equal(value, before[key]) for key, value in model.state_dict().items()
        if not key.startswith("left_gate.")
    )
    delta = max(float((value - before[key]).abs().max())
                for key, value in model.state_dict().items() if key.startswith("left_gate."))
    assert delta > 0
    (a.output / "training.json").write_text(json.dumps({
        "seconds": time.perf_counter() - started, "best_validation_score": best,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trained_modules": ["left_gate"], "all_original_parameters_unchanged": True,
        "vision_weights_unchanged": True, "frozen_maneuver_heads_unchanged": True,
        "initial_full_function_exact": True, "max_gate_weight_change": delta,
        "gradient_eligible_training_observations": int((weights > 0).sum()),
        "new_correction_left_observations": int(((train["commands"] == 1)
                                                  & (train["labels"] != 0)).sum()),
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (args.output.parent / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args)


if __name__ == "__main__":
    main()
