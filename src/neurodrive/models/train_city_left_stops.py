"""Retain prior functions while emphasizing missed stops on current-learner crossing states."""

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
from torch.utils.data import DataLoader

from neurodrive.models.city_residual_left import (
    ResidualLeftManeuverVisionTrafficCNN,
)
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_context_retention import (
    cached_runtime_features,
    traffic_model_from_saved,
)
from neurodrive.models.train_city_multiview import MultiViewSamples, prepare_multiview
from neurodrive.models.train_city_navigation import load_navigation_corpus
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
        if not any(
            marker in entry["episode"]
            for marker in ("generalization-leftresidual8-new/", "generalization-leftresidual9-new/")
        ):
            labels.extend([0] * count)
            continue
        path = Path(entry["episode"]) / "samples.jsonl"
        sha = digest(path)
        assert sha == entry["manifest"]["samples_sha256"]
        assert entry["manifest"]["outcome"] == "arrived"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(rows) >= count
        for row in rows[:count]:
            if "generalization-leftresidual9-new/" in entry["episode"]:
                assert entry["manifest"]["training_longitudinal_only_recovery"] is True
                assert row["behavior_action"][0] == row["learner_action"][0]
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
        corrected = selected & values["correction_mask"]
        old = selected & ~values["new"] & ~values["correction_mask"]
        errors = []
        for index in values["episode_ids"].unique().tolist():
            mask = (values["episode_ids"] == index) & selected
            if mask.any():
                errors.append(float((desired[mask] - values["expected"][mask]).abs().mean()))
        assert errors and corrected.any() and old.any()
        correction_error = float((desired[corrected] - values["expected"][corrected]).abs().mean())
        old_changes = float(
            (logits[old].argmax(1) != values["teacher_choices"][old]).float().mean()
        )
        stops = corrected & (values["labels"] == 1)
        assert stops.any(), "Need independent validation stop corrections"
        missed_stops = float((desired[stops] > 1e-6).float().mean())
        return {
            "validation_stop_corrections": int(stops.sum()),
            "missed_stop_rate": missed_stops,
            "left_episode_macro_speed_mae": float(np.mean(errors)),
            "new_intervention_speed_mae": correction_error,
            "old_left_correction_rate": old_changes,
            "new_intervention_class_accuracy": float(
                (logits[corrected].argmax(1) == values["labels"][corrected]).float().mean()
            ),
            "selection_score": float(
                np.mean(errors) + 2 * correction_error + 0.5 * old_changes + 2 * missed_stops
            ),
        }


def retention_loss(logits, teacher_logits, labels, corrected, correction_weight, stop_multiplier=1):
    replay = F.kl_div(
        F.log_softmax(logits, dim=1), F.softmax(teacher_logits, dim=1), reduction="none"
    ).sum(1)
    correction = F.cross_entropy(logits, labels, reduction="none")
    correction = correction * torch.where(labels == 1, float(stop_multiplier), 1.0)
    return torch.where(corrected, correction_weight * correction, replay).mean()


def fit(a):
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(839)
    torch.use_deterministic_algorithms(True)
    plan = read(a.plan)
    settings = plan["residual_left"]
    initial = Path(settings["initial_checkpoint"])
    cache_protocol_path = Path(settings["feature_cache_protocol"])
    cache_protocol = read(cache_protocol_path)
    cache_path = cache_protocol_path.parent / "frozen-features.npz"
    cache_metadata = (
        cache_protocol.get("retention") or cache_protocol["residual_left_retention_training"]
    )
    assert digest(cache_path) == cache_metadata["feature_cache_sha256"]
    cache = np.load(cache_path, allow_pickle=False)
    teacher = traffic_model_from_saved(
        torch.load(initial, map_location="cpu", weights_only=True)
    ).eval()
    cache_teacher_path = Path(cache_protocol["initial_checkpoint"])
    cache_teacher = traffic_model_from_saved(
        torch.load(cache_teacher_path, map_location="cpu", weights_only=True)
    ).eval()
    for key, value in teacher.state_dict().items():
        if key.startswith(("vision.", "left_vision.")):
            assert torch.equal(value, cache_teacher.state_dict()[key])
    data, new_entries = load_navigation_corpus(Path(settings["new_data"]))
    prepare_multiview(data, new_entries)
    assert all(e["manifest"]["outcome"] == "arrived" for e in new_entries)
    new_replay_path = Path(settings["new_observation_replay_checkpoint"])
    new_replay = traffic_model_from_saved(
        torch.load(new_replay_path, map_location="cpu", weights_only=True)
    ).eval()
    assert all(
        torch.equal(value, new_replay.state_dict()[key])
        for key, value in teacher.state_dict().items()
        if not key.startswith("left_gate.")
    )
    entries = cache_protocol["episodes"] + new_entries
    verify_holdout(entries, plan)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for the newly recorded RGB observations")
    teacher.to("mps")
    new_features = {}
    with torch.inference_mode():
        for split, items in data.items():
            chunks = []
            for images, speeds, commands, navigation, _ in DataLoader(
                MultiViewSamples(items), batch_size=64
            ):
                chunks.append(
                    cached_runtime_features(
                        teacher,
                        images.to("mps"),
                        speeds.float().to("mps"),
                        commands.to("mps"),
                        navigation.float().to("mps"),
                    ).cpu()
                )
            new_features[split] = torch.cat(chunks)
    teacher.cpu()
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
    model.load_state_dict(teacher.state_dict())
    model.requires_grad_(False)
    model.left_gate.requires_grad_(True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    values, sample_sources = {}, {}
    with torch.no_grad():
        for split in ("train", "validation"):
            old_features = torch.from_numpy(cache[split + "_features"].copy())
            old_commands = torch.from_numpy(cache[split + "_commands"].copy())
            features = torch.cat([old_features, new_features[split]])
            commands = torch.cat(
                [old_commands, torch.from_numpy(data[split]["commands"].astype(np.int64))]
            )
            previous = source_predictions(teacher, features, commands)
            with torch.no_grad():
                expected_left = cache_teacher.branches[1](old_features)
                expected_logits = cache_teacher.left_gate(
                    cache_teacher.gate_features(old_features, expected_left)
                )
            torch.testing.assert_close(
                expected_left,
                torch.from_numpy(cache[split + "_source_left"].copy()),
                atol=1e-6,
                rtol=1e-5,
            )
            torch.testing.assert_close(
                expected_logits,
                torch.from_numpy(cache[split + "_teacher_logits"].copy()),
                atol=1e-6,
                rtol=1e-5,
            )
            # The initialized gate keeps the full original function exactly.
            assert torch.equal(previous, model.heads_from_features(features, commands))
            corrections, sources = intervention_targets(entries, split)
            sample_sources.update(sources)
            assert len(corrections) == len(features)
            source_left = teacher.branches[1](features)
            base_desired = torch.where(source_left[:, 2] >= 0, 0.0, source_left[:, 1].clamp(0, 1))
            gate_features = model.gate_features(features, source_left)
            teacher_logits = teacher.left_gate(gate_features)
            teacher_logits[len(old_features) :] = new_replay.left_gate(
                gate_features[len(old_features) :]
            )
            teacher_choices = teacher_logits.argmax(1)
            correction_mask = corrections != 0
            labels = torch.where(correction_mask, corrections, teacher_choices)
            grid = features.new_tensor(SPEEDS) / 18
            expected = torch.where(labels == 0, base_desired, grid[(labels - 1).clamp(min=0)])
            values[split] = {
                "features": features,
                "commands": commands,
                "source_left": source_left,
                "gate_features": gate_features,
                "teacher_logits": teacher_logits,
                "teacher_choices": teacher_choices,
                "correction_mask": correction_mask,
                "labels": labels,
                "expected": expected,
                "new": torch.arange(len(features)) >= len(old_features),
                "episode_ids": torch.tensor(
                    [
                        index
                        for index, entry in enumerate(e for e in entries if e["split"] == split)
                        for _ in range(entry["retained_frames"])
                    ]
                ),
            }
    del data, new_features
    a.output.mkdir(exist_ok=False)
    target_path = a.output / "frozen-features.npz"
    np.savez_compressed(
        target_path,
        **{
            split + "_" + key: value.numpy()
            for split, items in values.items()
            for key, value in items.items()
        },
    )
    sources = [Path(__file__)] + [
        Path(__file__).with_name(name)
        for name in (
            "city_residual_left.py",
            "city_maneuver_vision.py",
            "city_multiview.py",
            "train_city_left_residual.py",
            "train_city_multiview.py",
            "train_city_navigation.py",
            "city_dual.py",
            "city_policy.py",
            "city_navigation.py",
            "train_city.py",
            "train_city_context_retention.py",
            "train_city_policy_distillation.py",
        )
    ]
    (a.output / "source").mkdir()
    for path in sources:
        shutil.copyfile(path, a.output / "source" / path.name)
    protocol = {
        "task": "Retain the prior residual policy and learn known-route crossing corrections",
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
        "seed": 839,
        "training_device": "CPU stop-weighted gate; verified cached and new MPS RGB features",
        "vision_frozen": True,
        "visual_encoders_frozen": ["vision", "left_vision"],
        "trainable_modules": ["left_gate"],
        "trainable_maneuvers": ["left"],
        "all_original_maneuver_heads_frozen": True,
        "sample_counts": {split: len(v["features"]) for split, v in values.items()},
        "residual_left_retention_training": {
            **settings,
            "target_episode_markers": [
                "generalization-leftresidual8-new/",
                "generalization-leftresidual9-new/",
            ],
            "new_references_keep_CNN_steering": True,
            "new_observation_replay_checkpoint_sha256": digest(new_replay_path),
            "source_assignment_only_during_training": True,
            "feature_cache_protocol_sha256": digest(cache_protocol_path),
            "reused_feature_cache_sha256": digest(cache_path),
            "feature_cache_sha256": digest(target_path),
            "feature_source_initial_checkpoint": str(cache_teacher_path),
            "feature_source_initial_checkpoint_sha256": digest(cache_teacher_path),
            "intervention_source_samples_sha256": sample_sources,
            "initial_full_function_exact": True,
            "source_predictions_recomputed": True,
            "new_targets": "Executed reference intervention and >0.5km/h desired-speed change",
            "old_targets": "Soft gate probabilities of the frozen initial residual CNN",
            "forecast_inputs_or_projection_at_runtime": False,
            "forecasts_used_for_training": False,
            "validation_not_used_for_gradient_updates": True,
        },
        "selection": "Macro speed MAE +2 correction MAE +.5 replay changes +2 missed stops",
        "source_sha256": {str(path): digest(path) for path in sources},
    }
    (a.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    train = values["train"]
    weights = (train["commands"] == 1).float() * torch.where(
        train["correction_mask"], float(settings["correction_sampling_boost"]), 1.0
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
            corrected = train["correction_mask"][indices]
            loss = retention_loss(
                logits,
                train["teacher_logits"][indices],
                labels,
                corrected,
                float(settings["correction_loss_weight"]),
                float(settings["stop_correction_multiplier"]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.left_gate.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = validation_metrics(model, values["validation"])
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **metrics})
        print(json.dumps(history[-1]), flush=True)
        saved = {
            "state_dict": model.state_dict(),
            "architecture": type(model).__name__,
            "traffic_navigation_used": True,
            "epoch": epoch,
            "validation": metrics,
        }
        if metrics["selection_score"] < best:
            best = metrics["selection_score"]
            torch.save(saved, a.output / "best.pt")
        if epoch % 20 == 0 or epoch == settings["epochs"]:
            torch.save(saved, a.output / f"epoch-{epoch}.pt")
        (a.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    assert all(
        torch.equal(value, before[key])
        for key, value in model.state_dict().items()
        if not key.startswith("left_gate.")
    )
    delta = max(
        float((value - before[key]).abs().max())
        for key, value in model.state_dict().items()
        if key.startswith("left_gate.")
    )
    assert delta > 0
    (a.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "trained_modules": ["left_gate"],
                "all_original_parameters_unchanged": True,
                "vision_weights_unchanged": True,
                "frozen_maneuver_heads_unchanged": True,
                "initial_full_function_exact": True,
                "max_gate_weight_change": delta,
                "gradient_eligible_training_observations": int((weights > 0).sum()),
                "new_correction_left_observations": int(
                    ((train["commands"] == 1) & train["correction_mask"]).sum()
                ),
            },
            indent=2,
        )
        + "\n"
    )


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
