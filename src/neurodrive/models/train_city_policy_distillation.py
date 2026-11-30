"""Distill fixed successful CNN functions using unchanged, provenance-checked RGB features."""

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

from neurodrive.models.city_maneuver_vision import (
    WideContextManeuverVisionTrafficCNN,
    initialize_wide_forward,
)
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_context_retention import (
    configure_maneuver_training,
    traffic_model_from_saved,
)
from neurodrive.models.train_city_retention import head_prediction
from neurodrive.models.train_city_retention_pixels import replay_sampling_exclusions
from neurodrive.simulator.city_spawn import valid_initial_scene_report


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_predictions(model, features, commands):
    inputs = features.clone()
    inputs[:, -50:] = torch.where(model.navigation_enabled(commands)[:, None], inputs[:, -50:], 0.0)
    if hasattr(model, "heads_from_features"):
        return model.heads_from_features(inputs, commands)
    return head_prediction(model.branches, inputs, commands)


def policy_metrics(prediction, target, commands, episode_ids, priority_ids):
    desired = torch.where(prediction[:, 2] >= 0, 0, prediction[:, 1].clamp(0, 1))
    expected = torch.where(target[:, 2] >= 0, 0, target[:, 1].clamp(0, 1))
    errors = []
    priority_errors = []
    for index in episode_ids.unique().tolist():
        selected = (episode_ids == index) & (commands == 0)
        if not selected.any():
            continue
        error = float((desired[selected] - expected[selected]).abs().mean())
        errors.append(error)
        if index in priority_ids:
            priority_errors.append(error)
    if not errors or not priority_errors:
        raise ValueError("Need ordinary and separate priority validation observations")
    return {
        "forward_episode_macro_policy_mae": float(np.mean(errors)),
        "priority_forward_episode_macro_policy_mae": float(np.mean(priority_errors)),
        "selection_score": float(np.mean(errors) + 2 * np.mean(priority_errors)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with (args.output.parent / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args)


def fit(args):
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(719)
    torch.use_deterministic_algorithms(True)
    plan = read(args.plan)
    settings = plan["policy_distillation"]
    initial_path = Path(settings["initial_checkpoint"])
    teacher_path = Path(settings["default_teacher"])
    correction_path = Path(settings["correction_teacher"])
    source_protocol_path = Path(settings["feature_cache_protocol"])
    source_protocol = read(source_protocol_path)
    source_cache = source_protocol_path.parent / "frozen-features.npz"
    assert digest(source_cache) == source_protocol["retention"]["feature_cache_sha256"]
    entries = source_protocol["episodes"]
    verify_holdout(entries, plan)
    ancestors = []
    path = initial_path.parent / "protocol.json"
    while str(path) not in ancestors:
        ancestors.append(str(path))
        parent = read(path)
        verify_holdout(parent["episodes"], plan)
        previous = parent.get("ancestor_protocol")
        if not previous:
            break
        path = Path(previous)
    assert str(teacher_path.parent / "protocol.json") in ancestors
    assert str(correction_path.parent / "protocol.json") in ancestors
    initial, teacher, correction = [
        traffic_model_from_saved(torch.load(p, map_location="cpu", weights_only=True)).eval()
        for p in (initial_path, teacher_path, correction_path)
    ]
    cached_initial = torch.load(
        Path(source_protocol["initial_checkpoint"]), map_location="cpu", weights_only=True
    )["state_dict"]
    for name, value in initial.state_dict().items():
        if name.startswith(("vision.", "left_vision.")):
            assert torch.equal(value, cached_initial[name])
            assert torch.equal(value, teacher.state_dict()[name])
            assert torch.equal(value, correction.state_dict()[name])
    for report_path, source in (
        (Path(settings["default_teacher_arrival"]), teacher_path),
        (Path(settings["correction_teacher_arrival"]), correction_path),
    ):
        report = read(report_path)
        assert report["arrived"] and not report["collision"] and not report["off_road"]
        assert report["expert_controls_at_runtime"] is False
        assert report["external_emergency_brake"] is False
        assert report["max_moving_traffic"] > 0 and valid_initial_scene_report(report)
        combined = read(Path(report["checkpoint"]).parent / "protocol.json")
        assert combined["camera_checkpoint_sha256"] == digest(source)
        assert digest(Path(report["checkpoint"])) == report["checkpoint_sha256"]
    model = WideContextManeuverVisionTrafficCNN().eval()
    initialize_wide_forward(model, initial, correction)
    for name in ("vision", "left_vision"):
        getattr(model, name).requires_grad_(False)
    configure_maneuver_training(model, ["forward"])
    before = {key: value.clone() for key, value in model.state_dict().items()}
    with torch.inference_mode():
        images, speeds, commands, navigation = (
            torch.randn(3, 45, 64, 128),
            torch.ones(3),
            torch.arange(3),
            torch.randn(3, 50),
        )
        initial_error = float(
            (
                model(images, speeds, commands, navigation)
                - initial(images, speeds, commands, navigation)
            )
            .abs()
            .max()
        )
    assert initial_error < 1e-5
    cache = np.load(source_cache)
    features, commands, targets, episode_ids, priority = {}, {}, {}, {}, {}
    overrides = set(settings["correction_teacher_episodes"])
    assert overrides and overrides <= {e["episode"] for e in entries}
    max_cache_teacher_error = 0.0
    with torch.inference_mode():
        for split in ("train", "validation"):
            features[split] = torch.from_numpy(cache[split + "_features"].copy())
            commands[split] = torch.from_numpy(cache[split + "_commands"].astype(np.int64))
            target = source_predictions(teacher, features[split], commands[split])
            max_cache_teacher_error = max(
                max_cache_teacher_error,
                float(
                    (target[:, 1:] - torch.from_numpy(cache[split + "_previous"])[:, 1:])
                    .abs()
                    .max()
                ),
            )
            corrected = source_predictions(correction, features[split], commands[split])
            ids, flags, offset = [], [], 0
            for index, entry in enumerate(e for e in entries if e["split"] == split):
                count = entry["retained_frames"]
                if entry["episode"] in overrides:
                    target[offset : offset + count] = corrected[offset : offset + count]
                ids.extend([index] * count)
                is_priority = (
                    entry["episode"] in settings["priority_validation_episodes"]
                    if split == "validation"
                    else "-priority-" in Path(entry["episode"]).name
                )
                flags.extend([is_priority] * count)
                offset += count
            assert offset == len(target)
            targets[split] = target.clone()
            episode_ids[split] = torch.tensor(ids)
            priority[split] = torch.tensor(flags)
    features = {s: v.clone() for s, v in features.items()}
    commands = {s: v.clone() for s, v in commands.items()}
    targets = {s: v.clone() for s, v in targets.items()}
    episode_ids = {s: v.clone() for s, v in episode_ids.items()}
    priority = {s: v.clone() for s, v in priority.items()}
    assert max_cache_teacher_error < 1e-4
    args.output.mkdir(exist_ok=False)
    (args.output / "frozen-features.npz").symlink_to(source_cache.resolve())
    target_cache = args.output / "replay-targets.npz"
    np.savez_compressed(
        target_cache, **{split + "_previous": values.numpy() for split, values in targets.items()}
    )
    sources = [Path(__file__)] + [
        Path(__file__).with_name(name)
        for name in (
            "city_maneuver_vision.py",
            "city_multiview.py",
            "city_dual.py",
            "city_policy.py",
            "city_navigation.py",
            "train_city.py",
            "train_city_context_retention.py",
            "train_city_retention.py",
            "train_city_retention_pixels.py",
        )
    ]
    (args.output / "source").mkdir()
    for path in sources:
        shutil.copyfile(path, args.output / "source" / path.name)
    protocol = {
        "task": "Distill fixed CNN functions into one wider contextual forward head",
        "architecture": type(model).__name__,
        "camera_views": source_protocol["camera_views"],
        "camera_preprocessing": source_protocol["camera_preprocessing"],
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {"forward": True, "left": True, "right": False},
        "episodes": entries,
        "holdout_plan": plan,
        "ancestor_protocol": str(initial_path.parent / "protocol.json"),
        "verified_ancestor_protocols": ancestors,
        "initial_checkpoint": str(initial_path),
        "initial_checkpoint_sha256": digest(initial_path),
        "epochs": settings["epochs"],
        "seed": 719,
        "head_learning_rate": settings["learning_rate"],
        "training_device": "CPU forward head on verified cached MPS RGB features",
        "vision_frozen": True,
        "visual_encoders_frozen": ["vision", "left_vision"],
        "trainable_maneuvers": ["forward"],
        "sample_counts": {s: len(v) for s, v in features.items()},
        "retention": {
            "replay_teacher_checkpoint": str(teacher_path),
            "replay_teacher_sha256": digest(teacher_path),
            "feature_cache_sha256": digest(source_cache),
            "teacher_cache_sha256": digest(target_cache),
            "old_targets": "Fixed CNN desired-speed head and soft stop targets",
            "new_targets": "Same CNN distillation; raw expert labels are unused in this fit",
            "excluded_replay_routes": plan["training_replay_exclude_routes"],
            "priority_episode_sampling_boost": settings["priority_boost"],
            "validation_cache_not_used_for_gradient_updates": True,
        },
        "policy_distillation": {
            **settings,
            "correction_teacher_sha256": digest(correction_path),
            "feature_cache_protocol_sha256": digest(source_protocol_path),
            "source_cache_initial_checkpoint_sha256": digest(
                Path(source_protocol["initial_checkpoint"])
            ),
            "source_cache_teacher_prediction_max_error": max_cache_teacher_error,
            "initial_widening_function_max_error": initial_error,
            "all_visual_encoder_tensors_identical": True,
            "teacher_choices_are_training_only": True,
            "validation_targets_not_used_for_gradient_updates": True,
        },
        "selection": "Forward validation macro MAE + twice priority validation macro MAE",
        "source_sha256": {str(p): digest(p) for p in sources},
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    excluded = torch.from_numpy(
        replay_sampling_exclusions(entries, "train", plan["training_replay_exclude_routes"])
    )
    weights = (
        (commands["train"] == 0).float()
        * (~excluded)
        * torch.where(priority["train"], float(settings["priority_boost"]), 1.0)
    )
    assert weights.any()
    val_priority_ids = set(episode_ids["validation"][priority["validation"]].tolist())
    optimizer = torch.optim.AdamW(
        model.branches[0].parameters(), lr=settings["learning_rate"], weight_decay=0
    )
    history, best = [], float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        losses = []
        order = torch.multinomial(weights, len(weights), replacement=True)
        for index in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            pred = head_prediction(
                model.branches, features["train"][index], commands["train"][index]
            )
            target = targets["train"][index]
            loss = F.smooth_l1_loss(
                pred[:, 1], target[:, 1], beta=0.05
            ) + F.binary_cross_entropy_with_logits(pred[:, 2], target[:, 2].sigmoid())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.branches[0].parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        with torch.inference_mode():
            prediction = head_prediction(
                model.branches, features["validation"], commands["validation"]
            )
            metrics = policy_metrics(
                prediction,
                targets["validation"],
                commands["validation"],
                episode_ids["validation"],
                val_priority_ids,
            )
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
            torch.save(saved, args.output / "best.pt")
        if epoch % 20 == 0 or epoch == settings["epochs"]:
            torch.save(saved, args.output / f"epoch-{epoch}.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    assert all(
        torch.equal(value, before[key])
        for key, value in model.state_dict().items()
        if not key.startswith("branches.0.")
    )
    delta = float(
        (model.branches[0][0].weight[:, -50:] - before["branches.0.0.weight"][:, -50:]).abs().max()
    )
    assert delta > 0
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "trained_maneuvers": ["forward"],
                "vision_weights_unchanged": True,
                "frozen_maneuver_heads_unchanged": True,
                "max_navigation_weight_change": delta,
                "gradient_eligible_training_observations": int((weights > 0).sum()),
                "excluded_failed_policy_replay_observations": int(excluded.sum()),
                "new_camera_observations": 0,
                "training_device": protocol["training_device"],
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
