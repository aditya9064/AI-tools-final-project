"""Fit continuous speed/stop decisions for every maneuver using frozen CNN perception."""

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
    WideAllManeuverVisionTrafficCNN,
    initialize_all_continuous,
)
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_context_retention import traffic_model_from_saved
from neurodrive.models.train_city_left_stops import intervention_targets
from neurodrive.models.train_city_policy_distillation import source_predictions


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def continuous_targets(prediction, corrections):
    desired = torch.where(prediction[:, 2] >= 0, 0.0, prediction[:, 1].clamp(0, 1))
    grid = desired.new_tensor([0, 6, 10, 14, 18]) / 18
    desired = torch.where(corrections != 0, grid[(corrections - 1).clamp(min=0)], desired)
    return desired, (desired <= 1e-6).float()


def actor_loss(prediction, expected, stop, corrected, settings):
    speed_target = expected - settings["stopped_speed_margin"] * stop
    speed = F.smooth_l1_loss(prediction[:, 1], speed_target, reduction="none")
    stopping = F.binary_cross_entropy_with_logits(prediction[:, 2], stop, reduction="none")
    weights = torch.where(corrected, float(settings["correction_loss_weight"]), 1.0)
    weights *= torch.where(stop > 0.5, float(settings["stop_loss_multiplier"]), 1.0)
    return ((speed + stopping) * weights).mean()


def validation_metrics(model, values):
    with torch.inference_mode():
        raw = model.heads_from_features(values["features"], values["commands"])
        desired = torch.where(raw[:, 2] >= 0, 0.0, raw[:, 1].clamp(0, 1))
        error = (desired - values["expected"]).abs()
        episode_errors = [
            float(error[values["episode_ids"] == index].mean())
            for index in values["episode_ids"].unique().tolist()
        ]
        maneuver = {
            name: float(error[values["commands"] == index].mean())
            for index, name in enumerate(("forward", "left", "right"))
        }
        stopped = values["stop"] > 0.5
        assert stopped.any() and (~stopped).any() and values["correction"].any()
        missed = float((desired[stopped] > 1e-6).float().mean())
        false_stop = float((desired[~stopped] <= 1e-6).float().mean())
        corrected = float(error[values["correction"]].mean())
        return {
            "episode_macro_speed_mae": float(np.mean(episode_errors)),
            "maneuver_speed_mae": maneuver,
            "correction_speed_mae": corrected,
            "validation_stop_targets": int(stopped.sum()),
            "missed_stop_rate": missed,
            "false_stop_rate": false_stop,
            "selection_score": float(
                np.mean(episode_errors)
                + max(maneuver.values())
                + 2 * corrected
                + 2 * missed
                + 0.5 * false_stop
            ),
        }


def fit(args):
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(857)
    torch.use_deterministic_algorithms(True)
    plan = read(args.plan)
    settings = plan["all_continuous"]
    initial = Path(settings["initial_checkpoint"])
    source_protocol_path = Path(settings["feature_cache_protocol"])
    source_protocol = read(source_protocol_path)
    source_cache_path = source_protocol_path.parent / "frozen-features.npz"
    assert (
        digest(source_cache_path)
        == source_protocol["residual_left_retention_training"]["feature_cache_sha256"]
    )
    source_cache = np.load(source_cache_path, allow_pickle=False)
    entries = source_protocol["episodes"]
    verify_holdout(entries, plan)
    teacher_paths = [initial, Path(settings["new_observation_replay_checkpoint"])]
    teachers = [
        traffic_model_from_saved(torch.load(path, map_location="cpu", weights_only=True)).eval()
        for path in teacher_paths
    ]
    assert all(
        torch.equal(value, teachers[1].state_dict()[key])
        for key, value in teachers[0].state_dict().items()
        if not key.startswith("left_gate.")
    )
    ancestors = []
    for checkpoint in teacher_paths:
        path = checkpoint.parent / "protocol.json"
        while str(path) not in ancestors:
            ancestors.append(str(path))
            parent = read(path)
            verify_holdout(parent["episodes"], plan)
            if not parent.get("ancestor_protocol"):
                break
            path = Path(parent["ancestor_protocol"])
    model = WideAllManeuverVisionTrafficCNN().eval()
    initialize_all_continuous(model, teachers[0])
    model.vision.requires_grad_(False)
    model.left_vision.requires_grad_(False)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    values, label_sources = {}, {}
    with torch.no_grad():
        for split in ("train", "validation"):
            features = torch.from_numpy(source_cache[split + "_features"].copy())
            commands = torch.from_numpy(source_cache[split + "_commands"].copy())
            new = torch.from_numpy(source_cache[split + "_new"].copy())
            previous = source_predictions(teachers[0], features, commands)
            previous[new] = source_predictions(teachers[1], features[new], commands[new])
            corrections, sources = intervention_targets(entries, split)
            label_sources.update(sources)
            expected, stop = continuous_targets(previous, corrections)
            values[split] = {
                "features": features,
                "commands": commands,
                "previous": previous,
                "expected": expected,
                "stop": stop,
                "correction": corrections != 0,
                "correction_classes": corrections,
                "new": new,
                "episode_ids": torch.from_numpy(source_cache[split + "_episode_ids"].copy()),
            }
    args.output.mkdir(exist_ok=False)
    cache_path = args.output / "frozen-features.npz"
    np.savez_compressed(
        cache_path,
        **{
            split + "_" + key: value.numpy()
            for split, fields in values.items()
            for key, value in fields.items()
        },
    )
    paths = [Path(__file__)] + [
        Path(__file__).with_name(name)
        for name in (
            "city_maneuver_vision.py",
            "city_multiview.py",
            "city_dual.py",
            "city_residual_left.py",
            "city_policy.py",
            "city_navigation.py",
            "train_city.py",
            "train_city_context_retention.py",
            "train_city_left_stops.py",
            "train_city_policy_distillation.py",
        )
    ]
    (args.output / "source").mkdir()
    for path in paths:
        shutil.copyfile(path, args.output / "source" / path.name)
    protocol = {
        "task": "Continuous learned speed and stop decisions for every maneuver",
        "architecture": type(model).__name__,
        "episodes": entries,
        "holdout_plan": plan,
        "initial_checkpoint": str(initial),
        "initial_checkpoint_sha256": digest(initial),
        "ancestor_protocol": str(initial.parent / "protocol.json"),
        "verified_ancestor_protocols": ancestors,
        "epochs": settings["epochs"],
        "seed": 857,
        "training_device": "CPU all-maneuver heads on verified fixed MPS RGB features",
        "camera_views": source_protocol["camera_views"],
        "camera_preprocessing": source_protocol["camera_preprocessing"],
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {"forward": True, "left": True, "right": False},
        "vision_frozen": True,
        "visual_encoders_frozen": ["vision", "left_vision"],
        "trainable_maneuvers": ["forward", "left", "right"],
        "trainable_modules": ["branches.0", "branches.1", "branches.2"],
        "sample_counts": {split: len(v["features"]) for split, v in values.items()},
        "all_continuous_training": {
            **settings,
            "feature_cache_protocol_sha256": digest(source_protocol_path),
            "source_feature_cache_sha256": digest(source_cache_path),
            "feature_cache_sha256": digest(cache_path),
            "new_observation_replay_checkpoint_sha256": digest(teacher_paths[1]),
            "intervention_source_samples_sha256": label_sources,
            "target_coverage": "All forward, left and right samples",
            "validation_not_used_for_gradient_updates": True,
            "runtime_donor_selection": False,
            "runtime_categorical_speed_projection": False,
        },
        "selection": "Episode/worst-turn MAE +2 correction MAE +2 stop misses +.5 false stops",
        "source_sha256": {str(path): digest(path) for path in paths},
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    train = values["train"]
    weights = torch.where(train["correction"], float(settings["correction_sampling_boost"]), 1.0)
    optimizer = torch.optim.AdamW(
        model.branches.parameters(), lr=settings["learning_rate"], weight_decay=0
    )
    history, best = [], float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        order = torch.multinomial(weights, len(weights), replacement=True)
        losses = []
        for rows in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            prediction = model.heads_from_features(train["features"][rows], train["commands"][rows])
            loss = actor_loss(
                prediction,
                train["expected"][rows],
                train["stop"][rows],
                train["correction"][rows],
                settings,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.branches.parameters(), 5)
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
            torch.save(saved, args.output / "best.pt")
        if epoch % 20 == 0 or epoch == settings["epochs"]:
            torch.save(saved, args.output / f"epoch-{epoch}.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    assert all(
        torch.equal(value, before[key])
        for key, value in model.state_dict().items()
        if key.startswith(("vision.", "left_vision."))
    )
    changes = {
        name: max(
            float((value - before[key]).abs().max())
            for key, value in model.state_dict().items()
            if key.startswith(f"branches.{index}.")
        )
        for index, name in enumerate(("forward", "left", "right"))
    }
    assert all(change > 0 for change in changes.values())
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "all_visual_weights_unchanged": True,
                "head_weight_changes": changes,
                "trained_maneuvers": ["forward", "left", "right"],
                "correction_counts": {
                    name: int(((train["commands"] == index) & train["correction"]).sum())
                    for index, name in enumerate(("forward", "left", "right"))
                },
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
