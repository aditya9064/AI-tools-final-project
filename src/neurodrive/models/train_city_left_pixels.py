"""Adapt left-turn RGB perception with replay while keeping the other driving functions fixed."""

import argparse
import fcntl
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

from neurodrive.models.city_pixel_cache import StreamedLeftSamples, digest, prepare_pixel_cache
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_context_retention import traffic_model_from_saved
from neurodrive.models.train_city_left_stops import retention_loss


def read(path):
    return json.loads(path.read_text())


def left_outputs(model, images, context):
    visual = model.left_vision(images.reshape(-1, 15, 64, 128)).reshape(len(images), 384)
    features = torch.cat([visual, context], dim=1)
    source = model.branches[1](features)
    logits = model.left_gate(model.gate_features(features, source))
    return visual, source, logits


def score_predictions(desired, choices, indices, values):
    corrected = values["correction_mask"][indices]
    old = ~values["new"][indices] & ~corrected
    expected = values["expected"][indices]
    ids = values["episode_ids"][indices]
    labels = values["labels"][indices]
    errors = [
        float((desired[ids == index] - expected[ids == index]).abs().mean())
        for index in ids.unique().tolist()
    ]
    stops = corrected & (labels == 1)
    assert stops.any() and corrected.any() and old.any()
    correction_error = float((desired[corrected] - expected[corrected]).abs().mean())
    old_changes = float((choices[old] != values["teacher_choices"][indices][old]).float().mean())
    missed = float((desired[stops] > 1e-6).float().mean())
    return {
        "left_episode_macro_speed_mae": float(np.mean(errors)),
        "correction_speed_mae": correction_error,
        "old_left_correction_rate": old_changes,
        "validation_stop_corrections": int(stops.sum()),
        "missed_stop_rate": missed,
        "selection_score": float(
            np.mean(errors) + 2 * correction_error + 0.5 * old_changes + 2 * missed
        ),
    }


def evaluate(model, dataset, values):
    model.eval()
    desired, choices, indices = [], [], []
    with torch.inference_mode():
        for images, rows in DataLoader(dataset, batch_size=64):
            _, source, logits = left_outputs(
                model, images.to("mps"), values["context"][rows].to("mps")
            )
            decoded = model.decode_left(source, logits)
            target = torch.where(decoded[:, 2] >= 0, 0.0, decoded[:, 1].clamp(0, 1))
            desired.append(target.cpu())
            choices.append(logits.argmax(1).cpu())
            indices.append(rows)
    return score_predictions(torch.cat(desired), torch.cat(choices), torch.cat(indices), values)


def fit(args):
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(853)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for left visual CNN adaptation")
    plan = read(args.plan)
    settings = plan["pixel_left"]
    target_protocol_path = Path(settings["target_protocol"])
    target_protocol = read(target_protocol_path)
    entries = target_protocol["episodes"]
    verify_holdout(entries, plan)
    target_path = target_protocol_path.parent / "frozen-features.npz"
    assert (
        digest(target_path)
        == target_protocol["residual_left_retention_training"]["feature_cache_sha256"]
    )
    initial_path = Path(settings["initial_checkpoint"])
    initial_protocol = read(initial_path.parent / "protocol.json")
    verify_holdout(initial_protocol["episodes"], plan)
    ancestors = []
    path = initial_path.parent / "protocol.json"
    while str(path) not in ancestors:
        ancestors.append(str(path))
        ancestor = read(path)
        verify_holdout(ancestor["episodes"], plan)
        if not ancestor.get("ancestor_protocol"):
            break
        path = Path(ancestor["ancestor_protocol"])
    args.output.mkdir(exist_ok=False)
    archive = np.load(target_path, allow_pickle=False)
    keys = [
        "source_left",
        "teacher_logits",
        "teacher_choices",
        "correction_mask",
        "labels",
        "expected",
        "new",
        "episode_ids",
        "commands",
    ]
    values = {}
    for split in ("train", "validation"):
        values[split] = {key: torch.from_numpy(archive[split + "_" + key].copy()) for key in keys}
        values[split]["context"] = torch.from_numpy(archive[split + "_features"][:, 384:].copy())
    records = prepare_pixel_cache(entries, args.output / "pixel-cache")
    datasets = {
        split: StreamedLeftSamples(records, split, values[split]["commands"].numpy())
        for split in values
    }
    model = traffic_model_from_saved(
        torch.load(initial_path, map_location="cpu", weights_only=True)
    ).eval()
    model.requires_grad_(False)
    model.left_vision.requires_grad_(True)
    model.left_gate.requires_grad_(True)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    model.to("mps")
    auxiliary = nn.Sequential(nn.Linear(385, 64), nn.ELU(), nn.Linear(64, 1)).to("mps")
    auxiliary_before = {
        key: value.detach().cpu().clone() for key, value in auxiliary.state_dict().items()
    }
    source_paths = [Path(__file__)] + [
        Path(__file__).with_name(name)
        for name in (
            "city_pixel_cache.py",
            "city_residual_left.py",
            "city_maneuver_vision.py",
            "city_multiview.py",
            "city_dual.py",
            "city_policy.py",
            "city_navigation.py",
            "train_city.py",
            "train_city_context_retention.py",
            "train_city_left_stops.py",
        )
    ]
    (args.output / "source").mkdir()
    for path in source_paths:
        shutil.copyfile(path, args.output / "source" / path.name)
    info = {
        **settings,
        "target_protocol_sha256": digest(target_protocol_path),
        "source_target_cache_sha256": digest(target_path),
        "pixel_manifest_sha256": digest(args.output / "pixel-cache/manifest.json"),
        "validation_not_used_for_gradient_updates": True,
        "training_only_stop_auxiliary": {
            "inputs": "RGB feature history and speed; no navigation",
            "weight": settings["stop_auxiliary_weight"],
            "exported": False,
        },
    }
    protocol = {
        "task": "Left visual CNN adaptation with fixed forward/right perception and steering",
        "architecture": type(model).__name__,
        "episodes": entries,
        "holdout_plan": plan,
        "initial_checkpoint": str(initial_path),
        "initial_checkpoint_sha256": digest(initial_path),
        "ancestor_protocol": str(initial_path.parent / "protocol.json"),
        "verified_ancestor_protocols": ancestors,
        "epochs": settings["epochs"],
        "seed": 853,
        "training_device": "MPS streamed RGB",
        "camera_views": target_protocol["camera_views"],
        "camera_preprocessing": target_protocol["camera_preprocessing"],
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {"forward": True, "left": True, "right": False},
        "vision_frozen": False,
        "visual_encoders_frozen": ["vision"],
        "trainable_modules": ["left_vision", "left_gate"],
        "trainable_maneuvers": ["left"],
        "all_original_maneuver_heads_frozen": True,
        "sample_counts": target_protocol["sample_counts"],
        "left_pixel_retention_training": info,
        "selection": "Macro speed error +2 correction error +.5 replay changes +2 missed stops",
        "source_sha256": {str(path): digest(path) for path in source_paths},
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    train = values["train"]
    indices = torch.from_numpy(datasets["train"].indices)
    sampling_weights = torch.where(
        train["correction_mask"][indices], float(settings["correction_sampling_boost"]), 1.0
    )
    sampler = WeightedRandomSampler(sampling_weights, len(indices), replacement=True)
    loader = DataLoader(datasets["train"], batch_size=settings["batch_size"], sampler=sampler)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.left_vision.parameters(), "lr": settings["vision_learning_rate"]},
            {"params": model.left_gate.parameters(), "lr": settings["head_learning_rate"]},
            {"params": auxiliary.parameters(), "lr": settings["head_learning_rate"]},
        ],
        weight_decay=0,
    )
    history, best = [], float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        epoch_started = time.perf_counter()
        model.train()
        auxiliary.train()
        losses = []
        for images, rows in loader:
            optimizer.zero_grad(set_to_none=True)
            context = train["context"][rows].to("mps")
            visual, source, logits = left_outputs(model, images.to("mps"), context)
            corrected = train["correction_mask"][rows].to("mps")
            labels = train["labels"][rows].to("mps")
            actor = retention_loss(
                logits,
                train["teacher_logits"][rows].to("mps"),
                labels,
                corrected,
                settings["correction_loss_weight"],
                settings["stop_correction_multiplier"],
            )
            old_source = train["source_left"][rows].to("mps")
            base = F.smooth_l1_loss(source[:, 1], old_source[:, 1])
            base += F.binary_cross_entropy_with_logits(source[:, 2], old_source[:, 2].sigmoid())
            stop_target = (train["expected"][rows] <= 1e-6).float().to("mps")
            stop_logits = auxiliary(torch.cat([visual, context[:, :1]], dim=1)).flatten()
            stop = F.binary_cross_entropy_with_logits(stop_logits, stop_target)
            loss = (
                actor
                + settings["base_retention_weight"] * base
                + settings["stop_auxiliary_weight"] * stop
            )
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite visual CNN loss; preserve the failed attempt")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad] + list(auxiliary.parameters()), 5
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, datasets["validation"], values["validation"])
        item = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "epoch_seconds": time.perf_counter() - epoch_started,
            **metrics,
        }
        history.append(item)
        print(json.dumps(item), flush=True)
        saved = {
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "architecture": type(model).__name__,
            "traffic_navigation_used": True,
            "epoch": epoch,
            "validation": metrics,
        }
        if metrics["selection_score"] < best:
            best = metrics["selection_score"]
            torch.save(saved, args.output / "best.pt")
        if epoch % 4 == 0 or epoch == settings["epochs"]:
            torch.save(saved, args.output / f"epoch-{epoch}.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    after = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    assert all(
        torch.equal(value, before[key])
        for key, value in after.items()
        if not key.startswith(("left_vision.", "left_gate."))
    )
    visual_delta = max(
        float((value - before[key]).abs().max())
        for key, value in after.items()
        if key.startswith("left_vision.")
    )
    assert visual_delta > 0
    torch.save(
        {key: value.detach().cpu() for key, value in auxiliary.state_dict().items()},
        args.output / "training-only-stop-auxiliary.pt",
    )
    assert any(
        not torch.equal(value.detach().cpu(), auxiliary_before[key])
        for key, value in auxiliary.state_dict().items()
    )
    result = {
        "seconds": time.perf_counter() - started,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_validation_score": best,
        "max_left_visual_weight_change": visual_delta,
        "forward_right_visual_weights_unchanged": True,
        "all_maneuver_head_weights_unchanged": True,
        "trained_modules": ["left_vision", "left_gate"],
        "auxiliary_exported": False,
        "left_training_frames": len(datasets["train"]),
        "left_validation_frames": len(datasets["validation"]),
    }
    (args.output / "training.json").write_text(json.dumps(result, indent=2) + "\n")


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
