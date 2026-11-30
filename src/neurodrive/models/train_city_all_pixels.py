"""Fine-tune all traffic CNN perception and maneuver heads from complete replay targets."""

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

from neurodrive.models.city_pixel_cache import StreamedLeftSamples, digest
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_all_continuous import actor_loss
from neurodrive.models.train_city_context_retention import traffic_model_from_saved


def read(path):
    return json.loads(path.read_text())


def all_outputs(model, images, context, commands):
    """Evaluate only the selected encoder, preserving the native per-maneuver function."""
    visual = images.new_zeros((len(images), 384))
    for use_left, encoder in ((True, model.left_vision), (False, model.vision)):
        rows = torch.nonzero((commands == 1) == use_left, as_tuple=False).flatten()
        if not len(rows):
            continue
        selected = rows.to(images.device)
        encoded = encoder(images.index_select(0, selected).reshape(-1, 15, 64, 128))
        visual = visual.index_copy(0, selected, encoded.reshape(len(rows), 384))
    features = torch.cat([visual, context], dim=1)
    return visual, model.heads_from_features(features, commands.to(images.device))


def score_predictions(desired, rows, values):
    expected = values["expected"][rows]
    error = (desired - expected).abs()
    ids = values["episode_ids"][rows]
    commands = values["commands"][rows]
    corrected = values["correction"][rows]
    stopped = values["stop"][rows] > 0.5
    episodes = [float(error[ids == index].mean()) for index in ids.unique().tolist()]
    maneuvers = {
        name: float(error[commands == index].mean())
        for index, name in enumerate(("forward", "left", "right"))
    }
    missed = float((desired[stopped] > 1e-6).float().mean())
    false_stop = float((desired[~stopped] <= 1e-6).float().mean())
    correction_error = float(error[corrected].mean())
    return {
        "episode_macro_speed_mae": float(np.mean(episodes)),
        "maneuver_speed_mae": maneuvers,
        "correction_speed_mae": correction_error,
        "validation_stop_targets": int(stopped.sum()),
        "missed_stop_rate": missed,
        "false_stop_rate": false_stop,
        "selection_score": float(
            np.mean(episodes)
            + max(maneuvers.values())
            + 2 * correction_error
            + 2 * missed
            + 0.5 * false_stop
        ),
    }


def evaluate(model, dataset, values):
    model.eval()
    predictions, indices = [], []
    with torch.inference_mode():
        for images, rows in DataLoader(dataset, batch_size=64):
            _, raw = all_outputs(
                model, images.to("mps"), values["context"][rows].to("mps"), values["commands"][rows]
            )
            desired = torch.where(raw[:, 2] >= 0, 0.0, raw[:, 1].clamp(0, 1))
            predictions.append(desired.cpu())
            indices.append(rows)
    return score_predictions(torch.cat(predictions), torch.cat(indices), values)


def fit(args):
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(863)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for full traffic CNN training")
    plan = read(args.plan)
    settings = plan["all_pixels"]
    target_protocol_path = Path(settings["target_protocol"])
    target_protocol = read(target_protocol_path)
    target_path = target_protocol_path.parent / "frozen-features.npz"
    assert digest(target_path) == target_protocol["all_continuous_training"]["feature_cache_sha256"]
    entries = target_protocol["episodes"]
    verify_holdout(entries, plan)
    initial_path = Path(settings["initial_checkpoint"])
    ancestors = []
    path = initial_path.parent / "protocol.json"
    while str(path) not in ancestors:
        ancestors.append(str(path))
        parent = read(path)
        verify_holdout(parent["episodes"], plan)
        if not parent.get("ancestor_protocol"):
            break
        path = Path(parent["ancestor_protocol"])
    pixel_manifest = Path(settings["pixel_manifest"])
    records = read(pixel_manifest)
    assert len(records) == len(entries)
    for record, entry in zip(records, entries, strict=True):
        assert record["episode"] == entry["episode"] and record["split"] == entry["split"]
        assert record["retained_frames"] == entry["retained_frames"]
        assert digest(Path(record["pixel_file"])) == record["pixel_sha256"]
    cache = np.load(target_path, allow_pickle=False)
    values = {}
    for split in ("train", "validation"):
        fields = ("expected", "stop", "correction", "commands", "episode_ids", "new")
        values[split] = {key: torch.from_numpy(cache[split + "_" + key].copy()) for key in fields}
        values[split]["context"] = torch.from_numpy(cache[split + "_features"][:, 384:].copy())
    datasets = {
        split: StreamedLeftSamples(
            records, split, values[split]["commands"].numpy(), selected_command=None
        )
        for split in values
    }
    model = traffic_model_from_saved(
        torch.load(initial_path, map_location="cpu", weights_only=True)
    )
    model.requires_grad_(True)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    model.to("mps")
    auxiliary = nn.Sequential(nn.Linear(388, 64), nn.ELU(), nn.Linear(64, 1)).to("mps")
    train = values["train"]
    sampling = torch.where(train["correction"], float(settings["correction_sampling_boost"]), 1.0)
    stop_positive_weight = float(
        (sampling * (1 - train["stop"])).sum() / (sampling * train["stop"]).sum().clamp(min=1)
    )
    stop_positive_weight = min(max(stop_positive_weight, 1.0), 10.0)
    args.output.mkdir(exist_ok=False)
    sources = [Path(__file__)] + [
        Path(__file__).with_name(name)
        for name in (
            "city_pixel_cache.py",
            "city_maneuver_vision.py",
            "city_multiview.py",
            "city_dual.py",
            "city_policy.py",
            "city_navigation.py",
            "train_city.py",
            "train_city_all_continuous.py",
            "train_city_context_retention.py",
        )
    ]
    (args.output / "source").mkdir()
    for path in sources:
        shutil.copyfile(path, args.output / "source" / path.name)
    protocol = {
        "task": "Full traffic CNN fitting with complete all-maneuver continuous targets",
        "architecture": type(model).__name__,
        "episodes": entries,
        "holdout_plan": plan,
        "initial_checkpoint": str(initial_path),
        "initial_checkpoint_sha256": digest(initial_path),
        "ancestor_protocol": str(initial_path.parent / "protocol.json"),
        "verified_ancestor_protocols": ancestors,
        "camera_views": target_protocol["camera_views"],
        "camera_preprocessing": target_protocol["camera_preprocessing"],
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {"forward": True, "left": True, "right": False},
        "vision_frozen": False,
        "visual_encoders_frozen": [],
        "trainable_maneuvers": ["forward", "left", "right"],
        "trainable_modules": ["vision", "left_vision", "branches"],
        "epochs": settings["epochs"],
        "seed": 863,
        "training_device": "MPS full traffic CNN",
        "sample_counts": target_protocol["sample_counts"],
        "all_pixel_training": {
            **settings,
            "target_protocol_sha256": digest(target_protocol_path),
            "source_target_cache_sha256": digest(target_path),
            "pixel_manifest_sha256": digest(pixel_manifest),
            "stop_auxiliary_positive_weight": stop_positive_weight,
            "stop_auxiliary_inputs": "RGB features, speed and turn; no navigation",
            "auxiliary_exported": False,
            "validation_not_used_for_gradient_updates": True,
        },
        "selection": "Episode/worst-turn MAE +2 correction MAE +2 stop misses +.5 false stops",
        "source_sha256": {str(path): digest(path) for path in sources},
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    loader = DataLoader(
        datasets["train"],
        batch_size=settings["batch_size"],
        sampler=WeightedRandomSampler(sampling, len(sampling), replacement=True),
    )
    optimizer = torch.optim.AdamW(
        [
            {
                "params": list(model.vision.parameters()) + list(model.left_vision.parameters()),
                "lr": settings["vision_learning_rate"],
            },
            {"params": model.branches.parameters(), "lr": settings["head_learning_rate"]},
            {"params": auxiliary.parameters(), "lr": settings["head_learning_rate"]},
        ],
        weight_decay=0,
    )
    history, best = [], float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        epoch_start = time.perf_counter()
        model.train()
        auxiliary.train()
        losses = []
        for images, rows in loader:
            optimizer.zero_grad(set_to_none=True)
            commands = train["commands"][rows]
            context = train["context"][rows].to("mps")
            visual, prediction = all_outputs(model, images.to("mps"), context, commands)
            actor = actor_loss(
                prediction,
                train["expected"][rows].to("mps"),
                train["stop"][rows].to("mps"),
                train["correction"][rows].to("mps"),
                settings,
            )
            command_inputs = F.one_hot(commands, 3).float().to("mps")
            stop_logits = auxiliary(
                torch.cat([visual, context[:, :1], command_inputs], 1)
            ).flatten()
            stop = F.binary_cross_entropy_with_logits(
                stop_logits,
                train["stop"][rows].to("mps"),
                pos_weight=stop_logits.new_tensor(stop_positive_weight),
            )
            loss = actor + settings["stop_auxiliary_weight"] * stop
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite traffic CNN loss; retain failed attempt")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(auxiliary.parameters()), 5
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        metrics = evaluate(model, datasets["validation"], values["validation"])
        item = {
            "epoch": epoch,
            "loss": float(np.mean(losses)),
            "epoch_seconds": time.perf_counter() - epoch_start,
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
        if epoch % 2 == 0 or epoch == settings["epochs"]:
            torch.save(saved, args.output / f"epoch-{epoch}.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    after = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    changes = {
        name: max(
            float((value - before[key]).abs().max())
            for key, value in after.items()
            if key.startswith(name + ".")
        )
        for name in ("vision", "left_vision", "branches")
    }
    assert all(delta > 0 for delta in changes.values())
    torch.save(
        {key: value.detach().cpu() for key, value in auxiliary.state_dict().items()},
        args.output / "training-only-stop-auxiliary.pt",
    )
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "weight_changes": changes,
                "auxiliary_exported": False,
                "trained_maneuvers": ["forward", "left", "right"],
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
