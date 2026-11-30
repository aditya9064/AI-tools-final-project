"""Fit traffic heads with causal navigation and fixed ancestor-policy replay."""

import argparse
import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from neurodrive.models.city_maneuver_vision import (
    ContextManeuverVisionTrafficCNN,
    DiscreteLeftManeuverVisionTrafficCNN,
    ManeuverVisionTrafficCNN,
    WideAllManeuverVisionTrafficCNN,
    WideContextManeuverVisionTrafficCNN,
)
from neurodrive.models.city_multiview import MULTIVIEW_PREPROCESSING, MultiViewTrafficCNN
from neurodrive.models.city_residual_left import ResidualLeftManeuverVisionTrafficCNN
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_multiview import MultiViewSamples, prepare_multiview
from neurodrive.models.train_city_navigation import load_navigation_corpus
from neurodrive.models.train_city_retention import (
    head_prediction,
    retention_loss,
    validation_metrics,
)
from neurodrive.models.train_city_retention_pixels import (
    forecast_correction_mask,
    replay_sampling_exclusions,
)


def traffic_model_from_saved(saved):
    cls = {
        "ManeuverVisionTrafficCNN": ManeuverVisionTrafficCNN,
        "ContextManeuverVisionTrafficCNN": ContextManeuverVisionTrafficCNN,
        "WideContextManeuverVisionTrafficCNN": WideContextManeuverVisionTrafficCNN,
        "DiscreteLeftManeuverVisionTrafficCNN": DiscreteLeftManeuverVisionTrafficCNN,
        "ResidualLeftManeuverVisionTrafficCNN": ResidualLeftManeuverVisionTrafficCNN,
        "WideAllManeuverVisionTrafficCNN": WideAllManeuverVisionTrafficCNN,
    }.get(saved.get("architecture"), MultiViewTrafficCNN)
    model = cls()
    model.load_state_dict(saved["state_dict"])
    return model


def cached_runtime_features(model, images, speeds, commands, navigation):
    """Cache exactly the deployed maneuver features, including branch-specific inputs."""
    batch = len(images)
    views = images.reshape(batch * 3, 15, 64, 128)
    visual = model.vision(views).reshape(batch, 384)
    if isinstance(model, ManeuverVisionTrafficCNN):
        left = model.left_vision(views).reshape(batch, 384)
        use_left = (commands == 1).reshape(-1, 1)
        visual = torch.where(use_left, left, visual)
        navigation = torch.where(
            model.navigation_enabled(commands).reshape(-1, 1),
            navigation,
            torch.zeros_like(navigation),
        )
    return torch.cat([visual, speeds.float().reshape(-1, 1) / 30, navigation.float()], dim=1)


def configure_maneuver_training(model, names):
    mapping = {"forward": 0, "left": 1, "right": 2}
    if not names or any(name not in mapping for name in names):
        raise ValueError("Specify forward, left or right training maneuvers")
    selected = sorted({mapping[name] for name in names})
    for index, branch in enumerate(model.branches):
        branch.requires_grad_(index in selected)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--replay-teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--replay-weight", type=float, default=2.0)
    parser.add_argument("--priority-boost", type=float, default=1.0)
    parser.add_argument("--train-maneuvers", default="forward,left,right")
    parser.add_argument("--forward-navigation", action="store_true")
    args = parser.parse_args()
    with (args.output.parent / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args)


def fit(args):
    args.output.mkdir(exist_ok=False)
    if not np.isfinite(args.priority_boost) or args.priority_boost <= 0:
        raise ValueError("Priority sampling boost must be positive and finite")
    torch.set_num_threads(4)
    torch.manual_seed(517)
    torch.use_deterministic_algorithms(True)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS required for frozen RGB feature extraction")
    started = time.perf_counter()
    data, entries = load_navigation_corpus(args.data)
    prepare_multiview(data, entries)
    plan = json.loads(args.plan.read_text())
    verify_holdout(entries, plan)
    parents = []
    parent = args.init.parent / "protocol.json"
    while parent and str(parent) not in parents:
        parents.append(str(parent))
        prior = json.loads(parent.read_text())
        verify_holdout(prior["episodes"], plan)
        parent = Path(prior["ancestor_protocol"]) if prior.get("ancestor_protocol") else None
    if str(args.replay_teacher.parent / "protocol.json") not in parents:
        raise ValueError("Replay teacher must be a verified training ancestor")
    teacher_sha = hashlib.sha256(args.replay_teacher.read_bytes()).hexdigest()
    teacher_saved = torch.load(args.replay_teacher, map_location="cpu", weights_only=True)
    teacher_navigation = teacher_saved.get("traffic_navigation_used")
    if type(teacher_navigation) is not bool:
        raise ValueError("Replay teacher must declare its navigation inputs")
    teacher = traffic_model_from_saved(teacher_saved)
    teacher.to("mps").eval()
    initial_sha = hashlib.sha256(args.init.read_bytes()).hexdigest()
    initial = torch.load(args.init, map_location="cpu", weights_only=True)
    model = traffic_model_from_saved(initial)
    if args.forward_navigation:
        if type(model) is not ManeuverVisionTrafficCNN:
            raise ValueError("Forward navigation extension requires an independent visual model")
        contextual = ContextManeuverVisionTrafficCNN()
        contextual.load_state_dict(model.state_dict())
        model = contextual
    independent = isinstance(model, ManeuverVisionTrafficCNN)
    forward_navigation = isinstance(model, ContextManeuverVisionTrafficCNN)
    if type(initial.get("traffic_navigation_used")) is not bool:
        raise ValueError("Initial checkpoint must declare its traffic navigation inputs")
    train_maneuvers = args.train_maneuvers.split(",")
    train_ids = configure_maneuver_training(model, train_maneuvers)
    frozen_heads = {
        index: {key: value.clone() for key, value in branch.state_dict().items()}
        for index, branch in enumerate(model.branches)
        if index not in train_ids
    }
    visual_names = ("vision", "left_vision") if independent else ("vision",)
    for name in visual_names:
        getattr(model, name).requires_grad_(False)
    before = {
        name: {key: value.clone() for key, value in getattr(model, name).state_dict().items()}
        for name in visual_names
    }
    before_heads = [
        {key: value.clone() for key, value in b.state_dict().items()} for b in model.branches
    ]
    before_navigation = [branch[0].weight[:, -50:].detach().clone() for branch in model.branches]
    sources = [
        Path(__file__),
        *[
            Path(__file__).with_name(n)
            for n in (
                "city_multiview.py",
                "city_maneuver_vision.py",
                "city_dual.py",
                "city_policy.py",
                "city_navigation.py",
                "train_city.py",
                "train_city_navigation.py",
                "train_city_multiview.py",
                "train_city_retention.py",
                "train_city_retention_pixels.py",
            )
        ],
    ]
    (args.output / "source").mkdir()
    for p in sources:
        shutil.copyfile(p, args.output / "source" / p.name)
    cached = {}
    previous = {}
    model.to("mps").eval()
    with torch.inference_mode():
        for split, values in data.items():
            vectors, teacher_predictions = [], []
            for image, speed, command, navigation, _ in DataLoader(
                MultiViewSamples(values), batch_size=64
            ):
                teacher_predictions.append(
                    teacher(
                        image.to("mps"),
                        speed.float().to("mps"),
                        command.to("mps"),
                        (navigation if teacher_navigation else torch.zeros_like(navigation)).to(
                            "mps"
                        ),
                    ).cpu()
                )
                vectors.append(
                    cached_runtime_features(
                        model,
                        image.to("mps"),
                        speed.float().to("mps"),
                        command.to("mps"),
                        navigation.float().to("mps"),
                    ).cpu()
                )
            cached[split] = torch.cat(vectors)
            previous[split] = torch.cat(teacher_predictions)
    model.cpu()
    teacher.cpu()
    del teacher
    # Release the pixel corpus before fitting the small heads; preserve all original archives.
    for values in data.values():
        for key in ["images", "left_images", "right_images"]:
            del values[key]
    features = {s: v.clone() for s, v in cached.items()}
    commands = {s: torch.from_numpy(v["commands"].astype(np.int64)) for s, v in data.items()}
    masks = {s: forecast_correction_mask(entries, s) for s in data}
    cache_path = args.output / "frozen-features.npz"
    np.savez_compressed(
        cache_path,
        **{
            f"{s}_{key}": value
            for s in data
            for key, value in {
                "features": features[s].numpy(),
                "previous": previous[s].numpy(),
                "correction": masks[s],
                "commands": commands[s].numpy(),
                "target_speed_fraction": data[s]["actions"][:, 1],
            }.items()
        },
    )
    protocol = {
        "task": "Learn constant-command junction decisions with RGB and causal navigation history",
        "architecture": type(model).__name__,
        "camera_views": ["front", "left", "right"],
        "camera_preprocessing": MULTIVIEW_PREPROCESSING,
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {
            "forward": not independent or forward_navigation,
            "left": True,
            "right": not independent,
        },
        "episodes": entries,
        "holdout_plan": plan,
        "ancestor_protocol": str(args.init.parent / "protocol.json"),
        "verified_ancestor_protocols": parents,
        "initial_checkpoint": str(args.init),
        "initial_checkpoint_sha256": initial_sha,
        "epochs": args.epochs,
        "seed": 517,
        "head_learning_rate": args.lr,
        "training_device": "CPU heads on cached MPS RGB features and causal navigation",
        "vision_frozen": True,
        "visual_encoders_frozen": list(visual_names),
        "nonleft_navigation_ignored": independent and not forward_navigation,
        "trainable_maneuvers": train_maneuvers,
        "retention": {
            "replay_weight": args.replay_weight,
            "old_targets": "Fixed declared replay-teacher CNN speed and soft stop",
            "replay_teacher_checkpoint": str(args.replay_teacher),
            "replay_teacher_sha256": teacher_sha,
            "new_targets": (
                "Episode-declared expert labels; explicitly forecast-filtered unsafe or "
                "unlabeled training states use fixed replay-teacher targets"
            ),
            "new_stop_positive_weight": 4,
            "new_overspeed_loss_weight": 3,
            "priority_episode_sampling_boost": args.priority_boost,
            "excluded_replay_routes": plan.get("training_replay_exclude_routes", []),
            "feature_cache_sha256": hashlib.sha256(cache_path.read_bytes()).hexdigest(),
            "validation_cache_not_used_for_gradient_updates": True,
            "export": "Single CNN; initial teacher and caches absent at runtime",
        },
        "selection": "New validation episode-macro speed+.3 stopped MAE +2 replay policy MAE",
        "sample_counts": {s: len(v) for s, v in features.items()},
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    opt = torch.optim.AdamW(model.branches.parameters(), lr=args.lr, weight_decay=0.00005)
    target = torch.from_numpy(data["train"]["actions"][:, 1])
    correction = torch.from_numpy(masks["train"])
    weights = torch.where(correction, 4.0, 1.0) * torch.where(
        correction & (target < 0.01), 4.0, 1.0
    )
    priority = torch.from_numpy(
        np.concatenate(
            [
                np.full(entry["retained_frames"], "-priority-" in Path(entry["episode"]).name)
                for entry in entries
                if entry["split"] == "train"
            ]
        )
    )
    weights *= torch.where(priority, args.priority_boost, 1.0)
    weights *= torch.isin(commands["train"], torch.tensor(train_ids))
    excluded_replay = replay_sampling_exclusions(
        entries, "train", plan.get("training_replay_exclude_routes", [])
    )
    weights *= ~torch.from_numpy(excluded_replay)
    if not weights.any():
        raise ValueError("No training samples for selected maneuvers")
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        losses = []
        order = torch.multinomial(weights, len(weights), replacement=True)
        for indices in order.split(128):
            opt.zero_grad(set_to_none=True)
            pred = head_prediction(
                model.branches, features["train"][indices], commands["train"][indices]
            )
            loss = retention_loss(
                pred,
                target[indices],
                previous["train"][indices],
                correction[indices],
                args.replay_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.branches.parameters(), 5)
            opt.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            pred = head_prediction(model.branches, features["validation"], commands["validation"])
        metrics = validation_metrics(
            pred.numpy(), previous["validation"].numpy(), data["validation"], masks["validation"]
        )
        row = {"epoch": epoch, "loss": float(np.mean(losses)), **metrics}
        history.append(row)
        print(json.dumps(row), flush=True)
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
        if epoch % 20 == 0 or epoch == args.epochs:
            torch.save(saved, args.output / f"epoch-{epoch}.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    assert all(
        torch.equal(before[name][key], value)
        for name in visual_names
        for key, value in getattr(model, name).state_dict().items()
    )
    assert all(
        torch.equal(value, model.branches[index].state_dict()[key])
        for index, weights in frozen_heads.items()
        for key, value in weights.items()
    )
    assert any(torch.count_nonzero(b[0].weight[:, -50:]) > 0 for b in model.branches)
    navigation_delta = max(
        float((branch[0].weight[:, -50:].detach() - old).abs().max())
        for branch, old in zip(model.branches, before_navigation, strict=True)
    )
    if independent and 1 not in train_ids and not (forward_navigation and 0 in train_ids):
        assert navigation_delta == 0
    else:
        assert navigation_delta > 0
    head_delta = max(
        float((value - before_heads[index][key]).abs().max())
        for index in train_ids
        for key, value in model.branches[index].state_dict().items()
    )
    assert head_delta > 0
    assert hashlib.sha256(args.replay_teacher.read_bytes()).hexdigest() == teacher_sha
    assert hashlib.sha256(args.init.read_bytes()).hexdigest() == initial_sha
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "training_device": protocol["training_device"],
                "vision_weights_unchanged": True,
                "causal_navigation_weights_learned": navigation_delta > 0,
                "frozen_visual_encoders": list(visual_names),
                "max_trained_head_weight_change": head_delta,
                "max_navigation_weight_change": navigation_delta,
                "frozen_maneuver_heads_unchanged": True,
                "trained_maneuvers": train_maneuvers,
                "excluded_failed_policy_replay_observations": int(excluded_replay.sum()),
                "gradient_eligible_training_observations": int((weights > 0).sum()),
                "trainable_parameters": sum(
                    parameter.numel() for parameter in model.parameters() if parameter.requires_grad
                ),
                "parameters": sum(p.numel() for p in model.parameters()),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
