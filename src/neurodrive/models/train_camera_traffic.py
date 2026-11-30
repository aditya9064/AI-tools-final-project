"""Fit camera traffic speed and stop heads; no steering teacher at inference."""

import argparse
import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from neurodrive.models.city_dual import CameraTrafficCNN, initialize_traffic
from neurodrive.models.city_multiview import (
    MULTIVIEW_PREPROCESSING,
    MultiViewTrafficCNN,
    initialize_multiview,
)
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_multiview import MultiViewSamples, prepare_multiview
from neurodrive.models.train_city_navigation import NavigationSamples, load_navigation_corpus


def evaluate(model, data, device, regression_only=False, side_cameras=False):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for image, speed, command, navigation, _ in DataLoader(
            (MultiViewSamples if side_cameras else NavigationSamples)(
                data, navigation_differences=True
            ),
            batch_size=64 if side_cameras else 128,
        ):
            predictions.append(
                model(
                    image.to(device),
                    speed.float().to(device),
                    command.to(device),
                    navigation.to(device),
                )
                .cpu()
                .numpy()
            )
    p = np.concatenate(predictions)
    actual = data["actions"][:, 1] < 0.01
    stopped = p[:, 2] >= 0
    tp = (actual & stopped).sum()
    precision = float(tp / max(1, stopped.sum()))
    recall = float(tp / max(1, actual.sum()))
    desired = np.clip(p[:, 1], 0, 1)
    if not regression_only:
        desired = np.where(stopped, 0, desired)
    episode_scores = []
    for episode in np.unique(data["episode"]):
        selected = data["episode"] == episode
        stopped_selected = selected & actual
        stopped_error = (
            float(abs(desired[stopped_selected]).mean()) if stopped_selected.any() else 0.0
        )
        episode_scores.append(
            float(abs(desired[selected] - data["actions"][selected, 1]).mean())
            + 0.3 * stopped_error
        )
    return {
        "stop_precision": precision,
        "stop_recall": recall,
        "stop_f1": 2 * precision * recall / max(1e-8, precision + recall),
        "speed_mae": float(abs(desired - data["actions"][:, 1]).mean()),
        "stopped_target_frames": int(actual.sum()),
        "stopped_target_mae": float(abs(desired[actual]).mean()) if actual.any() else 0.0,
        "episode_macro_speed_score": float(np.mean(episode_scores)),
    }


def disable_traffic_navigation(model):
    """Make the traffic predictor use visual history, speed and turn instruction only."""
    with torch.no_grad():
        for branch in model.branches:
            branch[0].weight[:, -50:].zero_()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--regression-only", action="store_true")
    p.add_argument("--side-cameras", action="store_true")
    p.add_argument("--traffic-no-navigation", action="store_true")
    p.add_argument("--occupancy-auxiliary", type=float, default=0.0)
    p.add_argument("--occupancy-motion", action="store_true")
    p.add_argument("--recovery-boost", type=float, default=0.0)
    p.add_argument("--vision-lr", type=float, default=0.0001)
    p.add_argument("--head-lr", type=float, default=0.0003)
    p.add_argument("--calibrated-boost", type=float, default=0.0)
    p.add_argument("--select-effective-speed", action="store_true")
    a = p.parse_args()
    if a.occupancy_auxiliary < 0 or (a.occupancy_auxiliary and not a.side_cameras):
        raise ValueError("Angular occupancy supervision requires three views and a positive weight")
    if a.occupancy_motion and not a.occupancy_auxiliary:
        raise ValueError("Motion supervision requires the occupancy auxiliary")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    training_lock = (a.output.parent / "training.lock").open("a")
    fcntl.flock(training_lock, fcntl.LOCK_EX)
    a.output.mkdir(parents=True, exist_ok=False)
    source = a.output / "source"
    source.mkdir()
    paths = [
        Path(__file__),
        Path(__file__).with_name("city_dual.py"),
        Path(__file__).with_name("train_city_navigation.py"),
        Path(__file__).with_name("city_navigation.py"),
        Path(__file__).with_name("city_policy.py"),
        Path(__file__).with_name("train_city.py"),
    ]
    if a.side_cameras:
        paths += [
            Path(__file__).with_name("city_multiview.py"),
            Path(__file__).with_name("train_city_multiview.py"),
        ]
    if a.occupancy_auxiliary:
        paths.append(Path(__file__).with_name("traffic_occupancy.py"))
    for path in paths:
        shutil.copyfile(path, source / path.name)
    torch.set_num_threads(4)
    torch.manual_seed(413)
    torch.use_deterministic_algorithms(True)
    data, episodes = load_navigation_corpus(a.data)
    if a.side_cameras:
        prepare_multiview(data, episodes)
    plan = json.loads(a.plan.read_text())
    verify_holdout(episodes, plan)
    parent = a.init.parent / "protocol.json"
    verify_holdout(json.loads(parent.read_text())["episodes"], plan)
    device = "mps"
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS training unavailable")
    model = MultiViewTrafficCNN() if a.side_cameras else CameraTrafficCNN()
    initial = torch.load(a.init, map_location="cpu", weights_only=True)
    if a.side_cameras:
        initialize_multiview(model, initial)
    elif initial.get("architecture") == "CameraTrafficCNN":
        model.load_state_dict(initial["state_dict"])
    else:
        initialize_traffic(model, initial)
    if a.traffic_no_navigation:
        disable_traffic_navigation(model)
    model.to(device)
    auxiliary = None
    if a.occupancy_auxiliary:
        from neurodrive.models.traffic_occupancy import OccupancyAuxiliary

        auxiliary = OccupancyAuxiliary(model, motion=a.occupancy_motion).to(device)
    opt = torch.optim.AdamW(
        [
            {"params": model.vision.parameters(), "lr": a.vision_lr},
            {"params": model.branches.parameters(), "lr": a.head_lr},
        ]
        + ([{"params": auxiliary.head.parameters(), "lr": a.head_lr}] if auxiliary else []),
        weight_decay=0.00005,
    )
    actions = data["train"]["actions"]
    weights = 1 + 3 * (actions[:, 1] < 0.8) + 5 * (actions[:, 1] < 0.01)
    recovery_errors = []
    calibrated_frames = []
    occupancy_targets = []
    motion_targets = []
    occupancy_sources = {}
    for entry in episodes:
        if entry["split"] != "train":
            continue
        rows = [
            json.loads(line)
            for line in (Path(entry["episode"]) / "samples.jsonl").read_text().splitlines()
        ]
        recovery_errors += [
            abs(row["learner_action"][1] - row["expert_action"][1])
            if row.get("learner_action") is not None
            else 0.0
            for row in rows[: entry["retained_frames"]]
        ]
        calibrated_frames += [
            entry["manifest"].get("calibrated_training_ego_dynamics", False)
        ] * entry["retained_frames"]
        if auxiliary:
            from neurodrive.models.traffic_occupancy import (
                angular_occupancy,
                angular_occupancy_and_motion,
            )

            for row in rows[: entry["retained_frames"]]:
                if a.occupancy_motion:
                    occupancy, motion = angular_occupancy_and_motion(row)
                    occupancy_targets.append(occupancy)
                    motion_targets.append(motion)
                else:
                    occupancy_targets.append(angular_occupancy(row))
            label_file = Path(entry["episode"]) / "samples.jsonl"
            occupancy_sources[str(label_file)] = hashlib.sha256(label_file.read_bytes()).hexdigest()
    recovery_errors = np.asarray(recovery_errors)
    if recovery_errors.shape != weights.shape:
        raise ValueError("Recovery labels and camera samples differ")
    weights = weights + a.recovery_boost * (recovery_errors > 0.25)
    weights = weights + a.calibrated_boost * np.asarray(calibrated_frames)
    samples = (MultiViewSamples if a.side_cameras else NavigationSamples)(
        data["train"], stop_margin=0.1, navigation_differences=True
    )
    occupancy_digest = None
    if auxiliary:
        from neurodrive.models.traffic_occupancy import OccupancySamples

        targets = np.asarray(occupancy_targets, dtype=np.float32)
        motions = np.asarray(motion_targets, dtype=np.float32) if a.occupancy_motion else None
        samples = OccupancySamples(samples, targets, motions)
        np.savez_compressed(
            a.output / "occupancy-targets.npz",
            targets=targets,
            **({"motion_targets": motions} if motions is not None else {}),
        )
        occupancy_digest = hashlib.sha256(
            (a.output / "occupancy-targets.npz").read_bytes()
        ).hexdigest()
    loader = DataLoader(
        samples,
        batch_size=32 if a.side_cameras else 64,
        sampler=WeightedRandomSampler(
            torch.from_numpy(weights.astype(float)),
            len(weights),
            generator=torch.Generator().manual_seed(413),
        ),
    )
    protocol = {
        "task": "Camera CNN traffic speed/stop training; no standalone driving claim",
        "architecture": type(model).__name__,
        "camera_views": ["front", "left", "right"] if a.side_cameras else ["front"],
        "traffic_navigation_used": not a.traffic_no_navigation,
        "training_only_occupancy_auxiliary": {
            "weight": a.occupancy_auxiliary,
            "positive_cell_weight": 12,
            "motion_supervision": a.occupancy_motion,
            "motion_scale_m_s": 15.0 if a.occupancy_motion else None,
            "motion_weight_relative_to_occupancy": 0.5 if a.occupancy_motion else None,
            "motion_target_scope": (
                "Current relative radial/tangential velocity; ego velocity approximated "
                "from heading and speed; no future or optical-flow labels"
            ),
            "targets_sha256": occupancy_digest,
            "source_samples_sha256": occupancy_sources,
            "source": "Current pre-action recorded NPC centers; no future motion",
            "grid": "Nearest center per angular sector; 6 sectors x5 radial bands per view",
            "mounted_camera_fov_degrees": [65, 90, 90],
            "limitations": (
                "Approximate center occupancy; occlusion and vertical visibility not modeled"
            ),
            "export": "Auxiliary head discarded; driving weights receive RGB observations only",
        },
        "camera_preprocessing": MULTIVIEW_PREPROCESSING if a.side_cameras else None,
        "episodes": episodes,
        "sample_counts": {s: len(d["images"]) for s, d in data.items()},
        "holdout_plan": plan,
        "ancestor_protocol": str(parent),
        "initial_checkpoint": str(a.init),
        "initial_checkpoint_sha256": hashlib.sha256(a.init.read_bytes()).hexdigest(),
        "epochs": a.epochs,
        "seed": 413,
        "training_device": device,
        "stop_logit_threshold": 0,
        "selection": "episode-macro effective-speed MAE + .3 stopped-target MAE"
        if a.select_effective_speed
        else "validation speed MAE + .3 stopped-target MAE"
        if a.regression_only
        else "1 - validation stop F1 + .2 speed MAE",
        "augmentation": "brightness only; no geometric reflection",
        "regression_only": a.regression_only,
        "recovery_disagreement_boost": a.recovery_boost,
        "hard_longitudinal_recovery_frames": int((recovery_errors > 0.25).sum()),
        "vision_learning_rate": a.vision_lr,
        "head_learning_rate": a.head_lr,
        "calibrated_reference_sampling_boost": a.calibrated_boost,
        "calibrated_training_frames": int(np.sum(calibrated_frames)),
        "source_sha256": {str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
    }
    (a.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    history = []
    best = float("inf")
    started = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        occupancy_losses = []
        motion_losses = []
        for batch in loader:
            image, speed, command, navigation, target = batch[:5]
            opt.zero_grad(set_to_none=True)
            image = (image + (torch.rand(()) - 0.5) * 0.08).clamp(-0.5, 0.5)
            if a.traffic_no_navigation:
                navigation = torch.zeros_like(navigation)
            prediction = (auxiliary if auxiliary else model)(
                image.to(device),
                speed.float().to(device),
                command.to(device),
                navigation.to(device),
            )
            pred = prediction[0] if auxiliary else prediction
            target = target.to(device)
            loss = torch.nn.functional.smooth_l1_loss(pred[:, 1], target[:, 1], beta=0.2)
            if not a.regression_only:
                loss = 0.4 * loss + torch.nn.functional.binary_cross_entropy_with_logits(
                    pred[:, 2], (target[:, 1] < 0.01).float()
                )
            if auxiliary:
                occupancy_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    prediction[1],
                    batch[5].to(device),
                    pos_weight=torch.tensor(12.0, device=device),
                )
                loss = loss + a.occupancy_auxiliary * occupancy_loss
                occupancy_losses.append(float(occupancy_loss.detach()))
                if a.occupancy_motion:
                    mask = batch[5].to(device).unsqueeze(-1)
                    motion_loss = (
                        torch.nn.functional.smooth_l1_loss(
                            prediction[2],
                            batch[6].to(device),
                            reduction="none",
                            beta=0.2,
                        )
                        * mask
                    ).sum() / (2 * mask.sum().clamp(min=1))
                    loss = loss + a.occupancy_auxiliary * 0.5 * motion_loss
                    motion_losses.append(float(motion_loss.detach()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(float(loss.detach()))
        metrics = evaluate(model, data["validation"], device, a.regression_only, a.side_cameras)
        if a.traffic_no_navigation:
            assert all(
                torch.count_nonzero(branch[0].weight[:, -50:]) == 0 for branch in model.branches
            )
        row = {"epoch": epoch, "loss": float(np.mean(losses)), **metrics}
        if auxiliary:
            row["training_occupancy_loss"] = float(np.mean(occupancy_losses))
            if a.occupancy_motion:
                row["training_motion_loss"] = float(np.mean(motion_losses))
        print(json.dumps(row), flush=True)
        history.append(row)
        score = (
            metrics["episode_macro_speed_score"]
            if a.select_effective_speed
            else metrics["speed_mae"] + 0.3 * metrics["stopped_target_mae"]
            if a.regression_only
            else 1 - metrics["stop_f1"] + 0.2 * metrics["speed_mae"]
        )
        saved = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "architecture": type(model).__name__,
            "epoch": epoch,
            "validation": metrics,
            "regression_only": a.regression_only,
            "traffic_navigation_used": not a.traffic_no_navigation,
        }
        if score < best:
            best = score
            torch.save(saved, a.output / "best.pt")
            if auxiliary:
                torch.save(
                    auxiliary.head.state_dict(), a.output / "training-only-auxiliary-head.pt"
                )
        if epoch in {5, 10, 15, a.epochs}:
            torch.save(saved, a.output / f"epoch-{epoch}.pt")
        (a.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (a.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "training_device": device,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
            },
            indent=2,
        )
        + "\n"
    )
    training_lock.close()


if __name__ == "__main__":
    main()
