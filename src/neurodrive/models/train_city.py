"""Train a separate city CNN on whole episodes; final closed-loop tests stay untouched."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from neurodrive.models.city_policy import (
    CITY_PREPROCESSING,
    CITY_SPEED_PREPROCESSING,
    CITY_TEMPORAL_PREPROCESSING,
    COMMANDS,
    CityCNN,
    TemporalCityCNN,
    city_preprocess,
)


def target_speed_labels(speeds, rows, expert_speed=18.0):
    """Infer IDM-equivalent desired speed, preserving explicit training-only yield labels."""
    raw = np.asarray([r["expert_raw"][1] for r in rows])
    equilibrium = np.maximum(speeds, 0) / expert_speed
    targets = (np.clip(equilibrium**10 + raw, 0, 1) ** 0.1) * expert_speed / 18.0
    for i, row in enumerate(rows):
        label = row.get("target_speed_label_kmh")
        if label is not None:
            if not np.isfinite(label) or not 0 <= label <= 18:
                raise ValueError("Invalid training target speed")
            targets[i] = label / 18.0
    return targets.astype(np.float32)


def load_corpus(folder, control_mode="direct", include_supplement=True, teacher_prefixes=False):
    arrays = {"train": [], "validation": []}
    manifests = []
    paths = [p for p in folder.iterdir() if p.is_dir()]
    supplement = Path("data/city-learning/supplement")
    if include_supplement and supplement.exists():
        paths.extend(p for p in supplement.iterdir() if p.is_dir())
    for path in sorted(paths):
        m = json.loads((path / "episode.json").read_text())
        if m.get("required_training_control_mode", control_mode) != control_mode:
            raise ValueError("Relabeled city corpus requires explicit desired-speed supervision")
        if (
            m.get("samples_sha256")
            and hashlib.sha256((path / "samples.jsonl").read_bytes()).hexdigest()
            != m["samples_sha256"]
        ):
            raise ValueError(f"City label hash mismatch: {path}")
        if m["status"] != "complete":
            raise ValueError(f"Incomplete city data: {path}")
        recovery_prefix = (
            (m.get("training_mode") == "expert_annotated_learner" or teacher_prefixes)
            and m["outcome"] != "arrived"
            and m.get("frames", 0) > 120
            and not path.name.startswith("validation")
        )
        if m["outcome"] != "arrived" and not recovery_prefix:
            manifests.append({"episode": str(path), "split": "diagnostic_excluded", "manifest": m})
            continue
        if hashlib.sha256((path / "frames.npz").read_bytes()).hexdigest() != m["data_sha256"]:
            raise ValueError(f"City dataset hash mismatch: {path}")
        split = "validation" if path.name.startswith("validation") else "train"
        with np.load(path / "frames.npz", allow_pickle=False) as data:
            item = {
                "images": np.stack([city_preprocess(image) for image in data["images"]]),
                "actions": data["actions"].copy(),
                "speeds": data["speeds"].copy(),
                "commands": np.asarray([COMMANDS[c] for c in data["commands"]], dtype=np.int64),
                "episode": np.full(len(data["images"]), len(manifests), dtype=np.int64),
            }
        retained = len(item["images"]) - (40 if recovery_prefix else 0)
        item = {k: v[:retained] for k, v in item.items()}
        if control_mode == "target-speed":
            rows = [json.loads(row) for row in (path / "samples.jsonl").read_text().splitlines()][
                :retained
            ]
            # Invert the pinned IDM free-speed term (ACC_FACTOR=1, DELTA=10).
            # These expert actions supply labels, never runtime inputs.
            expert_speed = m.get("config", {}).get("target_speed_kmh", 18.0)
            item["actions"][:, 1] = target_speed_labels(item["speeds"], rows, expert_speed)
        rows = [json.loads(row) for row in (path / "samples.jsonl").read_text().splitlines()][
            :retained
        ]
        item["recovery_error"] = np.asarray(
            [
                abs(r["learner_action"][0] - r["expert_action"][0])
                if r.get("learner_action") is not None
                else 0.0
                for r in rows
            ],
            dtype=np.float32,
        )
        item["yield_supervision"] = np.asarray(
            [row.get("target_speed_label_kmh") == 0 for row in rows], dtype=np.float32
        )
        if not all(np.isfinite(v).all() for v in item.values()):
            raise ValueError("Nonfinite data.")
        arrays[split].append(item)
        manifests.append(
            {
                "episode": str(path),
                "split": split,
                "manifest": m,
                "retained_frames": retained,
                "excluded_terminal_decisions": 40 if recovery_prefix else 0,
                "failed_learner_prefix_only": recovery_prefix,
            }
        )
    return {
        s: {k: np.concatenate([v[k] for v in items]) for k in items[0]}
        for s, items in arrays.items()
    }, manifests


class CitySamples(Dataset):
    def __init__(self, data, augment, temporal=False, stop_margin=0):
        self.data = data
        self.augment = augment
        self.temporal = temporal
        self.stop_margin = stop_margin

    def __len__(self):
        return len(self.data["images"])

    def __getitem__(self, i):
        image = torch.from_numpy(self.data["images"][i].copy())
        if self.temporal:
            first = i
            while (
                first > max(0, i - 4) and self.data["episode"][first - 1] == self.data["episode"][i]
            ):
                first -= 1
            image = torch.from_numpy(
                np.concatenate(
                    [self.data["images"][max(first, i + offset)] for offset in [-4, -2, 0]], axis=0
                ).copy()
            )
        action = torch.from_numpy(self.data["actions"][i].copy())
        if self.stop_margin and action[1] < 0.01:
            action[1] = -self.stop_margin
        command = int(self.data["commands"][i])
        if self.augment:
            if torch.rand(()) < 0.5:
                image = image.flip(-1)
                action[0] = -action[0]
                command = {0: 0, 1: 2, 2: 1}[command]
            image = (image + (torch.rand(()) - 0.5) * 0.12).clamp(-0.5, 0.5)
        action[0] *= 4.0
        return image, float(self.data["speeds"][i]), command, action


def evaluate(model, data, target_speed=False):
    predictions = []
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        for images, speeds, commands, _ in DataLoader(
            CitySamples(data, False, isinstance(model, TemporalCityCNN)), batch_size=128
        ):
            predictions.append(
                model(images.to(device), speeds.float().to(device), commands.to(device))
                .cpu()
                .numpy()
            )
    predictions = np.concatenate(predictions)
    predictions[:, 0] /= 4
    predictions = np.clip(predictions, -1, 1)
    if target_speed:
        predictions[:, 1] = np.clip(predictions[:, 1], 0, 1)
    error = np.abs(predictions - data["actions"])
    per_episode = [float(error[data["episode"] == e, 0].mean()) for e in np.unique(data["episode"])]
    brake = data["actions"][:, 1] < -0.05
    stopped = data["actions"][:, 1] < 0.01 if target_speed else np.zeros(len(error), dtype=bool)
    return {
        "steer_mae": float(error[:, 0].mean()),
        "longitudinal_mae": float(error[:, 1].mean()),
        "episode_macro_steer_mae": float(np.mean(per_episode)),
        "braking_mae": float(error[brake, 1].mean()) if brake.any() else None,
        "braking_frames": int(brake.sum()),
        "stopped_target_mae": float(error[stopped, 1].mean()) if stopped.any() else None,
        "stopped_target_frames": int(stopped.sum()),
    }


def verify_holdout(manifests, plan):
    reserved = plan["reserved_final"]
    routes = {(r["map"], r["map_seed"]) for r in reserved}
    traffic = {r["traffic_seed"] for r in reserved}
    for episode in manifests:
        m = episode["manifest"]
        c = m.get("config", {})
        if (c.get("map"), c.get("seed")) in routes or m.get("traffic_seed") in traffic:
            raise ValueError(f"Reserved final scenario leaked into corpus: {episode['episode']}")


def run(
    data_dir,
    output,
    epochs=65,
    seed=71,
    control_mode="direct",
    initial=None,
    recovery_boost=0,
    include_supplement=True,
    teacher_prefixes=False,
    experiment_plan=None,
    temporal=False,
    device=None,
):
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.use_deterministic_algorithms(True)
    data, manifests = load_corpus(data_dir, control_mode, include_supplement, teacher_prefixes)
    plan = json.loads(experiment_plan.read_text()) if experiment_plan else None
    device = device or (plan.get("training_device", "cpu") if plan else "cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Requested Apple GPU is unavailable; select --device cpu explicitly")
    if plan:
        verify_holdout(manifests, plan)
    temporal = temporal or (
        plan is not None and plan.get("model_architecture") == "TemporalCityCNN"
    )
    stop_margin = plan.get("stop_training_margin", 0) if plan else 0
    if temporal and control_mode != "target-speed":
        raise ValueError("Temporal city training requires target-speed mode")
    model = TemporalCityCNN() if temporal else CityCNN()
    expanded_initial = False
    if initial is not None:
        previous = torch.load(initial, map_location="cpu", weights_only=True)
        state = previous["state_dict"]
        if temporal and state["vision.0.weight"].shape[1] == 3:
            state["vision.0.weight"] = state["vision.0.weight"].repeat(1, 3, 1, 1) / 3.0
            expanded_initial = True
        model.load_state_dict(state)
        if control_mode == "target-speed" and previous.get("control_mode", "direct") == "direct":
            with torch.no_grad():
                for branch in model.branches:
                    branch[-1].weight[1].zero_()
                    branch[-1].bias[1] = 1.0
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0001 if initial else 0.0005, weight_decay=0.00005
    )
    weights = np.ones(len(data["train"]["actions"]))
    weights += 2 * (np.abs(data["train"]["actions"][:, 0]) > 0.12)
    weights += 3 * (
        data["train"]["actions"][:, 1] < (0.8 if control_mode == "target-speed" else -0.05)
    )
    weights += recovery_boost * (data["train"]["recovery_error"] > 0.04)
    yield_boost = plan.get("yield_sampling_boost", 0) if plan else 0
    weights += yield_boost * data["train"]["yield_supervision"]
    loader = DataLoader(
        CitySamples(data["train"], True, temporal, stop_margin),
        batch_size=64,
        sampler=WeightedRandomSampler(
            torch.from_numpy(weights),
            len(weights),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        ),
    )
    protocol = {
        "task": "known Meridian city route; split by complete episode and traffic seed",
        "input_fields": [
            "RGB frames at t-0.4s,t-0.2s,t" if temporal else "RGB",
            "current_speed",
            "navigation_instruction",
        ],
        "architecture": "TemporalCityCNN" if temporal else "CityCNN",
        "initial_checkpoint": str(initial) if initial else None,
        "initial_checkpoint_sha256": hashlib.sha256(initial.read_bytes()).hexdigest()
        if initial
        else None,
        "initial_convolution_expanded_and_divided_by_three": expanded_initial,
        "training_device": device,
        "deterministic_algorithms_requested": True,
        "stop_training_margin": stop_margin,
        "stop_training_margin_semantics": (
            "Zero-speed labels encoded below zero; runtime CNN desired speed clamped to [0,18] km/h"
        ),
        "outputs": [
            "CNN steering",
            "CNN target speed" if control_mode == "target-speed" else "CNN throttle/brake",
        ],
        "control_mode": control_mode,
        "speed_tracker": CITY_SPEED_PREPROCESSING["speed_tracker"]
        if control_mode == "target-speed"
        else None,
        "expert_at_inference": False,
        "rule_based_emergency_braking": False,
        "seed": seed,
        "epochs": epochs,
        "recovery_sampling_boost": recovery_boost,
        "yield_sampling_boost": yield_boost,
        "include_legacy_supplement": include_supplement,
        "failed_teacher_prefixes_enabled": teacher_prefixes,
        "route_configs": [
            m["manifest"].get("config") for m in manifests if m["split"] != "diagnostic_excluded"
        ],
        "preprocessing": CITY_TEMPORAL_PREPROCESSING
        if temporal
        else CITY_SPEED_PREPROCESSING
        if control_mode == "target-speed"
        else CITY_PREPROCESSING,
        "episodes": manifests,
        "reserved_final_traffic_seeds": [1051, 1052, 1053],
        "validation_traffic_seeds": [1020, 1021, 1022],
        "sample_counts": {s: len(d["images"]) for s, d in data.items()},
        "selection": "validation steering + 0.2*longitudinal MAE; closed-loop development follows",
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__), Path(__file__).with_name("city_policy.py")]
        },
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    if plan:
        protocol.update(
            task="Multi-route city and traffic adaptation",
            holdout_plan=plan,
            reserved_final_traffic_seeds=[r["traffic_seed"] for r in plan["reserved_final"]],
            validation_traffic_seeds=[
                m["manifest"]["traffic_seed"] for m in manifests if m["split"] == "validation"
            ],
            split_unit="Whole episodes; final layouts and traffic seeds excluded from collection",
            selection="Validation steering + 0.2*speed-target MAE + 0.2*stopped-target MAE",
        )
        (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    best = float("inf")
    history = []
    started = time.perf_counter()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00003)
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        n = 0
        for images, speeds, commands, targets in loader:
            images, speeds, commands, targets = (
                images.to(device),
                speeds.float().to(device),
                commands.to(device),
                targets.to(device),
            )
            optimizer.zero_grad(set_to_none=True)
            pred = model(images, speeds.float(), commands)
            loss = torch.nn.functional.smooth_l1_loss(pred[:, 0], targets[:, 0], beta=0.15)
            loss += 0.35 * torch.nn.functional.smooth_l1_loss(pred[:, 1], targets[:, 1], beta=0.2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(images)
            n += len(images)
        scheduler.step()
        metrics = evaluate(model, data["validation"], target_speed=control_mode == "target-speed")
        score = metrics["episode_macro_steer_mae"] + 0.2 * metrics["longitudinal_mae"]
        if plan:
            score += 0.2 * (metrics["stopped_target_mae"] or 0)
        entry = {"epoch": epoch, "loss": total / n, **metrics}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        saved = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "preprocessing": CITY_TEMPORAL_PREPROCESSING
            if temporal
            else CITY_SPEED_PREPROCESSING
            if control_mode == "target-speed"
            else CITY_PREPROCESSING,
            "control_mode": control_mode,
            "epoch": epoch,
            "seed": seed,
            "architecture": "TemporalCityCNN" if temporal else "CityCNN",
            "validation": metrics,
        }
        if score < best:
            best = score
            torch.save(saved, output / "best.pt")
        if epoch in {20, 40, 65}:
            torch.save(saved, output / f"epoch-{epoch}.pt")
        if epoch == epochs:
            torch.save(saved, output / "final.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "parameters": sum(p.numel() for p in model.parameters()),
                "training_device": device,
                "best_validation_score": best,
            },
            indent=2,
        )
    )
    print("CITY TRAINING COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/city-learning/v1"))
    parser.add_argument("--output", type=Path, default=Path("results/city-learning/model-v1"))
    parser.add_argument("--epochs", type=int, default=65)
    parser.add_argument("--control-mode", choices=["direct", "target-speed"], default="direct")
    parser.add_argument("--init", type=Path)
    parser.add_argument("--recovery-boost", type=float, default=0)
    parser.add_argument("--no-supplement", action="store_true")
    parser.add_argument("--teacher-prefixes", action="store_true")
    parser.add_argument("--experiment-plan", type=Path)
    parser.add_argument("--temporal", action="store_true")
    parser.add_argument("--device", choices=["cpu", "mps"])
    a = parser.parse_args()
    if a.experiment_plan:
        plan = json.loads(a.experiment_plan.read_text())
        for key in ["additional_collection_marker", "additional_validation_marker"]:
            marker = plan.get(key)
            if not marker:
                continue
            started = time.monotonic()
            while not Path(marker).exists():
                if time.monotonic() - started > 3600:
                    raise RuntimeError("Additional traffic teaching did not finish")
                time.sleep(5)
    supplement = Path("data/city-learning/supplement")
    if supplement.exists():
        started = time.monotonic()
        while not (supplement / "collection-complete.json").exists():
            if time.monotonic() - started > 1200:
                raise RuntimeError("Supplement collection did not complete; inspect failures.")
            time.sleep(5)
    run(
        a.data,
        a.output,
        a.epochs,
        control_mode=a.control_mode,
        initial=a.init,
        recovery_boost=a.recovery_boost,
        include_supplement=not a.no_supplement,
        teacher_prefixes=a.teacher_prefixes,
        experiment_plan=a.experiment_plan,
        temporal=a.temporal,
        device=a.device,
    )


if __name__ == "__main__":
    main()
