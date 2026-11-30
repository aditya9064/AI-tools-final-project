"""Fit the navigation-aided CNN on declared city episodes, with no expert at inference."""

import argparse
import hashlib
import json
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from neurodrive.models.city_navigation import (
    CITY_NAVIGATION_DIFFERENCE_PREPROCESSING,
    CITY_NAVIGATION_PREPROCESSING,
    FRAME_OFFSETS,
    CityNavigationCNN,
    encode_navigation_history,
    initialize_from_city,
)
from neurodrive.models.train_city import load_corpus, verify_holdout


class NavigationSamples(Dataset):
    def __init__(self, data, augment=False, stop_margin=0, navigation_differences=False):
        self.data, self.augment, self.stop_margin = data, augment, stop_margin
        self.navigation_differences = navigation_differences

    def __len__(self):
        return len(self.data["images"])

    def __getitem__(self, i):
        first = i
        while (
            first > max(0, i + min(FRAME_OFFSETS))
            and self.data["episode"][first - 1] == self.data["episode"][i]
        ):
            first -= 1
        indices = [max(first, i + offset) for offset in FRAME_OFFSETS]
        image = torch.from_numpy(
            np.concatenate([self.data["images"][j] for j in indices], axis=0).copy()
        )
        navigation = torch.from_numpy(self.data["navigation"][indices].copy())
        action = torch.from_numpy(self.data["actions"][i].copy())
        command = int(self.data["commands"][i])
        if self.stop_margin and action[1] < 0.01:
            action[1] = -self.stop_margin
        if self.augment:
            if torch.rand(()) < 0.5:
                image = image.flip(-1)
                action[0] = -action[0]
                command = {0: 0, 1: 2, 2: 1}[command]
                navigation[:, [1, 3, 6, 8]] = 1 - navigation[:, [1, 3, 6, 8]]
            image = (image + (torch.rand(()) - 0.5) * 0.12).clamp(-0.5, 0.5)
        action[0] *= 4
        navigation = 2 * navigation - 1
        navigation = (
            encode_navigation_history(navigation)
            if self.navigation_differences
            else navigation.flatten()
        )
        return image, float(self.data["speeds"][i]), command, navigation, action


def load_navigation_corpus(folder):
    data, manifests = load_corpus(
        folder, "target-speed", include_supplement=False, teacher_prefixes=True
    )
    for split in data:
        arrays = []
        for entry in manifests:
            if entry["split"] != split:
                continue
            with np.load(Path(entry["episode"]) / "frames.npz", allow_pickle=False) as saved:
                arrays.append(saved["navigation_features"][: entry["retained_frames"]])
        navigation = np.concatenate(arrays).astype(np.float32)
        if (
            navigation.shape != (len(data[split]["images"]), 10)
            or not np.isfinite(navigation).all()
            or (navigation < 0).any()
            or (navigation > 1).any()
        ):
            raise ValueError("Invalid route-navigation corpus")
        data[split]["navigation"] = navigation
    return data, manifests


def evaluate(model, data, device, navigation_differences=False):
    output = []
    model.eval()
    with torch.inference_mode():
        for image, speed, command, navigation, _ in DataLoader(
            NavigationSamples(data, navigation_differences=navigation_differences), batch_size=128
        ):
            output.append(
                model(
                    image.to(device),
                    speed.float().to(device),
                    command.to(device),
                    navigation.to(device),
                )
                .cpu()
                .numpy()
            )
    prediction = np.concatenate(output)
    prediction[:, 0] = np.clip(prediction[:, 0] / 4, -1, 1)
    prediction[:, 1] = np.clip(prediction[:, 1], 0, 1)
    error = np.abs(prediction - data["actions"])
    stopped = data["actions"][:, 1] < 0.01
    return {
        "steer_mae": float(error[:, 0].mean()),
        "longitudinal_mae": float(error[:, 1].mean()),
        "episode_macro_steer_mae": float(
            np.mean([error[data["episode"] == e, 0].mean() for e in np.unique(data["episode"])])
        ),
        "stopped_target_mae": float(error[stopped, 1].mean()) if stopped.any() else None,
        "stopped_target_frames": int(stopped.sum()),
    }


def run(
    data_dir,
    output,
    initial,
    plan_path,
    epochs=35,
    head_lr=0.0007,
    vision_lr=0.00005,
    navigation_differences=False,
):
    output.mkdir(parents=True, exist_ok=False)
    source = output / "source"
    source.mkdir()
    sources = [
        Path(__file__),
        Path(__file__).with_name("city_navigation.py"),
        Path(__file__).with_name("city_policy.py"),
        Path(__file__).with_name("train_city.py"),
        Path("src/neurodrive/simulator/city.py"),
        Path("src/neurodrive/data/city_learning.py"),
        Path("src/neurodrive/data/city_teacher.py"),
    ]
    for path in sources:
        shutil.copyfile(path, source / path.name)
    torch.set_num_threads(4)
    torch.manual_seed(73)
    np.random.seed(73)
    random.seed(73)
    torch.use_deterministic_algorithms(True)
    plan = json.loads(plan_path.read_text())
    data, manifests = load_navigation_corpus(data_dir)
    verify_holdout(manifests, plan)
    parent_protocol = json.loads((initial.parent / "protocol.json").read_text())
    verify_holdout(parent_protocol["episodes"], plan)
    device = plan.get("training_device", "cpu")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple GPU unavailable")
    model = CityNavigationCNN()
    initialize_from_city(
        model, torch.load(initial, map_location="cpu", weights_only=True), navigation_differences
    )
    model.to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": model.vision.parameters(), "lr": vision_lr},
            {"params": model.branches.parameters(), "lr": head_lr},
        ],
        weight_decay=0.00005,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00002)
    actions = data["train"]["actions"]
    weights = (
        1
        + 2 * (abs(actions[:, 0]) > 0.12)
        + 3 * (actions[:, 1] < 0.8)
        + 8 * data["train"]["yield_supervision"]
        + 8 * (data["train"]["recovery_error"] > 0.04)
    )
    loader = DataLoader(
        NavigationSamples(data["train"], True, 0.1, navigation_differences),
        batch_size=64,
        sampler=WeightedRandomSampler(
            torch.from_numpy(weights),
            len(weights),
            replacement=True,
            generator=torch.Generator().manual_seed(73),
        ),
    )
    protocol = {
        "task": "Navigation-aided multi-route city CNN",
        "architecture": "CityNavigationCNN",
        "input_fields": [
            "RGB history at -2,-1,-0.4,-0.2,0 seconds",
            "current_speed",
            "navigation_instruction",
            "simulator route waypoint and curvature history",
        ],
        "outputs": ["CNN steering", "CNN desired speed"],
        "control_mode": "target-speed",
        "expert_at_inference": False,
        "rule_based_emergency_braking": False,
        "preprocessing": CITY_NAVIGATION_DIFFERENCE_PREPROCESSING
        if navigation_differences
        else CITY_NAVIGATION_PREPROCESSING,
        "navigation_encoding": "current_and_backward_differences"
        if navigation_differences
        else "raw_history",
        "episodes": manifests,
        "sample_counts": {s: len(d["images"]) for s, d in data.items()},
        "seed": 73,
        "epochs": epochs,
        "training_device": device,
        "head_learning_rate": head_lr,
        "vision_learning_rate": vision_lr,
        "stop_training_margin": 0.1,
        "speed_loss_weight": 1.0,
        "navigation_is_simulator_route_information": True,
        "camera_only": False,
        "initial_checkpoint": str(initial),
        "initial_checkpoint_sha256": hashlib.sha256(initial.read_bytes()).hexdigest(),
        "ancestor_protocol": str(initial.parent / "protocol.json"),
        "holdout_plan": plan,
        "selection": (
            "Validation route-macro steering + .2*speed MAE + .3*stopped-target MAE; "
            "closed-loop development gate follows"
        ),
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    best = float("inf")
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0
        count = 0
        for image, speed, command, navigation, target in loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(
                image.to(device),
                speed.float().to(device),
                command.to(device),
                navigation.to(device),
            )
            target = target.to(device)
            loss = torch.nn.functional.smooth_l1_loss(prediction[:, 0], target[:, 0], beta=0.15)
            loss += torch.nn.functional.smooth_l1_loss(prediction[:, 1], target[:, 1], beta=0.2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(image)
            count += len(image)
        scheduler.step()
        metrics = evaluate(model, data["validation"], device, navigation_differences)
        entry = {"epoch": epoch, "loss": total / count, **metrics}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        saved = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "preprocessing": CITY_NAVIGATION_DIFFERENCE_PREPROCESSING
            if navigation_differences
            else CITY_NAVIGATION_PREPROCESSING,
            "architecture": "CityNavigationCNN",
            "control_mode": "target-speed",
            "epoch": epoch,
            "seed": 73,
            "validation": metrics,
        }
        score = (
            metrics["episode_macro_steer_mae"]
            + 0.2 * metrics["longitudinal_mae"]
            + 0.3 * (metrics["stopped_target_mae"] or 0)
        )
        if score < best:
            best = score
            torch.save(saved, output / "best.pt")
        if epoch in {10, 20}:
            torch.save(saved, output / f"epoch-{epoch}.pt")
        if epoch == epochs:
            torch.save(saved, output / "final.pt")
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "training_device": device,
                "parameters": sum(p.numel() for p in model.parameters()),
                "best_validation_score": best,
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--head-lr", type=float, default=0.0007)
    parser.add_argument("--vision-lr", type=float, default=0.00005)
    parser.add_argument("--navigation-differences", action="store_true")
    a = parser.parse_args()
    run(
        a.data, a.output, a.init, a.plan, a.epochs, a.head_lr, a.vision_lr, a.navigation_differences
    )


if __name__ == "__main__":
    main()
