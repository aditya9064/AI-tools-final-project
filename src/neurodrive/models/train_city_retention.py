"""Adapt traffic heads while retaining a frozen visual encoder and previous controls."""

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

from neurodrive.models.city_multiview import MULTIVIEW_PREPROCESSING, MultiViewTrafficCNN
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_multiview import MultiViewSamples, prepare_multiview
from neurodrive.models.train_city_navigation import load_navigation_corpus


def head_prediction(branches, features, commands):
    outputs = torch.stack([branch(features) for branch in branches], dim=1)
    return outputs[torch.arange(len(features), device=features.device), commands]


def retention_loss(prediction, target, previous, correction, replay_weight=2.0):
    """Use expert labels only on corrections, and frozen-policy targets on replay."""
    previous = previous.detach()
    expert_stop = target < 0.01
    speed_target = torch.where(expert_stop, -0.1, target)
    overspeed = torch.where(prediction[:, 1] > speed_target, 3.0, 1.0)
    speed = F.smooth_l1_loss(prediction[:, 1], speed_target, beta=0.2, reduction="none")
    stop = F.binary_cross_entropy_with_logits(
        prediction[:, 2], expert_stop.float(), reduction="none"
    ) * torch.where(expert_stop, 4.0, 1.0)
    expert = 0.4 * overspeed * speed + stop
    replay = F.smooth_l1_loss(
        prediction[:, 1], previous[:, 1].clamp(-0.1, 1.1), beta=0.1, reduction="none"
    ) + F.binary_cross_entropy_with_logits(
        prediction[:, 2], previous[:, 2].sigmoid(), reduction="none"
    )
    new = correction.float()
    old = (~correction).float()
    return (expert * new).sum() / new.sum().clamp(min=1) + replay_weight * (
        replay * old
    ).sum() / old.sum().clamp(min=1)


def correction_mask(entries, split):
    return np.concatenate(
        [
            np.full(
                e["retained_frames"],
                "replay-" not in Path(e["episode"]).name,
                dtype=bool,
            )
            for e in entries
            if e["split"] == split
        ]
    )


def validation_metrics(prediction, previous, values, correction):
    desired = np.where(prediction[:, 2] >= 0, 0, np.clip(prediction[:, 1], 0, 1))
    old_desired = np.where(previous[:, 2] >= 0, 0, np.clip(previous[:, 1], 0, 1))
    actual = values["actions"][:, 1]
    stop = actual < 0.01
    predicted_stop = prediction[:, 2] >= 0
    tp = (stop & predicted_stop).sum()
    precision = float(tp / max(1, predicted_stop.sum()))
    recall = float(tp / max(1, stop.sum()))
    scores = []
    replay_errors = []
    for episode in np.unique(values["episode"]):
        selected = values["episode"] == episode
        if correction[selected].all():
            stopped = selected & stop
            scores.append(
                float(abs(desired[selected] - actual[selected]).mean())
                + (0.3 * float(abs(desired[stopped]).mean()) if stopped.any() else 0)
            )
        else:
            replay_errors.append(float(abs(desired[selected] - old_desired[selected]).mean()))
    return {
        "speed_mae": float(abs(desired - actual).mean()),
        "stop_f1": 2 * precision * recall / max(1e-8, precision + recall),
        "new_episode_macro_speed_score": float(np.mean(scores)),
        "replay_episode_macro_policy_mae": float(np.mean(replay_errors)),
        "selection_score": float(np.mean(scores) + 2 * np.mean(replay_errors)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--replay-weight", type=float, default=2.0)
    args = parser.parse_args()
    with (args.output.parent / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args)


def fit(args):
    args.output.mkdir(exist_ok=False)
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
    model = MultiViewTrafficCNN()
    initial = torch.load(args.init, map_location="cpu", weights_only=True)
    model.load_state_dict(initial["state_dict"])
    if initial.get("traffic_navigation_used") is not False:
        raise ValueError("Retention experiment requires a visual-only traffic encoder")
    for parameter in model.vision.parameters():
        parameter.requires_grad_(False)
    before = {k: v.clone() for k, v in model.vision.state_dict().items()}
    sources = [
        Path(__file__),
        *[
            Path(__file__).with_name(n)
            for n in (
                "city_multiview.py",
                "city_dual.py",
                "city_policy.py",
                "city_navigation.py",
                "train_city.py",
                "train_city_navigation.py",
                "train_city_multiview.py",
            )
        ],
    ]
    (args.output / "source").mkdir()
    for p in sources:
        shutil.copyfile(p, args.output / "source" / p.name)
    cached = {}
    model.to("mps").eval()
    with torch.inference_mode():
        for split, values in data.items():
            vectors = []
            for image, speed, _, _, _ in DataLoader(MultiViewSamples(values), batch_size=64):
                visual = model.vision(image.to("mps").reshape(-1, 15, 64, 128)).reshape(-1, 384)
                vectors.append(
                    torch.cat(
                        [
                            visual.cpu(),
                            speed.float().reshape(-1, 1) / 30,
                            torch.zeros(len(image), 50),
                        ],
                        dim=1,
                    )
                )
            cached[split] = torch.cat(vectors)
    model.cpu()
    # Release the pixel corpus before fitting the small heads; preserve all original archives.
    for values in data.values():
        for key in ["images", "left_images", "right_images"]:
            del values[key]
    features = {s: v.clone() for s, v in cached.items()}
    previous = {}
    commands = {s: torch.from_numpy(v["commands"].astype(np.int64)) for s, v in data.items()}
    masks = {s: correction_mask(entries, s) for s in data}
    with torch.no_grad():
        for split, vectors in features.items():
            previous[split] = head_prediction(model.branches, vectors, commands[split]).clone()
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
            }.items()
        },
    )
    protocol = {
        "task": "Retain previous visual driving policy while learning opened-route corrections",
        "architecture": "MultiViewTrafficCNN",
        "camera_views": ["front", "left", "right"],
        "camera_preprocessing": MULTIVIEW_PREPROCESSING,
        "traffic_navigation_used": False,
        "episodes": entries,
        "holdout_plan": plan,
        "ancestor_protocol": str(args.init.parent / "protocol.json"),
        "verified_ancestor_protocols": parents,
        "initial_checkpoint": str(args.init),
        "initial_checkpoint_sha256": hashlib.sha256(args.init.read_bytes()).hexdigest(),
        "epochs": args.epochs,
        "seed": 517,
        "head_learning_rate": args.lr,
        "training_device": "CPU heads on cached MPS RGB features",
        "vision_frozen": True,
        "retention": {
            "replay_weight": args.replay_weight,
            "old_targets": "Frozen initial CNN speed/soft stop",
            "new_targets": (
                "Recorded expert labels on new correction episodes without replay aliases"
            ),
            "new_stop_positive_weight": 4,
            "new_overspeed_loss_weight": 3,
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
            "architecture": "MultiViewTrafficCNN",
            "traffic_navigation_used": False,
            "epoch": epoch,
            "validation": metrics,
        }
        if metrics["selection_score"] < best:
            best = metrics["selection_score"]
            torch.save(saved, args.output / "best.pt")
        if epoch % 20 == 0 or epoch == args.epochs:
            torch.save(saved, args.output / f"epoch-{epoch}.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    assert all(torch.equal(before[k], v) for k, v in model.vision.state_dict().items())
    assert all(torch.count_nonzero(b[0].weight[:, -50:]) == 0 for b in model.branches)
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "training_device": protocol["training_device"],
                "vision_weights_unchanged": True,
                "parameters": sum(p.numel() for p in model.parameters()),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
