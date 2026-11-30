"""Fine-tune the visual CNN and traffic heads with fixed previous-policy replay targets."""

import argparse
import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from neurodrive.models.city_multiview import MULTIVIEW_PREPROCESSING, MultiViewTrafficCNN
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_multiview import MultiViewSamples, prepare_multiview
from neurodrive.models.train_city_navigation import load_navigation_corpus
from neurodrive.models.train_city_retention import (
    correction_mask,
    retention_loss,
    validation_metrics,
)
from neurodrive.models.train_city_risk_auxiliary import (
    RISK_SPEEDS_KMH,
    VisualTrafficRiskAuxiliary,
    constant_command_risk_targets,
    forecast_safe_speed_loss,
    masked_risk_loss,
)


def moderate_replay_turns(previous, commands, correction, turn_speed=10.0):
    """Training targets only: retain stops and prefer cautious speed on older turn examples."""
    if not 0 < turn_speed <= 18:
        raise ValueError("Training turn preference must be in (0, 18]")
    result = previous.detach().clone()
    selected = (~correction) & (commands != 0)
    result[selected, 1] = torch.minimum(result[selected, 1], result.new_tensor(turn_speed / 18))
    return result


def forecast_correction_mask(entries, split):
    """Filter expert targets in explicitly flagged failed training prefixes, without time gaps."""
    mask = correction_mask(entries, split)
    offset = 0
    for entry in entries:
        if entry["split"] != split:
            continue
        count = entry["retained_frames"]
        manifest = entry["manifest"]
        predicted = manifest.get("expert_labels_require_safe_forecast", False)
        recorded = manifest.get("expert_labels_require_safe_recorded_future", False)
        if predicted or recorded:
            if split != "train":
                raise ValueError("Forecast-filtered failure prefixes are training only")
            if predicted and recorded:
                raise ValueError("Specify one expert target filter")
            path = Path(entry["episode"]) / "samples.jsonl"
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["samples_sha256"]:
                raise ValueError("Forecast-label sample hash mismatch")
            rows = [json.loads(line) for line in path.read_text().splitlines()][:count]
            if recorded:
                flags = []
                for row in rows:
                    evidence = row.get("training_only_recorded_future_label")
                    if evidence is None:
                        flags.append(False)
                        continue
                    risks = evidence["collision_time_by_target"]
                    if set(risks) != {"0.0", "6.0", "10.0", "14.0", "18.0"}:
                        raise ValueError("Incomplete recorded-future comparison")
                    flags.append(any(value is None for value in risks.values()))
            else:
                flags = [r["training_only_speed_forecast"]["any_safe_candidate"] for r in rows]
            if len(flags) != count or any(type(flag) is not bool for flag in flags):
                raise ValueError("Missing or invalid forecast flags")
            mask[offset : offset + count] &= np.asarray(flags, dtype=bool)
        offset += count
    return mask


def replay_sampling_exclusions(entries, split, routes):
    excluded = {(route["map"], route["seed"]) for route in routes}
    return np.concatenate(
        [
            np.full(
                entry["retained_frames"],
                "replay-" in Path(entry["episode"]).name
                and (entry["manifest"]["config"]["map"], entry["manifest"]["config"]["seed"])
                in excluded,
                dtype=bool,
            )
            for entry in entries
            if entry["split"] == split
        ]
    )


class PixelReplaySamples(Dataset):
    def __init__(self, values, previous, correction):
        self.samples = MultiViewSamples(values)
        self.previous = torch.from_numpy(previous)
        self.correction = torch.from_numpy(correction)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return (*self.samples[index], self.previous[index], self.correction[index])


class RiskPixelReplaySamples(PixelReplaySamples):
    def __init__(self, values, previous, correction, risk, valid):
        super().__init__(values, previous, correction)
        self.risk = torch.from_numpy(risk)
        self.valid = torch.from_numpy(valid)

    def __getitem__(self, index):
        return (*super().__getitem__(index), self.risk[index], self.valid[index])


def predictions(model, values, device, navigation_used=False):
    model.eval()
    result = []
    with torch.inference_mode():
        for image, speed, command, navigation, _ in DataLoader(
            MultiViewSamples(values), batch_size=64
        ):
            result.append(
                model(
                    image.to(device),
                    speed.float().to(device),
                    command.to(device),
                    (navigation if navigation_used else torch.zeros_like(navigation)).to(device),
                )
                .cpu()
                .numpy()
            )
    return np.concatenate(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--replay-teacher", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--vision-lr", type=float, default=0.00001)
    parser.add_argument("--head-lr", type=float, default=0.00005)
    parser.add_argument("--replay-weight", type=float, default=4)
    parser.add_argument("--training-turn-speed", type=float, default=10)
    parser.add_argument("--causal-navigation", action="store_true")
    parser.add_argument("--priority-boost", type=float, default=1)
    parser.add_argument("--risk-auxiliary-weight", type=float, default=0)
    args = parser.parse_args()
    with (args.output.parent / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(args)


def fit(args):
    started = time.perf_counter()
    args.output.mkdir(exist_ok=False)
    if not np.isfinite(args.priority_boost) or args.priority_boost <= 0:
        raise ValueError("Priority sampling boost must be positive and finite")
    if not np.isfinite(args.risk_auxiliary_weight) or args.risk_auxiliary_weight < 0:
        raise ValueError("Risk auxiliary weight must be nonnegative and finite")
    torch.set_num_threads(4)
    torch.manual_seed(617)
    torch.use_deterministic_algorithms(True)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS required for full visual fine-tuning")
    data, entries = load_navigation_corpus(args.data)
    prepare_multiview(data, entries)
    plan = json.loads(args.plan.read_text())
    safe_choice_weight = plan.get("training_safe_choice_loss_weight", 0.0)
    if not np.isfinite(safe_choice_weight) or safe_choice_weight < 0:
        raise ValueError("Safe-choice training loss weight must be nonnegative and finite")
    if safe_choice_weight and not args.risk_auxiliary_weight:
        raise ValueError("Safe-choice training needs the declared constant-command target corpus")
    verify_holdout(entries, plan)
    parents = []
    parent = args.init.parent / "protocol.json"
    while parent and str(parent) not in parents:
        parents.append(str(parent))
        prior = json.loads(parent.read_text())
        verify_holdout(prior["episodes"], plan)
        parent = Path(prior["ancestor_protocol"]) if prior.get("ancestor_protocol") else None
    initial_sha = hashlib.sha256(args.init.read_bytes()).hexdigest()
    initial = torch.load(args.init, map_location="cpu", weights_only=True)
    if initial.get("traffic_navigation_used") is not args.causal_navigation:
        raise ValueError("Initial checkpoint must match the explicitly selected navigation mode")
    model = MultiViewTrafficCNN()
    model.load_state_dict(initial["state_dict"])
    original_vision = {k: v.clone() for k, v in model.vision.state_dict().items()}
    model.to("mps")
    masks = {split: forecast_correction_mask(entries, split) for split in data}
    risk_targets, risk_sources = {}, {}
    if args.risk_auxiliary_weight:
        for split in data:
            risks, valid, sources = constant_command_risk_targets(entries, split)
            risk_targets[split] = (risks, valid)
            risk_sources.update(sources)
        if not risk_targets["train"][1].any():
            raise ValueError("Risk auxiliary needs completed constant-command training references")
    replay_teacher = args.replay_teacher or args.init
    replay_teacher_sha = hashlib.sha256(replay_teacher.read_bytes()).hexdigest()
    if str(replay_teacher.parent / "protocol.json") not in parents:
        raise ValueError("Replay teacher must be a verified training ancestor")
    teacher = MultiViewTrafficCNN()
    teacher_saved = torch.load(replay_teacher, map_location="cpu", weights_only=True)
    teacher_navigation = teacher_saved.get("traffic_navigation_used")
    if type(teacher_navigation) is not bool:
        raise ValueError("Replay teacher must declare its navigation inputs")
    teacher.load_state_dict(teacher_saved["state_dict"])
    teacher.to("mps")
    raw_previous = {s: predictions(teacher, v, "mps", teacher_navigation) for s, v in data.items()}
    teacher.cpu()
    del teacher
    previous = {
        s: moderate_replay_turns(
            torch.from_numpy(raw_previous[s]),
            torch.from_numpy(v["commands"]),
            torch.from_numpy(masks[s]),
            args.training_turn_speed,
        ).numpy()
        for s, v in data.items()
    }
    cache = args.output / "replay-targets.npz"
    np.savez_compressed(
        cache,
        **{
            f"{s}_{key}": value
            for s in data
            for key, value in {
                "previous": previous[s],
                "uncapped_previous": raw_previous[s],
                "correction": masks[s],
                "commands": data[s]["commands"],
            }.items()
        },
    )
    sources = [
        Path(__file__),
        *[
            Path(__file__).with_name(name)
            for name in (
                "city_multiview.py",
                "city_dual.py",
                "city_policy.py",
                "city_navigation.py",
                "train_city.py",
                "train_city_navigation.py",
                "train_city_multiview.py",
                "train_city_retention.py",
                "train_city_risk_auxiliary.py",
            )
        ],
    ]
    (args.output / "source").mkdir()
    for path in sources:
        shutil.copyfile(path, args.output / "source" / path.name)
    protocol = {
        "task": "Fine-tune RGB encoder and traffic heads after reserved crossing failure",
        "architecture": "MultiViewTrafficCNN",
        "camera_views": ["front", "left", "right"],
        "camera_preprocessing": MULTIVIEW_PREPROCESSING,
        "traffic_navigation_used": args.causal_navigation,
        "vision_frozen": False,
        "episodes": entries,
        "holdout_plan": plan,
        "verified_ancestor_protocols": parents,
        "initial_checkpoint": str(args.init),
        "initial_checkpoint_sha256": initial_sha,
        "ancestor_protocol": str(args.init.parent / "protocol.json"),
        "sample_counts": {s: len(v["commands"]) for s, v in data.items()},
        "epochs": args.epochs,
        "seed": 617,
        "training_device": "mps",
        "vision_learning_rate": args.vision_lr,
        "head_learning_rate": args.head_lr,
        "retention": {
            "replay_weight": args.replay_weight,
            "replay_teacher_checkpoint": str(replay_teacher),
            "replay_teacher_sha256": replay_teacher_sha,
            "replay_teacher_navigation_used": teacher_navigation,
            "teacher_cache_sha256": hashlib.sha256(cache.read_bytes()).hexdigest(),
            "old_targets": (
                "Fixed ancestor CNN outputs; optional training-only replay turn moderation"
            ),
            "new_targets": "Expert labels from new cautious correction recordings",
            "failed_prefix_target_filter": (
                "Flagged training prefixes use expert targets only when a safe candidate is "
                "forecast; other states retain ancestor-CNN targets. No observations or "
                "history timesteps are removed by this target mask."
            ),
            "training_only_turn_preference_kmh": args.training_turn_speed,
            "priority_episode_sampling_boost": args.priority_boost,
            "excluded_replay_routes": plan.get("training_replay_exclude_routes", []),
            "runtime_turn_speed_cap": False,
            "validation_cache_not_used_for_gradient_updates": True,
            "export": "One CNN; no teacher, target cache or traffic-state inputs at runtime",
        },
        "selection": "New validation episode-macro speed+.3 stopped MAE +2 replay policy MAE",
        "augmentation": "Shared brightness only; no geometric reflection",
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    if args.risk_auxiliary_weight:
        risk_cache = args.output / "risk-targets.npz"
        np.savez_compressed(
            risk_cache,
            **{
                f"{split}_{key}": value
                for split, (risks, valid) in risk_targets.items()
                for key, value in {"risks": risks, "valid": valid}.items()
            },
        )
        protocol["training_only_risk_auxiliary"] = {
            "weight": args.risk_auxiliary_weight,
            "positive_weight": 4,
            "safe_choice_loss_weight": safe_choice_weight,
            "safe_choice_objective": (
                "Train the native hard-stop/clipped speed output toward its nearest forecast-safe "
                "candidate when the forecast distinguishes safe from unsafe commands. "
                "Straight-through stop-gate gradient; no safe-set projection at inference."
            ),
            "candidate_speeds_kmh": RISK_SPEEDS_KMH,
            "inputs": ["current causal RGB features", "measured speed", "turn instruction"],
            "navigation_input": False,
            "targets": "Recorded four-second constant-command collision forecasts; labels only",
            "source_samples_sha256": risk_sources,
            "targets_sha256": hashlib.sha256(risk_cache.read_bytes()).hexdigest(),
            "valid_observations": {
                split: int(valid.sum()) for split, (_, valid) in risk_targets.items()
            },
            "validation_targets_not_used_for_gradient_updates": True,
            "export": "Discard this head; runtime CNN architecture and controller unchanged",
        }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    targets = data["train"]["actions"][:, 1]
    weights = np.where(masks["train"], 4.0, 1.0) * np.where(
        masks["train"] & (targets < 0.01), 4.0, 1.0
    )
    priority = np.concatenate(
        [
            np.full(entry["retained_frames"], "-priority-" in Path(entry["episode"]).name)
            for entry in entries
            if entry["split"] == "train"
        ]
    )
    weights *= np.where(priority, args.priority_boost, 1.0)
    excluded_replay = replay_sampling_exclusions(
        entries, "train", plan.get("training_replay_exclude_routes", [])
    )
    weights[excluded_replay] = 0
    if not weights.any():
        raise ValueError("No gradient-eligible training observations")
    samples = PixelReplaySamples(data["train"], previous["train"], masks["train"])
    auxiliary, capture, hook = None, {}, None
    if args.risk_auxiliary_weight:
        samples = RiskPixelReplaySamples(
            data["train"], previous["train"], masks["train"], *risk_targets["train"]
        )
        auxiliary = VisualTrafficRiskAuxiliary().to("mps")

        def capture_visual(_module, _inputs, output):
            capture["visual"] = output.reshape(-1, 384)

        hook = model.vision.register_forward_hook(capture_visual)
    loader = DataLoader(
        samples,
        batch_size=32,
        sampler=WeightedRandomSampler(
            torch.from_numpy(weights),
            len(weights),
            replacement=True,
            generator=torch.Generator().manual_seed(617),
        ),
    )
    parameter_groups = [
        {"params": model.vision.parameters(), "lr": args.vision_lr},
        {"params": model.branches.parameters(), "lr": args.head_lr},
    ]
    if auxiliary is not None:
        parameter_groups.append({"params": auxiliary.parameters(), "lr": args.head_lr})
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=0.00005,
    )
    history = []
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses, risk_losses, choice_losses = [], [], []
        for batch in loader:
            image, speed, command, navigation, target, replay, correction = batch[:7]
            optimizer.zero_grad(set_to_none=True)
            image = (image + (torch.rand(()) - 0.5) * 0.08).clamp(-0.5, 0.5)
            pred = model(
                image.to("mps"),
                speed.float().to("mps"),
                command.to("mps"),
                (navigation if args.causal_navigation else torch.zeros_like(navigation)).to("mps"),
            )
            loss = retention_loss(
                pred,
                target[:, 1].to("mps"),
                replay.to("mps"),
                correction.to("mps"),
                args.replay_weight,
            )
            if auxiliary is not None:
                risks, valid = batch[7:]
                valid = valid.to("mps")
                logits = auxiliary(capture["visual"], speed.float().to("mps"), command.to("mps"))
                risk_loss = masked_risk_loss(logits, risks.to("mps"), valid)
                loss = loss + args.risk_auxiliary_weight * risk_loss
                risk_losses.append(float(risk_loss.detach()))
                if safe_choice_weight:
                    choice_loss = forecast_safe_speed_loss(pred, risks.to("mps"), valid)
                    loss = loss + safe_choice_weight * choice_loss
                    choice_losses.append(float(choice_loss.detach()))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite pixel retention objective")
            loss.backward()
            parameters = list(model.parameters())
            if auxiliary is not None:
                parameters += list(auxiliary.parameters())
            torch.nn.utils.clip_grad_norm_(parameters, 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = predictions(model, data["validation"], "mps", args.causal_navigation)
        metrics = validation_metrics(
            validation, previous["validation"], data["validation"], masks["validation"]
        )
        row = {"epoch": epoch, "loss": float(np.mean(losses)), **metrics}
        if risk_losses:
            row["training_only_risk_auxiliary_loss"] = float(np.mean(risk_losses))
        if choice_losses:
            row["training_only_safe_choice_loss"] = float(np.mean(choice_losses))
        history.append(row)
        print(json.dumps(row), flush=True)
        saved = {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "architecture": "MultiViewTrafficCNN",
            "traffic_navigation_used": args.causal_navigation,
            "epoch": epoch,
            "validation": metrics,
        }
        if metrics["selection_score"] < best:
            best = metrics["selection_score"]
            torch.save(saved, args.output / "best.pt")
        if epoch % 4 == 0 or epoch == args.epochs:
            torch.save(saved, args.output / f"epoch-{epoch}.pt")
        (args.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    vision_delta = max(
        float((value.cpu() - original_vision[key]).abs().max())
        for key, value in model.vision.state_dict().items()
    )
    assert vision_delta > 0
    if not args.causal_navigation:
        assert all(torch.count_nonzero(b[0].weight[:, -50:]) == 0 for b in model.branches)
    assert hashlib.sha256(args.init.read_bytes()).hexdigest() == initial_sha
    assert hashlib.sha256(replay_teacher.read_bytes()).hexdigest() == replay_teacher_sha
    if hook is not None:
        hook.remove()
        torch.save(auxiliary.cpu().state_dict(), args.output / "discarded-risk-auxiliary.pt")
    (args.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "training_device": "mps",
                "vision_weights_updated": True,
                "max_vision_weight_change": vision_delta,
                "traffic_navigation_used": args.causal_navigation,
                "excluded_failed_policy_replay_observations": int(excluded_replay.sum()),
                "gradient_eligible_training_observations": int((weights > 0).sum()),
                "risk_auxiliary_weight": args.risk_auxiliary_weight,
                "training_only_safe_choice_loss_weight": safe_choice_weight,
                "risk_auxiliary_discarded_from_export": auxiliary is not None,
                "training_only_auxiliary_parameters": (
                    sum(p.numel() for p in auxiliary.parameters()) if auxiliary is not None else 0
                ),
                "parameters": sum(p.numel() for p in model.parameters()),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
