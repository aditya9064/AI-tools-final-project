"""Train a categorical left actor with frozen RGB perception and unchanged other maneuvers."""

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

from neurodrive.models.city_maneuver_vision import (
    DiscreteLeftManeuverVisionTrafficCNN,
    initialize_left_categories,
)
from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_context_retention import (
    cached_runtime_features,
    configure_maneuver_training,
    traffic_model_from_saved,
)
from neurodrive.models.train_city_multiview import MultiViewSamples, prepare_multiview
from neurodrive.models.train_city_navigation import load_navigation_corpus
from neurodrive.models.train_city_policy_distillation import source_predictions
from neurodrive.models.train_city_retention_pixels import replay_sampling_exclusions
from neurodrive.models.train_city_risk_auxiliary import (
    RISK_SPEEDS_KMH,
    constant_command_risk_targets,
)


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def class_targets(previous, expert_speed, correction, risks, valid):
    safe = risks < 0.5
    corrected = correction & valid & safe.any(dim=1)
    old_speed = torch.where(previous[:, 2] >= 0, 0.0, previous[:, 1].clamp(0, 1))
    desired = torch.where(corrected, expert_speed.clamp(0, 1), old_speed)
    grid = desired.new_tensor(RISK_SPEEDS_KMH) / 18
    distance = (desired[:, None] - grid).abs()
    allowed = torch.where(corrected[:, None], safe, torch.ones_like(safe))
    classes = torch.where(allowed, distance, torch.full_like(distance, 10)).argmin(dim=1)
    stop = torch.where(corrected, (classes == 0).float(), previous[:, 2].sigmoid())
    return classes, stop, corrected


def applied_safe_set_loss(raw, risks, valid):
    """Supervise the actor's speed/stop distribution; no runtime forecast or projection."""
    log_class = F.log_softmax(raw[:, :5], dim=1)
    log_go = F.logsigmoid(-raw[:, 5])
    log_zero = torch.logaddexp(F.logsigmoid(raw[:, 5]), log_go + log_class[:, 0])
    log_policy = torch.cat([log_zero[:, None], log_go[:, None] + log_class[:, 1:]], dim=1)
    safe = risks < 0.5
    eligible = valid & safe.any(dim=1) & (~safe).any(dim=1)
    probability = torch.logsumexp(
        torch.where(safe, log_policy, torch.full_like(log_policy, -1e4)), dim=1
    )
    weights = eligible.to(raw.dtype)
    return -(probability * weights).sum() / weights.sum().clamp(min=1)


def validation_metrics(model, values):
    with torch.inference_mode():
        raw = model.branches[1](values["features"])
        decoded = model.decode_left(raw)
        desired = torch.where(decoded[:, 2] >= 0, 0.0, decoded[:, 1])
        expected = (
            values["classes"].new_tensor(RISK_SPEEDS_KMH, dtype=torch.float32)[values["classes"]]
            / 18
        )
        selected = values["commands"] == 1
        errors = []
        new_errors = []
        for index in values["episode_ids"].unique().tolist():
            mask = (values["episode_ids"] == index) & selected
            if not mask.any():
                continue
            error = float((desired[mask] - expected[mask]).abs().mean())
            errors.append(error)
            if values["new"][mask].any():
                new_errors.append(error)
        chosen = torch.where(decoded[:, 2] >= 0, 0, raw[:, :5].argmax(dim=1))
        eligible = selected & values["valid"] & (values["risks"] < 0.5).any(dim=1)
        unsafe = values["risks"][torch.arange(len(chosen)), chosen] > 0.5
        risk_rate = float(unsafe[eligible].float().mean()) if eligible.any() else 0.0
        if not errors or not new_errors:
            raise ValueError("Need separate traffic-validation left-turn observations")
        return {
            "left_episode_macro_speed_mae": float(np.mean(errors)),
            "new_left_episode_macro_speed_mae": float(np.mean(new_errors)),
            "new_forecast_unsafe_choice_rate": risk_rate,
            "selection_score": float(np.mean(errors) + 2 * np.mean(new_errors) + 2 * risk_rate),
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    with (a.output.parent / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit(a)


def fit(a):
    started = time.perf_counter()
    torch.set_num_threads(4)
    torch.manual_seed(821)
    torch.use_deterministic_algorithms(True)
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for the new RGB observations")
    plan = read(a.plan)
    settings = plan["left_categories"]
    initial_path = Path(settings["initial_checkpoint"])
    old_protocol_path = Path(settings["feature_cache_protocol"])
    old_protocol = read(old_protocol_path)
    old_cache_path = old_protocol_path.parent / "frozen-features.npz"
    assert digest(old_cache_path) == old_protocol["retention"]["feature_cache_sha256"]
    old_cache = np.load(old_cache_path)
    teacher = traffic_model_from_saved(
        torch.load(initial_path, map_location="cpu", weights_only=True)
    ).eval()
    cached_initial_path = Path(old_protocol["initial_checkpoint"])
    cached_initial = torch.load(cached_initial_path, map_location="cpu", weights_only=True)[
        "state_dict"
    ]
    for key, value in teacher.state_dict().items():
        if key.startswith(("vision.", "left_vision.")):
            assert torch.equal(value, cached_initial[key])
    data, new_entries = load_navigation_corpus(a.data)
    prepare_multiview(data, new_entries)
    entries = old_protocol["episodes"] + new_entries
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
    teacher.to("mps")
    new_features = {}
    with torch.inference_mode():
        for split, values in data.items():
            chunks = []
            for images, speeds, commands, navigation, _ in DataLoader(
                MultiViewSamples(values), batch_size=64
            ):
                chunks.append(
                    cached_runtime_features(
                        teacher,
                        images.to("mps"),
                        speeds.float().to("mps"),
                        commands.to("mps"),
                        navigation.float().to("mps"),
                    ).cpu()
                )
            new_features[split] = torch.cat(chunks)
    teacher.cpu()
    model = DiscreteLeftManeuverVisionTrafficCNN().eval()
    initialize_left_categories(model, teacher)
    model.vision.requires_grad_(False)
    model.left_vision.requires_grad_(False)
    configure_maneuver_training(model, ["left"])
    before = {k: v.clone() for k, v in model.state_dict().items()}
    values = {}
    risk_sources = {}
    for split in ("train", "validation"):
        old_features = torch.from_numpy(old_cache[split + "_features"].copy())
        old_commands = torch.from_numpy(old_cache[split + "_commands"].astype(np.int64))
        features = torch.cat([old_features, new_features[split].clone()])
        commands = torch.cat(
            [old_commands, torch.from_numpy(data[split]["commands"].astype(np.int64))]
        )
        with torch.inference_mode():
            previous = source_predictions(teacher, features, commands)
        previous = previous.clone()
        new_risks, new_valid, sources = constant_command_risk_targets(new_entries, split)
        assert new_valid.all()
        risk_sources.update(sources)
        risks = torch.cat([torch.zeros(len(old_features), 5), torch.from_numpy(new_risks)])
        valid = torch.cat(
            [torch.zeros(len(old_features), dtype=torch.bool), torch.from_numpy(new_valid)]
        )
        new = torch.arange(len(features)) >= len(old_features)
        expert_speed = torch.cat(
            [torch.zeros(len(old_features)), torch.from_numpy(data[split]["actions"][:, 1])]
        )
        classes, stop, corrected = class_targets(previous, expert_speed, new, risks, valid)
        ids = []
        for index, entry in enumerate(e for e in entries if e["split"] == split):
            ids.extend([index] * entry["retained_frames"])
        assert len(ids) == len(features)
        values[split] = {
            "features": features,
            "commands": commands,
            "previous": previous,
            "risks": risks,
            "valid": valid,
            "new": new,
            "classes": classes,
            "stop": stop,
            "corrected": corrected,
            "episode_ids": torch.tensor(ids),
            "expert_speed": expert_speed,
        }
    # Only fixed features remain resident during head optimization.
    del data, new_features
    a.output.mkdir(exist_ok=False)
    cache_path = a.output / "frozen-features.npz"
    np.savez_compressed(
        cache_path,
        **{
            split + "_" + key: value.numpy()
            for split, items in values.items()
            for key, value in items.items()
        },
    )
    risk_path = a.output / "risk-targets.npz"
    np.savez_compressed(
        risk_path,
        **{
            split + "_" + key: values[split][key].numpy()
            for split in values
            for key in ("risks", "valid")
        },
    )
    sources = [Path(__file__)] + [
        Path(__file__).with_name(n)
        for n in (
            "city_maneuver_vision.py",
            "city_multiview.py",
            "city_dual.py",
            "city_policy.py",
            "city_navigation.py",
            "train_city.py",
            "train_city_context_retention.py",
            "train_city_policy_distillation.py",
            "train_city_navigation.py",
            "train_city_multiview.py",
            "train_city_retention_pixels.py",
            "train_city_risk_auxiliary.py",
        )
    ]
    (a.output / "source").mkdir()
    for path in sources:
        shutil.copyfile(path, a.output / "source" / path.name)
    protocol = {
        "task": "Learn categorical left-turn speed and stop choices; freeze other functions",
        "architecture": type(model).__name__,
        "camera_views": old_protocol["camera_views"],
        "camera_preprocessing": old_protocol["camera_preprocessing"],
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {"forward": True, "left": True, "right": False},
        "episodes": entries,
        "holdout_plan": plan,
        "ancestor_protocol": str(initial_path.parent / "protocol.json"),
        "verified_ancestor_protocols": ancestors,
        "initial_checkpoint": str(initial_path),
        "initial_checkpoint_sha256": digest(initial_path),
        "epochs": settings["epochs"],
        "seed": 821,
        "training_device": "CPU left classifier; MPS new RGB features; old features reused",
        "vision_frozen": True,
        "visual_encoders_frozen": ["vision", "left_vision"],
        "trainable_maneuvers": ["left"],
        "left_speed_categories_kmh": list(RISK_SPEEDS_KMH),
        "sample_counts": {split: len(v["features"]) for split, v in values.items()},
        "retention": {
            "replay_teacher_checkpoint": str(initial_path),
            "replay_teacher_sha256": digest(initial_path),
            "feature_cache_sha256": digest(cache_path),
            "old_targets": "Nearest desired-speed class and soft stop from the fixed initial CNN",
            "new_targets": (
                "Completed71 expert labels; nearest forecast-safe target during fitting only. "
                "No-safe rows retain fixed CNN targets"
            ),
            "excluded_replay_routes": plan["training_replay_exclude_routes"],
            "priority_episode_sampling_boost": settings["priority_boost"],
            "validation_cache_not_used_for_gradient_updates": True,
        },
        "left_categorical_training": {
            **settings,
            "feature_cache_protocol_sha256": digest(old_protocol_path),
            "reused_feature_cache_sha256": digest(old_cache_path),
            "source_cache_initial_checkpoint_sha256": digest(cached_initial_path),
            "all_visual_encoder_tensors_identical": True,
            "risk_targets_sha256": digest(risk_path),
            "risk_source_samples_sha256": risk_sources,
            "candidate_speeds_kmh": list(RISK_SPEEDS_KMH),
            "forecast_horizon_s": 4,
            "future_braking_contingencies": False,
            "forecast_inputs_at_runtime": False,
            "runtime_safe_set_projection": False,
            "stop_logit_preserved_at_initialization": True,
            "validation_targets_not_used_for_gradient_updates": True,
        },
        "selection": "Left macro speed MAE +2 new71 macro MAE +2 forecast unsafe-choice rate",
        "source_sha256": {str(p): digest(p) for p in sources},
    }
    (a.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    train = values["train"]
    excluded = torch.from_numpy(
        replay_sampling_exclusions(entries, "train", plan["training_replay_exclude_routes"])
    )
    weights = (
        (train["commands"] == 1).float()
        * (~excluded)
        * torch.where(train["new"], float(settings["priority_boost"]), 1.0)
    )
    assert weights.any()
    optimizer = torch.optim.AdamW(
        model.branches[1].parameters(), lr=settings["learning_rate"], weight_decay=0
    )
    history = []
    best = float("inf")
    for epoch in range(1, settings["epochs"] + 1):
        losses = []
        order = torch.multinomial(weights, int((weights > 0).sum()), replacement=True)
        for indices in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            raw = model.branches[1](train["features"][indices])
            corrected = train["corrected"][indices]
            class_loss = F.cross_entropy(raw[:, :5], train["classes"][indices], reduction="none")
            stop_loss = F.binary_cross_entropy_with_logits(
                raw[:, 5], train["stop"][indices], reduction="none"
            )
            loss = ((class_loss + stop_loss) * torch.where(corrected, 4.0, 1.0)).mean()
            loss += settings["safe_set_loss_weight"] * applied_safe_set_loss(
                raw, train["risks"][indices], train["valid"][indices]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.branches[1].parameters(), 5)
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
            torch.save(saved, a.output / "best.pt")
        if epoch % 20 == 0 or epoch == settings["epochs"]:
            torch.save(saved, a.output / f"epoch-{epoch}.pt")
        (a.output / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    assert all(
        torch.equal(value, before[key])
        for key, value in model.state_dict().items()
        if not key.startswith("branches.1.")
    )
    delta = max(
        float((v - before[k]).abs().max())
        for k, v in model.state_dict().items()
        if k.startswith("branches.1.")
    )
    assert delta > 0
    (a.output / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.perf_counter() - started,
                "best_validation_score": best,
                "parameters": sum(p.numel() for p in model.parameters()),
                "trainable_parameters": sum(
                    p.numel() for p in model.parameters() if p.requires_grad
                ),
                "trained_maneuvers": ["left"],
                "vision_weights_unchanged": True,
                "frozen_maneuver_heads_unchanged": True,
                "max_left_head_weight_change": delta,
                "gradient_eligible_training_observations": int((weights > 0).sum()),
                "new_correction_left_observations": int(
                    ((train["commands"] == 1) & train["corrected"]).sum()
                ),
                "excluded_failed_policy_replay_observations": int(excluded.sum()),
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
