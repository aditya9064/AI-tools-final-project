"""Measure training-only longitudinal forecast error from recorded training transitions."""

import argparse
import json
from pathlib import Path

import numpy as np


def transitions(paths):
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for a, b in zip(rows, rows[1:], strict=False):
            if (
                a["next_crash"]
                or a["next_off_road"]
                or abs(a["behavior_action"][0]) > 0.05
                or not 0.5 < a["speed_kmh"] / 3.6 < 6
            ):
                continue
            yield a, b


def samples(paths):
    return np.asarray(
        [
            [a["speed_kmh"] / 3.6, a["behavior_action"][1], b["speed_kmh"] / 3.6]
            for a, b in transitions(paths)
        ]
    )


def legacy_targets(paths):
    targets = []
    for a, _ in transitions(paths):
        reference_controlled = a.get("learner_action") is None or a.get("training_intervention")
        target = (
            a.get("target_speed_label_kmh")
            if reference_controlled
            else a.get("learner_target_speed_kmh")
        )
        action = a["behavior_action"][1]
        if target is None and abs(action) < 0.999:
            target = max(0, a["speed_kmh"] + action / 0.2)
        targets.append(target / 3.6 if target is not None else np.nan)
    return np.asarray(targets)


def predict(values, positive_gain, negative_gain, max_deceleration):
    v, u, _ = values.T
    acceleration = np.where(u >= 0, positive_gain * u, negative_gain * u)
    return np.maximum(0, v + np.maximum(acceleration, -max_deceleration) * 0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-calibration", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/city-learning/generalization-v1/longitudinal-forecast-calibration.json"
        ),
    )
    args = parser.parse_args()
    root = Path("data/city-learning")
    training_paths = sorted(
        (root / "generalization-multiview-recovery1").glob("train*/samples.jsonl")
    )
    training_paths = [
        p
        for p in training_paths
        if json.loads(p.with_name("episode.json").read_text())["status"] == "complete"
    ]
    validation_paths = sorted(
        (root / "generalization-multiview1").glob("validation*/samples.jsonl")
    )
    reused = json.loads(args.reuse_calibration.read_text()) if args.reuse_calibration else None
    if reused:
        training_paths = [Path(p) / "samples.jsonl" for p in reused["training_episodes"]]
        validation_paths = [Path(p) / "samples.jsonl" for p in reused["validation_episodes"]]
    train = samples(training_paths)
    validation = samples(validation_paths)
    u, observed = train[:, 1], (train[:, 2] - train[:, 0]) / 0.1
    positive = (u > 0.1) & (observed > 0)
    positive_gain = float(np.median(observed[positive] / u[positive]))
    best = None
    for negative_gain in np.arange(8.0, 28.01, 0.5):
        for limit in np.arange(8.0, 24.01, 0.5):
            error = float(
                abs(predict(train, positive_gain, negative_gain, limit) - train[:, 2]).mean()
            )
            if best is None or error < best[0]:
                best = (error, float(negative_gain), float(limit))
    if reused:
        params = reused["parameters_fitted_on_training_only"]
        positive_gain = params["positive_action_gain"]
        best = (None, params["negative_action_gain"], params["maximum_deceleration_mps2"])
    result = {
        "purpose": "Training-forecast diagnostic only; no CNN runtime change or driving pass",
        "training_episodes": [str(p.parent) for p in training_paths],
        "validation_episodes": [str(p.parent) for p in validation_paths],
        "training_transitions": len(train),
        "validation_transitions": len(validation),
        "parameters_fitted_on_training_only": {
            "positive_action_gain": positive_gain,
            "negative_action_gain": best[1],
            "maximum_deceleration_mps2": best[2],
        },
    }
    for name, values in [("train", train), ("validation", validation)]:
        v, action, next_v = values.T
        targets = legacy_targets(training_paths if name == "train" else validation_paths)
        known = np.isfinite(targets)
        old_acceleration = np.clip(1.5 * (targets - v), -8, 2.5)
        old = np.maximum(0, v + old_acceleration * 0.1)
        new = predict(values, positive_gain, best[1], best[2])
        braking = (action < -0.1) & known
        result[name] = {
            "paired_comparison_transitions": int(known.sum()),
            "legacy_next_speed_mae_mps": float(abs(old[known] - next_v[known]).mean()),
            "fitted_next_speed_mae_mps": float(abs(new[known] - next_v[known]).mean()),
            "braking_transitions": int(braking.sum()),
            "legacy_braking_mae_mps": float(abs(old[braking] - next_v[braking]).mean()),
            "fitted_braking_mae_mps": float(abs(new[braking] - next_v[braking]).mean()),
        }
    result["legacy_comparison"] = (
        "Recorded desired speeds; saturated actions are never inverted. "
        "Unknown learner targets excluded from paired comparison only."
    )
    result["reused_parameter_fit"] = str(args.reuse_calibration) if reused else None
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
