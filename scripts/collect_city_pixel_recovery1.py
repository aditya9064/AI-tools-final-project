"""Collect cautious training references and visit the recorded late crossing approach."""

import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    old = Path("config/city-generalization/valid-start-v2")
    new = Path("config/city-generalization/valid-start-v3")
    learner = base / "model-dual-retention2-epoch60/best.pt"
    for name, source, seed in [
        ("train-market74", "market", 74),
        ("validation-canal76", "canal", 76),
        ("validation-market77", "market", 77),
        ("validation-junction78", "junction", 78),
    ]:
        config = json.loads((old / (source + ".json")).read_text())
        config.update(seed=seed, name="Correction layout " + str(seed))
        with (new / (name + ".json")).open("x") as stream:
            json.dump(config, stream, indent=2)
    cases = [
        ("train-opened72-prefix850", old / "reserved-v2-2.json", 3052, 850),
        ("train-opened72-immediate", old / "reserved-v2-2.json", 3052, 0),
        ("train-opened73", old / "reserved-v2-3.json", 3053, 0),
        ("train-market1062", old / "market.json", 1062, 0),
        ("train-market74", new / "train-market74.json", 8801, 0),
        ("validation-canal76", new / "validation-canal76.json", 8803, 0),
        ("validation-market77", new / "validation-market77.json", 8804, 0),
        ("validation-junction78", new / "validation-junction78.json", 8805, 0),
    ]
    with (base / "pixel-recovery1-plan.json").open("x") as stream:
        json.dump(
            {
                "purpose": "Training-only references; no CNN qualification",
                "learner": str(learner),
                "learner_sha256": hashlib.sha256(learner.read_bytes()).hexdigest(),
                "cases": [[n, str(c), s, w] for n, c, s, w in cases],
                "training_turn_preference_kmh": 10,
                "prefix": (
                    "First 850 decisions of the failed approach use the frozen CNN; "
                    "then recovery is enabled"
                ),
                "holdout_plan": json.loads(
                    Path("config/city_generalization_navigation_v3.json").read_text()
                ),
                "no_runtime_controller_or_evaluation_speed_limit_change": True,
            },
            stream,
            indent=2,
        )
    results = []
    for name, config, seed, warmup in cases:
        output = Path("data/city-learning/generalization-pixel-recovery1") / name
        print("ASSISTED COLLECTION", name, flush=True)
        with (
            (base / "renderer.lock").open("a") as lock,
            (base / ("pixel-recovery1-" + name + ".log")).open("x") as log,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX)
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neurodrive.data.city_learning",
                    "--config",
                    str(config),
                    "--output",
                    str(output),
                    "--traffic-seed",
                    str(seed),
                    "--learner-checkpoint",
                    str(learner),
                    "--predictive-yield-teacher",
                    "--smooth-route-teacher",
                    "--side-cameras",
                    "--outer-lane-reference",
                    "--calibrated-dynamics",
                    "--recover-stopped-learner",
                    "--stopped-recovery-delay",
                    "25",
                    "--recovery-lateral",
                    "4.5",
                    "--recovery-heading",
                    "0.7",
                    "--recovery-disagreement",
                    "0.8",
                    "--training-turn-speed",
                    "10",
                    "--recovery-start-step",
                    str(warmup),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        path = output / "episode.json"
        report = json.loads(path.read_text()) if path.exists() else {"status": "missing_report"}
        results.append(
            {
                "episode": str(output),
                "report": report,
                "exit_code": process.returncode,
                "CNN_qualification": False,
            }
        )
        (base / "pixel-recovery1-collection.json").write_text(json.dumps(results, indent=2) + "\n")
        print("ASSISTED RESULT", name, report.get("outcome", report["status"]), flush=True)


if __name__ == "__main__":
    main()
