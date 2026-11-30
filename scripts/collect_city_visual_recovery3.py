"""Gather corrections on opened routes under the declared valid-start v2 protocol."""

import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    configs = Path("config/city-generalization/valid-start-v2")
    learner = base / "model-dual-occupancy1/best.pt"
    cases = [
        ("train-opened61", "reserved-1", 2051),
        ("train-opened62", "reserved-2", 2052),
        ("train-opened63", "reserved-3", 2053),
        ("train-market7501", "market", 7501),
        ("validation-canal7401", "validation-canal", 7401),
        ("validation-market7402", "validation-market", 7402),
        ("validation-junction7403", "validation-junction", 7403),
        ("validation-market66", "validation-market66", 7404),
    ]
    config = json.loads((configs / "validation-market.json").read_text())
    config.update(seed=66, name="Traffic Validation Layout 66")
    with (configs / "validation-market66.json").open("x") as stream:
        json.dump(config, stream, indent=2)
    plan = {
        "purpose": "Expert-annotated learner states; never CNN qualification",
        "learner_checkpoint": str(learner),
        "learner_sha256": hashlib.sha256(learner.read_bytes()).hexdigest(),
        "cases": cases,
        "holdout_plan": json.loads(
            Path("config/city_generalization_navigation_v2.json").read_text()
        ),
        "teacher": "Calibrated 4-second multi-speed forecasts; cautious approach",
        "recovery": "Immediate necessary braking; 25-decision mistaken-stop delay",
        "initial_scene": "Opt-in exact body-overlap repair; all NPCs retained",
    }
    with (base / "visual-recovery3-plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
    results = []
    for name, config, seed in cases:
        output = Path("data/city-learning/generalization-visual-recovery3") / name
        print("ASSISTED COLLECTION", name, flush=True)
        with (
            (base / "renderer.lock").open("a") as lock,
            (base / ("visual-recovery3-" + name + ".log")).open("x") as log,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX)
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neurodrive.data.city_learning",
                    "--config",
                    str(configs / (config + ".json")),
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
        (base / "visual-recovery3-collection.json").write_text(json.dumps(results, indent=2) + "\n")
        print("ASSISTED RESULT", name, report.get("outcome", report["status"]), flush=True)
    print("Collection finished; inspect references before fitting", flush=True)


if __name__ == "__main__":
    main()
