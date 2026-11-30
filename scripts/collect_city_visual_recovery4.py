"""Record current-CNN corrections, including the late Market crossing failure."""

import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    configs = Path("config/city-generalization/valid-start-v2")
    learner = base / "model-dual-retention1-epoch60/best.pt"
    cases = [
        ("train-market1062", "market", 1062),
        ("train-opened63", "reserved-3", 2053),
        ("train-market68", "retention2-market68", 7801),
        ("train-junction69", "retention2-junction69", 7802),
        ("validation-canal65", "retention2-canal65", 7803),
        ("validation-market66", "retention2-market66", 7804),
        ("validation-junction67", "retention2-junction67", 7805),
    ]
    for name, source, seed in [
        ("market68", "market", 68),
        ("junction69", "junction", 69),
        ("canal65", "canal", 65),
        ("market66", "market", 66),
        ("junction67", "junction", 67),
    ]:
        config = json.loads((configs / (source + ".json")).read_text())
        config.update(seed=seed, name="Correction layout " + name)
        with (configs / ("retention2-" + name + ".json")).open("x") as stream:
            json.dump(config, stream, indent=2)
    plan = {
        "purpose": "Expert annotations on current CNN states; never CNN qualification",
        "learner_checkpoint": str(learner),
        "learner_sha256": hashlib.sha256(learner.read_bytes()).hexdigest(),
        "cases": cases,
        "holdout_plan": json.loads(
            Path("config/city_generalization_navigation_v2_retention2.json").read_text()
        ),
        "teacher": "Calibrated four-second multi-speed training forecasts",
        "previous_failure": "dual-retention1-epoch60-dev-market/report.json",
        "all_outcomes_retained": True,
    }
    with (base / "visual-recovery4-plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
    results = []
    for name, config, seed in cases:
        output = Path("data/city-learning/generalization-visual-recovery4") / name
        print("ASSISTED COLLECTION", name, flush=True)
        with (
            (base / "renderer.lock").open("a") as lock,
            (base / ("visual-recovery4-" + name + ".log")).open("x") as log,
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
        (base / "visual-recovery4-collection.json").write_text(json.dumps(results, indent=2) + "\n")
        print("ASSISTED RESULT", name, report.get("outcome", report["status"]), flush=True)


if __name__ == "__main__":
    main()
