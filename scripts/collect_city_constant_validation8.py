"""Collect cautious training references and visit the recorded known30 crossing approach."""

import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    old = Path("config/city-generalization/valid-start-v2")
    learner = base / "model-dual-independent7/best.pt"
    pending = base / "dual-independent7-development-summary.json"
    while not pending.exists():
        time.sleep(3)
    if not any(
        item["case"]["id"] == "regression-meridian-known30" and not item["passed"]
        for item in json.loads(pending.read_text())["cases"]
    ):
        print("No targeted known30 failure; no validation reference collected", flush=True)
        return
    started = time.monotonic()
    while True:
        try:
            if len(json.loads((base / "constant-recovery8-collection.json").read_text())) == 2:
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 10800:
            raise TimeoutError("Training references incomplete")
        time.sleep(3)
    cases = [
        ("validation-known30-9911", old / "meridian.json", 9911, 0),
        ("validation-known30-9912", old / "meridian.json", 9912, 0),
    ]
    with (base / "constant-validation8-plan.json").open("x") as stream:
        json.dump(
            {
                "purpose": "Training-only references; no CNN qualification",
                "learner": str(learner),
                "learner_sha256": hashlib.sha256(learner.read_bytes()).hexdigest(),
                "cases": [[n, str(c), s, w] for n, c, s, w in cases],
                "training_turn_preference_kmh": 10,
                "stopped_recovery_delay": 0,
                "future_braking_contingencies": False,
                "reason": "Constant-command teacher matches the student speed command semantics",
                "prefix": (
                    "Each prefix uses the frozen contextual CNN until its declared recovery step; "
                    "then recovery is enabled"
                ),
                "holdout_plan": json.loads(
                    Path("config/city_generalization_navigation_v3_independent8.json").read_text()
                ),
                "no_runtime_controller_or_evaluation_speed_limit_change": True,
            },
            stream,
            indent=2,
        )
    results = []
    for name, config, seed, warmup in cases:
        output = Path("data/city-learning/generalization-constant-validation8") / name
        print("ASSISTED COLLECTION", name, flush=True)
        with (
            (base / "renderer.lock").open("a") as lock,
            (base / ("constant-validation8-" + name + ".log")).open("x") as log,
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
                    "--constant-command-teacher",
                    "--recover-stopped-learner",
                    "--stopped-recovery-delay",
                    "0",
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
        (base / "constant-validation8-collection.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
        print("ASSISTED RESULT", name, report.get("outcome", report["status"]), flush=True)


if __name__ == "__main__":
    main()
