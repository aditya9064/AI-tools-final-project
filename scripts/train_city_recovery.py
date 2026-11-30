"""Wait for the declared recovery corpus, fit the next version, then test without interventions."""

import json
import subprocess
import sys
import time
from pathlib import Path


def execute(command, log_path):
    print("RUNNING", " ".join(command), flush=True)
    with Path(log_path).open("x") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)


def main():
    started = time.monotonic()
    path = Path("data/city-learning/v3/train-dagger-c/episode.json")
    while True:
        try:
            r = json.loads(path.read_text()) if path.exists() else {}
        except json.JSONDecodeError:
            r = {}
        if r.get("status") in {"complete", "failed"}:
            break
        if time.monotonic() - started > 1800:
            raise RuntimeError("Recovery collection timeout.")
        time.sleep(5)
    execute(
        [
            sys.executable,
            "-m",
            "neurodrive.models.train_city",
            "--data",
            "data/city-learning/v3",
            "--output",
            "results/city-learning/model-v3",
            "--epochs",
            "60",
            "--control-mode",
            "target-speed",
            "--init",
            "results/city-learning/model-v2/best.pt",
        ],
        "results/city-learning/training-v3.log",
    )
    for label, traffic in [("empty", False), ("known-traffic", True)]:
        command = [
            sys.executable,
            "-m",
            "neurodrive.simulator.city",
            "--controller",
            "city-cnn",
            "--checkpoint",
            "results/city-learning/model-v3/best.pt",
            "--traffic-seed",
            "30",
            "--output",
            f"results/city-learning/validation-v3-{label}",
        ]
        if traffic:
            command.append("--light-traffic")
        execute(command, f"results/city-learning/validation-v3-{label}.log")
        report = json.loads(
            Path(f"results/city-learning/validation-v3-{label}/report.json").read_text()
        )
        print("VALIDATION", label, report["outcome"], report["final_route_completion"], flush=True)
    print("RECOVERY ROUND COMPLETE", flush=True)


if __name__ == "__main__":
    main()
