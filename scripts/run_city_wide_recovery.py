"""Collect wider recovery states, fit v4, and test learned controls without a supervisor."""

import json
import subprocess
import sys
import time
from pathlib import Path


def execute(args, log):
    print("RUN", " ".join(args), flush=True)
    with Path(log).open("x") as stream:
        subprocess.run([sys.executable, *args], stdout=stream, stderr=subprocess.STDOUT, check=True)


def main():
    first = Path("data/city-learning/v4/train-dagger-wide-a/episode.json")
    started = time.monotonic()
    while json.loads(first.read_text()).get("status") == "in_progress":
        if time.monotonic() - started > 900:
            raise RuntimeError("Collection timed out")
        time.sleep(5)
    for name, offset, perturb in [("b", -0.35, False), ("c", 0.35, False), ("d", 0, True)]:
        args = [
            "-m",
            "neurodrive.data.city_learning",
            "--output",
            f"data/city-learning/v4/train-dagger-wide-{name}",
            "--traffic-seed",
            "30",
            "--lateral",
            str(offset),
            "--learner-checkpoint",
            "results/city-learning/model-v3/best.pt",
            "--recovery-lateral",
            "1.8",
            "--recovery-heading",
            ".4",
            "--recovery-disagreement",
            ".4",
        ]
        if perturb:
            args.append("--perturb")
        execute(args, f"results/city-learning/train-dagger-wide-{name}.log")
    execute(
        [
            "-m",
            "neurodrive.models.train_city",
            "--data",
            "data/city-learning/v4",
            "--output",
            "results/city-learning/model-v4",
            "--epochs",
            "60",
            "--control-mode",
            "target-speed",
            "--init",
            "results/city-learning/model-v3/best.pt",
            "--recovery-boost",
            "12",
        ],
        "results/city-learning/training-v4.log",
    )
    for checkpoint in ["best", "final"]:
        output = f"results/city-learning/validation-v4-{checkpoint}-traffic"
        execute(
            [
                "-m",
                "neurodrive.simulator.city",
                "--controller",
                "city-cnn",
                "--checkpoint",
                f"results/city-learning/model-v4/{checkpoint}.pt",
                "--traffic-seed",
                "30",
                "--light-traffic",
                "--output",
                output,
            ],
            output + ".log",
        )
        report = json.loads((Path(output) / "report.json").read_text())
        print("RESULT", checkpoint, report["outcome"], report["final_route_completion"], flush=True)
    print("WIDE RECOVERY COMPLETE", flush=True)


if __name__ == "__main__":
    main()
