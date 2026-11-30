"""Train and validate only after the declared city corpus finishes. No final test yet."""

import json
import subprocess
import sys
import time
from pathlib import Path


def execute(command, log):
    print("RUNNING", " ".join(command), flush=True)
    with Path(log).open("x") as file:
        result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"Stage failed; inspect {log}")


def main():
    started = time.monotonic()
    while True:
        p = Path("results/city-learning/collection-v1/summary.json")
        try:
            records = json.loads(p.read_text()) if p.exists() else []
        except json.JSONDecodeError:
            records = []
        if records and records[-1]["episode"] == "validation-traffic-b":
            break
        if time.monotonic() - started > 2400:
            raise RuntimeError("Collection timeout; inspect attempts.")
        time.sleep(5)
    execute(
        [sys.executable, "-m", "neurodrive.models.train_city"],
        "results/city-learning/training-v1.log",
    )
    for name, seed, traffic in [
        ("empty", 1020, False),
        ("traffic-a", 1021, True),
        ("traffic-b", 1022, True),
    ]:
        command = [
            sys.executable,
            "-m",
            "neurodrive.simulator.city",
            "--controller",
            "city-cnn",
            "--checkpoint",
            "results/city-learning/model-v1/best.pt",
            "--traffic-seed",
            str(seed),
            "--output",
            f"results/city-learning/validation-v1-{name}",
        ]
        if traffic:
            command.append("--light-traffic")
        execute(command, f"results/city-learning/validation-v1-{name}.log")
        report = json.loads(
            Path(f"results/city-learning/validation-v1-{name}/report.json").read_text()
        )
        print(
            "VALIDATION",
            name,
            report.get("outcome"),
            report.get("final_route_completion"),
            flush=True,
        )
    print("CITY DEVELOPMENT ROUND COMPLETE; FINAL TESTS NOT OPENED", flush=True)


if __name__ == "__main__":
    main()
