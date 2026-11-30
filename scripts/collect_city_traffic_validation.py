"""Whole traffic-validation episodes on distinct seeds; never used for fitting."""

import json
import subprocess
import sys
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    results = []
    for name, seed in [("meridian", 2301), ("canal", 2302), ("market", 2303)]:
        output = Path("data/city-learning/generalization-v1") / ("validation-traffic-" + name)
        print("COLLECT VALIDATION", name, flush=True)
        with (base / (output.name + ".log")).open("x") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neurodrive.data.city_learning",
                    "--config",
                    f"config/city-generalization/{name}.json",
                    "--output",
                    str(output),
                    "--traffic-seed",
                    str(seed),
                    "--predictive-yield-teacher",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        report = json.loads((output / "episode.json").read_text())
        results.append({"episode": str(output), "report": report, "exit_code": process.returncode})
        (base / "traffic-validation-collection.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
        print("VALIDATION DATA", name, report.get("outcome", report["status"]), flush=True)
    (base / "traffic-validation-complete.json").write_text(json.dumps({"episodes": len(results)}))


if __name__ == "__main__":
    main()
