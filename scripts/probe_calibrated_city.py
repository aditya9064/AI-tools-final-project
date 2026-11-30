"""Test the measured-dynamics training reference; never count these as CNN passes."""

import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    cases = [
        ("train-market", "market", 1062),
        ("train-meridian1052", "meridian", 1052),
        ("validation-market", "validation-market", 4402),
    ]
    with (base / "calibrated1-plan.json").open("x") as stream:
        json.dump(
            {
                "purpose": (
                    "Measured-dynamics reference and training data only; no CNN qualification"
                ),
                "calibration": "longitudinal-forecast-calibration-v1.json",
                "cases": cases,
            },
            stream,
            indent=2,
        )
    # Avoid adding a fourth renderer to the ongoing collection and native tests.
    started = time.monotonic()
    while not (base / "camera-multiview-recovery1/protocol.json").exists():
        if time.monotonic() - started > 2400:
            raise TimeoutError("Previous corrective collection did not reach fitting")
        time.sleep(5)
    results = []
    for name, config, seed in cases:
        output = Path("data/city-learning/generalization-calibrated1") / name
        print("CALIBRATED REFERENCE", name, flush=True)
        with (base / ("calibrated1-" + name + ".log")).open("x") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neurodrive.data.city_learning",
                    "--config",
                    f"config/city-generalization/{config}.json",
                    "--output",
                    str(output),
                    "--traffic-seed",
                    str(seed),
                    "--predictive-yield-teacher",
                    "--smooth-route-teacher",
                    "--side-cameras",
                    "--outer-lane-reference",
                    "--calibrated-dynamics",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        report = json.loads((output / "episode.json").read_text())
        results.append(
            {
                "episode": str(output),
                "report": report,
                "exit_code": process.returncode,
                "CNN_pass": False,
            }
        )
        (base / "calibrated1-collection.json").write_text(json.dumps(results, indent=2) + "\n")
        print("REFERENCE RESULT", name, report.get("outcome"), flush=True)


if __name__ == "__main__":
    main()
