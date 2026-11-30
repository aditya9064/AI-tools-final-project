"""Fit corrective learner-state examples if the first navigation CNN fails development."""

import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    start = time.monotonic()
    while not (base / "nav-recovery1-collection-complete.json").exists():
        if time.monotonic() - start > 2400:
            raise RuntimeError("Recovery collection timeout")
        time.sleep(5)
    while True:
        path = base / "development-navigation1.json"
        cases = json.loads(path.read_text()) if path.exists() else []
        if any(not c["passed"] for c in cases):
            break
        if len(cases) == 7:
            print("SKIPPED: initial navigation CNN passed all development cases", flush=True)
            return
        if time.monotonic() - start > 3600:
            raise RuntimeError("Development gate timeout")
        time.sleep(5)
    model = base / "model-navigation2"
    initial = base / "model-navigation1/best.pt"
    assert (initial.parent / "training.json").exists()
    args = [
        sys.executable,
        "-m",
        "neurodrive.models.train_city_navigation",
        "--data",
        "data/city-learning/generalization-nav-recovery1",
        "--output",
        str(model),
        "--init",
        str(initial),
        "--plan",
        "config/city_generalization_navigation_v1.json",
        "--epochs",
        "30",
        "--head-lr",
        ".0002",
        "--vision-lr",
        ".00003",
    ]
    print("TRAIN CORRECTIVE ROUND", flush=True)
    with (base / "training-navigation2.log").open("x") as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    with (base / "development-navigation2.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "scripts/test_city_development.py",
                "--checkpoint",
                str(model / "best.pt"),
                "--tag",
                "navigation2",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    print("CORRECTIVE ROUND COMPLETE", flush=True)


if __name__ == "__main__":
    main()
