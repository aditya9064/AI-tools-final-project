"""Assemble retained CNN functions, then qualify one checkpoint on every native case."""

import json
import subprocess
import sys
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    subprocess.run([sys.executable, "scripts/prepare_city_independent_vision1.py"], check=True)
    (base / "independent1-selection.json").write_text(
        json.dumps({"camera": "camera-independent1/best.pt", "new_gradient_updates": 0}) + "\n"
    )
    checkpoint = base / "model-dual-independent1/best.pt"
    subprocess.run(
        [
            sys.executable,
            "scripts/combine_city_cnns.py",
            "--route",
            str(base / "route-cnn-v2/best.pt"),
            "--camera",
            str(base / "camera-independent1/best.pt"),
            "--output",
            str(checkpoint.parent),
            "--outer-lane",
            "--side-cameras",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/test_city_development.py",
            "--checkpoint",
            str(checkpoint),
            "--tag",
            "dual-independent1",
        ],
        check=True,
    )
    summary = base / "dual-independent1-development-summary.json"
    if not json.loads(summary.read_text())["passed"]:
        print("Conditional CNN did not qualify; reserved suite stays closed", flush=True)
        return
    subprocess.run(
        [
            sys.executable,
            "scripts/test_city_holdout.py",
            "--checkpoint",
            str(checkpoint),
            "--plan",
            "config/city_generalization_navigation_v3_independent1.json",
            "--development-summary",
            str(summary),
            "--label",
            "holdout-dual-independent1",
        ],
        check=True,
    )
    print("All frozen final outcomes recorded; inspect before any further fitting", flush=True)


if __name__ == "__main__":
    main()
