"""Assemble retained CNN functions, then qualify one checkpoint on every native case."""

import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    started = time.monotonic()
    pending = base / "dual-independent2-epoch80-development-summary.json"
    while not pending.exists():
        if time.monotonic() - started > 10800:
            raise TimeoutError("Prior declared candidate still incomplete")
        time.sleep(3)
    if json.loads(pending.read_text())["passed"]:
        print("Prior candidate passed development; skip this candidate", flush=True)
        return
    assert not (base / "holdout-dual-independent2-epoch80-frozen.json").exists()
    active = json.loads((base / "active-experiment.json").read_text())
    active.update(
        headline="Retaining learned forward driving while keeping new right-turn corrections.",
        description=(
            "Independent2 fixed Canal but regressed on city62. Independent3 restores "
            "the retained forward function and keeps the newly trained right head, "
            "both encoders and the left branch. Every native case must be retested."
        ),
        initial_stage="Verifying exact learned head functions",
        preparation_marker="independent3-selection.json",
        preparation_stage="One restored CNN prepared; native qualification pending",
        history="camera-independent3/history.json",
        epochs=0,
        fit_description=(
            "The source head fit trained 80 epochs. This assembly adds zero gradient updates; "
            "no runtime teacher or route-specific model selection."
        ),
        candidates=["dual-independent3"],
    )
    (base / "active-experiment.json").write_text(json.dumps(active, indent=2) + "\n")
    subprocess.run([sys.executable, "scripts/prepare_city_independent3.py"], check=True)
    (base / "independent3-selection.json").write_text(
        json.dumps({"camera": "camera-independent3/best.pt", "new_gradient_updates": 0}) + "\n"
    )
    checkpoint = base / "model-dual-independent3/best.pt"
    subprocess.run(
        [
            sys.executable,
            "scripts/combine_city_cnns.py",
            "--route",
            str(base / "route-cnn-v2/best.pt"),
            "--camera",
            str(base / "camera-independent3/best.pt"),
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
            "dual-independent3",
        ],
        check=True,
    )
    summary = base / "dual-independent3-development-summary.json"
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
            "config/city_generalization_navigation_v3_independent3.json",
            "--development-summary",
            str(summary),
            "--label",
            "holdout-dual-independent3",
        ],
        check=True,
    )
    print("All frozen final outcomes recorded; inspect before any further fitting", flush=True)


if __name__ == "__main__":
    main()
