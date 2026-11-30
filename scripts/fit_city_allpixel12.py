"""Fit all continuous maneuver heads, then test fifteen opened cases and one untouched suite."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch


def main():
    base = Path("results/city-learning/generalization-v1")
    camera = base / "camera-allpixel12"
    plan = "config/city_generalization_navigation_v3_allpixel12.json"
    with (base / "training-camera-allpixel12.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_all_pixels",
                "--plan",
                plan,
                "--output",
                str(camera),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    primary = torch.load(camera / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(camera / "epoch-6.pt", map_location="cpu", weights_only=True)
    distinct = any(
        not torch.equal(value, last["state_dict"][key])
        for key, value in primary["state_dict"].items()
    )
    (base / "allpixel12-snapshot-selection.json").write_text(
        json.dumps(
            {
                "primary_epoch": primary["epoch"],
                "final_epoch": 6,
                "distinct_weights": distinct,
                "primary_sha256": hashlib.sha256((camera / "best.pt").read_bytes()).hexdigest(),
                "last_sha256": hashlib.sha256((camera / "epoch-6.pt").read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    candidates = [("dual-allpixel12", "best.pt")]
    if distinct:
        candidates.append(("dual-allpixel12-epoch6", "epoch-6.pt"))
    for name, snapshot in candidates:
        model = base / ("model-" + name)
        subprocess.run(
            [
                sys.executable,
                "scripts/combine_city_cnns.py",
                "--route",
                str(base / "route-cnn-v2/best.pt"),
                "--camera",
                str(camera / snapshot),
                "--output",
                str(model),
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
                str(model / "best.pt"),
                "--tag",
                name,
            ],
            check=True,
        )
        development = base / (name + "-development-summary.json")
        if json.loads(development.read_text())["passed"]:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/test_city_holdout.py",
                    "--checkpoint",
                    str(model / "best.pt"),
                    "--plan",
                    plan,
                    "--development-summary",
                    str(development),
                    "--label",
                    "holdout-" + name,
                ],
                check=True,
            )
            print(
                "Fresh suite fully recorded; inspect all outcomes before further fitting",
                flush=True,
            )
            return
    print("No residual candidate qualified; fresh suite remains unopened", flush=True)


if __name__ == "__main__":
    main()
