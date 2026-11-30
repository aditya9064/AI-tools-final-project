"""Distill successful learned functions, then independently qualify one frozen CNN."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_text())


def main():
    base = Path("results/city-learning/generalization-v1")
    camera = base / "camera-independent5"
    plan = "config/city_generalization_navigation_v3_independent5.json"
    (base / "independent5-selection.json").write_text(
        json.dumps(
            {
                "protocol": plan,
                "epochs": 80,
                "candidates": ["validation-selected", "final80 if distinct"],
                "raw_expert_labels_used_in_this_fit": False,
            }
        )
        + "\n"
    )
    with (base / "training-camera-independent5.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_policy_distillation",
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
    last = torch.load(camera / "epoch-80.pt", map_location="cpu", weights_only=True)
    distinct = any(
        not torch.equal(value, last["state_dict"][key])
        for key, value in primary["state_dict"].items()
    )
    (base / "independent5-snapshot-selection.json").write_text(
        json.dumps(
            {
                "primary_epoch": primary["epoch"],
                "final_epoch": 80,
                "distinct_weights": distinct,
                "primary_sha256": hashlib.sha256((camera / "best.pt").read_bytes()).hexdigest(),
                "last_sha256": hashlib.sha256((camera / "epoch-80.pt").read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    candidates = [("dual-independent5", "best.pt")]
    if distinct:
        candidates.append(("dual-independent5-epoch80", "epoch-80.pt"))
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
        if read(development)["passed"]:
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
            print("All fresh outcomes recorded; inspect before any further fitting", flush=True)
            return
    print("No distilled candidate qualified; fresh suite stays closed", flush=True)


if __name__ == "__main__":
    main()
