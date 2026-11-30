"""Collect targeted crossing corrections, retain the residual actor, then test frozen snapshots."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch


def main():
    base = Path("results/city-learning/generalization-v1")
    camera = base / "camera-independent9"
    plan = "config/city_generalization_navigation_v3_independent9.json"
    started = time.monotonic()
    while True:
        try:
            training = json.loads((base / "constant-recovery9-collection.json").read_text())
            validation = json.loads((base / "constant-validation9-collection.json").read_text())
            additional = json.loads((base / "constant-recovery9b-collection.json").read_text())
            if len(training) == 2 and len(validation) == 2 and len(additional) == 1:
                training += additional
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 10800:
            raise TimeoutError("Targeted known30 training/validation collection incomplete")
        time.sleep(3)
    arrivals = [r for r in training if r["report"].get("outcome") == "arrived"]
    valid_arrivals = [r for r in validation if r["report"].get("outcome") == "arrived"]
    if not arrivals or not valid_arrivals:
        raise RuntimeError("Need completed corrective training and separate validation references")
    corpus = Path("data/city-learning/generalization-leftresidual9-new")
    corpus.mkdir(exist_ok=False)
    selection = []
    for item in arrivals + valid_arrivals:
        source = Path(item["episode"])
        alias = corpus / source.name
        alias.symlink_to(source.resolve(), target_is_directory=True)
        selection.append({"source": str(source), "alias": str(alias), "CNN_qualification": False})
    with (base / "independent9-selection.json").open("x") as stream:
        json.dump(selection, stream, indent=2)
    with (base / "training-camera-independent9.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_left_stops",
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
    (base / "independent9-snapshot-selection.json").write_text(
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
    candidates = [("dual-independent9", "best.pt")]
    if distinct:
        candidates.append(("dual-independent9-epoch80", "epoch-80.pt"))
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
