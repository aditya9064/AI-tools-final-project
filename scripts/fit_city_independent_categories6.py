"""Fit the categorical left actor, qualify all opened cases, then one fresh suite."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import torch


def read(path):
    return json.loads(path.read_text())


def main():
    base = Path("results/city-learning/generalization-v1")
    started = time.monotonic()
    while True:
        try:
            records = read(base / "constant-recovery7-collection.json")
            validation = read(base / "constant-validation7-collection.json")
            if len(records) == 2 and len(validation) == 1:
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 10800:
            raise TimeoutError("New71 observations incomplete")
        time.sleep(3)
    arrivals = [x for x in records if x["report"].get("outcome") == "arrived"]
    if not arrivals or not all(x["report"].get("outcome") == "arrived" for x in validation):
        raise RuntimeError("Need completed new71 training and separate traffic validation")
    corpus = Path("data/city-learning/generalization-leftcategories6-new")
    corpus.mkdir(exist_ok=False)
    selected = []
    for item in arrivals + validation:
        source = Path(item["episode"])
        name = (
            "validation-new71-9910"
            if source.name.startswith("validation")
            else "train-priority-new71-" + source.name.removeprefix("train-opened71-")
        )
        alias = corpus / name
        alias.symlink_to(source.resolve(), target_is_directory=True)
        selected.append({"source": str(source), "alias": str(alias), "CNN_qualification": False})
    with (base / "independent6-selection.json").open("x") as f:
        json.dump(selected, f, indent=2)
    camera = base / "camera-independent6"
    plan = "config/city_generalization_navigation_v3_independent6.json"
    with (base / "training-camera-independent6.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_left_categories",
                "--plan",
                plan,
                "--data",
                str(corpus),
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
    (base / "independent6-snapshot-selection.json").write_text(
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
    candidates = [("dual-independent6", "best.pt")]
    if distinct:
        candidates.append(("dual-independent6-epoch80", "epoch-80.pt"))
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
            print("All frozen fresh outcomes recorded; inspect before further fitting", flush=True)
            return
    print("No categorical candidate qualified; fresh suite stays closed", flush=True)


if __name__ == "__main__":
    main()
