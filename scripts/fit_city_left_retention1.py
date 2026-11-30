"""Fit contextual traffic heads, test every opened case, then one untouched suite."""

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
            records = read(base / "constant-recovery2-collection.json")
            validation = read(base / "constant-validation2-collection.json")
            if len(records) == 2 and len(validation) == 1:
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 10800:
            raise TimeoutError("New constant-command reference collection incomplete")
        time.sleep(3)
    train_arrivals = [x for x in records if x["report"].get("outcome") == "arrived"]
    if not train_arrivals:
        raise RuntimeError("Need at least one complete current-policy correction")
    corpus = Path("data/city-learning/generalization-left1-corpus")
    corpus.mkdir(exist_ok=False)
    selected = []
    for index, entry in enumerate(read(base / "camera-maneuver2/protocol.json")["episodes"]):
        source = Path(entry["episode"]).resolve()
        name = Path(entry["episode"]).name
        preserve_expert = "-priority-constant72-" in name or name == "validation-constant72-9901"
        alias = corpus / (
            name if preserve_expert else entry["split"] + f"-replay-preserve-{index:03d}-" + name
        )
        alias.symlink_to(source, target_is_directory=True)
        selected.append({"source": str(source), "alias": str(alias), "role": "Prior corpus"})
    for item in records + validation:
        if item["report"].get("status") != "complete" or item["report"].get("outcome") != "arrived":
            continue
        source = Path(item["episode"])
        if source.name.startswith("validation"):
            alias = corpus / "validation-constant63-9902"
            role = "New traffic validation only; layout63 already opened"
        else:
            alias = corpus / (
                "train-priority-constant63-" + source.name.removeprefix("train-opened63-")
            )
            role = "Priority current-policy constant-command training reference"
        alias.symlink_to(source.resolve(), target_is_directory=True)
        selected.append({"source": str(source), "alias": str(alias), "role": role})
    with (base / "left1-selection.json").open("x") as stream:
        json.dump(selected, stream, indent=2)
    camera = base / "camera-left1"
    plan = "config/city_generalization_navigation_v3_left1.json"
    with (base / "training-camera-left1.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_context_retention",
                "--data",
                str(corpus),
                "--init",
                str(base / "camera-maneuver2/best.pt"),
                "--replay-teacher",
                str(base / "camera-maneuver2/best.pt"),
                "--output",
                str(camera),
                "--plan",
                plan,
                "--epochs",
                "80",
                "--lr",
                "0.0001",
                "--replay-weight",
                "1",
                "--train-maneuvers",
                "left",
                "--priority-boost",
                "3",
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
    (base / "left1-snapshot-selection.json").write_text(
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
    candidates = [("dual-left1", "best.pt")]
    if distinct:
        candidates.append(("dual-left1-epoch80", "epoch-80.pt"))
    for name, snapshot in candidates:
        output = base / ("model-" + name)
        subprocess.run(
            [
                sys.executable,
                "scripts/combine_city_cnns.py",
                "--route",
                str(base / "route-cnn-v2/best.pt"),
                "--camera",
                str(camera / snapshot),
                "--output",
                str(output),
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
                str(output / "best.pt"),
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
                    str(output / "best.pt"),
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
                "FROZEN FINAL SUITE FINISHED; inspect all outcomes before further fitting",
                flush=True,
            )
            return
    print("No contextual candidate qualified; untouched suite stays closed", flush=True)


if __name__ == "__main__":
    main()
