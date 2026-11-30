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
            records = read(base / "constant-recovery5-collection.json")
            validation = read(base / "constant-validation5-collection.json")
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
    corpus = Path("data/city-learning/generalization-risk1-corpus")
    corpus.mkdir(exist_ok=False)
    selected = []
    for index, entry in enumerate(read(base / "camera-pixel3/protocol.json")["episodes"]):
        source = Path(entry["episode"]).resolve()
        name = Path(entry["episode"]).name
        preserve_expert = any(
            token in name
            for token in ("-priority-constant72-", "-priority-constant63-", "-priority-constant62-")
        ) or name in (
            "validation-constant72-9901",
            "validation-constant63-9902",
            "validation-constant62-9903",
            "validation-constant62-9904",
        )
        alias = corpus / (
            name
            if preserve_expert
            else entry["split"] + f"-replay-preserve-{index:03d}-" + source.name
        )
        alias.symlink_to(source, target_is_directory=True)
        selected.append({"source": str(source), "alias": str(alias), "role": "Prior corpus"})
    for item in records + validation:
        if item["report"].get("status") != "complete" or item["report"].get("outcome") != "arrived":
            continue
        source = Path(item["episode"])
        if source.name.startswith("validation"):
            alias = corpus / "validation-constant62-9905"
            role = "New traffic validation only; layout62 already opened"
        else:
            alias = corpus / (
                "train-priority-constant62-risk-" + source.name.removeprefix("train-opened62-")
            )
            role = "Priority current-policy constant-command training reference"
        alias.symlink_to(source.resolve(), target_is_directory=True)
        selected.append({"source": str(source), "alias": str(alias), "role": role})
    with (base / "risk1-selection.json").open("x") as stream:
        json.dump(selected, stream, indent=2)
    camera = base / "camera-risk1"
    plan = "config/city_generalization_navigation_v3_risk1.json"
    with (base / "training-camera-risk1.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_retention_pixels",
                "--data",
                str(corpus),
                "--init",
                str(base / "camera-pixel3/epoch-8.pt"),
                "--replay-teacher",
                str(base / "camera-retention2/epoch-60.pt"),
                "--output",
                str(camera),
                "--plan",
                plan,
                "--epochs",
                "8",
                "--vision-lr",
                "0.00001",
                "--head-lr",
                "0.00005",
                "--replay-weight",
                "4",
                "--causal-navigation",
                "--training-turn-speed",
                "18",
                "--priority-boost",
                "3",
                "--risk-auxiliary-weight",
                "0.25",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    primary = torch.load(camera / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(camera / "epoch-8.pt", map_location="cpu", weights_only=True)
    distinct = any(
        not torch.equal(value, last["state_dict"][key])
        for key, value in primary["state_dict"].items()
    )
    (base / "risk1-snapshot-selection.json").write_text(
        json.dumps(
            {
                "primary_epoch": primary["epoch"],
                "final_epoch": 8,
                "distinct_weights": distinct,
                "primary_sha256": hashlib.sha256((camera / "best.pt").read_bytes()).hexdigest(),
                "last_sha256": hashlib.sha256((camera / "epoch-8.pt").read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    candidates = [("dual-risk1", "best.pt")]
    if distinct:
        candidates.append(("dual-risk1-epoch8", "epoch-8.pt"))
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
