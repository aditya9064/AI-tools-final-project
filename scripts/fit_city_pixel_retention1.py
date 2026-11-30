"""Fit pixel-level corrections, require all thirteen cases, then open a new final suite."""

import json
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    base = Path("results/city-learning/generalization-v1")
    started = time.monotonic()
    while True:
        try:
            records = read(base / "pixel-recovery1-collection.json")
            if len(records) == 8:
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 10800:
            raise TimeoutError("Correction collection incomplete; no fit launched")
        time.sleep(3)
    arrived = {
        Path(item["episode"]).name
        for item in records
        if item["report"].get("status") == "complete" and item["report"].get("outcome") == "arrived"
    }
    if "train-opened72-prefix850" not in arrived:
        raise RuntimeError("Need completed recovery from the recorded late crossing approach")
    if sum(name.startswith("validation") for name in arrived) < 2:
        raise RuntimeError("Need two completed new validation references before fitting")
    corpus = Path("data/city-learning/generalization-pixel-retention1-corpus")
    corpus.mkdir(exist_ok=False)
    selection = []
    seen = set()
    for index, entry in enumerate(read(base / "camera-retention2/protocol.json")["episodes"]):
        if entry["split"] not in {"train", "validation"}:
            continue
        source = Path(entry["episode"]).resolve()
        if source in seen:
            continue
        seen.add(source)
        alias = corpus / (entry["split"] + f"-replay-{index:03d}-" + source.name)
        alias.symlink_to(source, target_is_directory=True)
        selection.append(
            {
                "source": str(source),
                "alias": str(alias),
                "role": "Previous CNN targets with training-only turn moderation",
            }
        )
    for item in records:
        source = Path(item["episode"])
        report = item["report"]
        if (
            report.get("status") == "complete"
            and (source / "frames.npz").exists()
            and (
                report.get("outcome") == "arrived"
                or (not source.name.startswith("validation") and report.get("frames", 0) > 120)
            )
        ):
            alias = corpus / source.name
            alias.symlink_to(source.resolve(), target_is_directory=True)
            selection.append(
                {
                    "source": str(source),
                    "alias": str(alias),
                    "role": "New cautious expert-labeled correction",
                }
            )
    with (base / "pixel1-selection.json").open("x") as stream:
        json.dump(
            {
                "episodes": selection,
                "failed_validation_excluded": True,
                "failed_training_terminal40_excluded_by_loader": True,
            },
            stream,
            indent=2,
        )
    camera = base / "camera-pixel1"
    plan = "config/city_generalization_navigation_v3.json"
    with (base / "training-camera-pixel1.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_retention_pixels",
                "--data",
                str(corpus),
                "--init",
                str(base / "camera-retention2/epoch-60.pt"),
                "--output",
                str(camera),
                "--plan",
                plan,
                "--epochs",
                "12",
                "--vision-lr",
                "0.00001",
                "--head-lr",
                "0.00005",
                "--replay-weight",
                "4",
                "--training-turn-speed",
                "10",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    for name, snapshot in [("dual-pixel1", "best.pt"), ("dual-pixel1-epoch12", "epoch-12.pt")]:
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
        development = base / (name + "-development-summary.json")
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
        if read(development)["passed"]:
            # A failed final suite is never used to choose the other snapshot.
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
                "FROZEN FINAL SUITE FINISHED; inspect every outcome before any new fit", flush=True
            )
            return
    print("No thirteen-case candidate qualified; new final suite stays closed", flush=True)


if __name__ == "__main__":
    main()
