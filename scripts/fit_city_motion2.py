"""Fit only after completed corrective references, then require ten native city arrivals."""

import json
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    base = Path("results/city-learning/generalization-v1")
    collection = base / "visual-recovery3-collection.json"
    started = time.monotonic()
    while True:
        try:
            records = read(collection)
            if len(records) == 8:
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 5400:
            raise TimeoutError("Corrective collection incomplete; no fit launched")
        time.sleep(5)
    required = {"train-opened62", "train-opened63"}
    arrived = {
        Path(r["episode"]).name
        for r in records
        if r["report"].get("status") == "complete" and r["report"].get("outcome") == "arrived"
    }
    if not required <= arrived:
        raise RuntimeError(
            "The two hard routes need completed corrective references before fitting"
        )
    if sum(n.startswith("validation") for n in arrived) < 2:
        raise RuntimeError("Need at least two new completed validation episodes; no fit launched")
    corpus = Path("data/city-learning/generalization-motion2-corpus-v2")
    corpus.mkdir(exist_ok=False)
    seen = set()
    selected = []
    prior = read(base / "camera-occupancy1/protocol.json")
    for index, entry in enumerate(prior["episodes"]):
        if entry["split"] not in {"train", "validation"}:
            continue
        path = Path(entry["episode"]).resolve()
        if path in seen:
            continue
        seen.add(path)
        name = (
            ("validation-" if entry["split"] == "validation" else "train-")
            + f"replay-{index:03d}-"
            + path.name
        )
        (corpus / name).symlink_to(path, target_is_directory=True)
        selected.append({"source": str(path), "alias": str(corpus / name), "role": "prior replay"})
    for item in records:
        path = Path(item["episode"])
        m = item["report"]
        validation = path.name.startswith("validation")
        if (
            m.get("status") == "complete"
            and (m.get("outcome") == "arrived" or (not validation and m.get("frames", 0) > 120))
            and (path / "frames.npz").exists()
        ):
            (corpus / path.name).symlink_to(path.resolve(), target_is_directory=True)
            selected.append(
                {"source": str(path), "alias": str(corpus / path.name), "role": "new correction"}
            )
    with (base / "motion2-selection.json").open("x") as stream:
        json.dump(
            {
                "episodes": selected,
                "failed_outcomes_retained": True,
                "failed_training_terminal40_excluded_by_loader": True,
                "failed_validation_excluded": True,
            },
            stream,
            indent=2,
        )
    camera = base / "camera-motion2"
    with (base / "training-camera-motion2.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_camera_traffic",
                "--data",
                str(corpus),
                "--output",
                str(camera),
                "--init",
                str(base / "camera-occupancy1/best.pt"),
                "--plan",
                "config/city_generalization_navigation_v2.json",
                "--epochs",
                "12",
                "--side-cameras",
                "--traffic-no-navigation",
                "--occupancy-auxiliary",
                "0.25",
                "--occupancy-motion",
                "--recovery-boost",
                "8",
                "--calibrated-boost",
                "2",
                "--select-effective-speed",
                "--vision-lr",
                "0.00003",
                "--head-lr",
                "0.00015",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    output = base / "model-dual-motion2"
    subprocess.run(
        [
            sys.executable,
            "scripts/combine_city_cnns.py",
            "--route",
            str(base / "route-cnn-v2/best.pt"),
            "--camera",
            str(camera / "best.pt"),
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
            "dual-motion2",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
