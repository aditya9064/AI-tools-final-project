"""Fit current-policy corrections, then test complete candidates without mixing passes."""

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
            records = read(base / "visual-recovery4-collection.json")
            if len(records) == 7:
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 7200:
            raise TimeoutError("New correction collection did not finish; no fit launched")
        time.sleep(3)
    arrived = {
        Path(r["episode"]).name
        for r in records
        if r["report"].get("status") == "complete" and r["report"].get("outcome") == "arrived"
    }
    if "train-market1062" not in arrived or sum(n.startswith("validation") for n in arrived) < 2:
        raise RuntimeError("Need completed Market1062 correction and two validation references")
    corpus = Path("data/city-learning/generalization-retention2-corpus")
    corpus.mkdir(exist_ok=False)
    previous = read(base / "camera-retention1/protocol.json")
    seen = set()
    selection = []
    for index, entry in enumerate(previous["episodes"]):
        if entry["split"] not in {"train", "validation"}:
            continue
        source = Path(entry["episode"]).resolve()
        if source in seen:
            continue
        seen.add(source)
        alias = corpus / (entry["split"] + f"-replay-{index:03d}-" + source.name)
        alias.symlink_to(source, target_is_directory=True)
        selection.append(
            {"source": str(source), "alias": str(alias), "role": "previous CNN control retention"}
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
                    "role": "new expert-labeled correction",
                }
            )
    with (base / "retention2-selection.json").open("x") as stream:
        json.dump(
            {
                "episodes": selection,
                "failed_validation_excluded": True,
                "failed_training_terminal40_excluded_by_loader": True,
            },
            stream,
            indent=2,
        )
    camera = base / "camera-retention2"
    with (base / "training-camera-retention2.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_retention",
                "--data",
                str(corpus),
                "--init",
                str(base / "camera-retention1/epoch-60.pt"),
                "--output",
                str(camera),
                "--plan",
                "config/city_generalization_navigation_v2_retention2.json",
                "--epochs",
                "60",
                "--lr",
                "0.00005",
                "--replay-weight",
                "4",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    # Both alternatives are declared before fitting. Each must pass all ten alone.
    for name, snapshot in [
        ("dual-retention2", "best.pt"),
        ("dual-retention2-epoch60", "epoch-60.pt"),
    ]:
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
        summary = read(base / (name + "-development-summary.json"))
        if summary["passed"]:
            print("ELIGIBLE FROZEN CANDIDATE", str(output / "best.pt"), flush=True)
            return
    print("Neither complete candidate qualifies; final suite remains closed", flush=True)


if __name__ == "__main__":
    main()
