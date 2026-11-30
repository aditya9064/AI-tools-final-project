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
            records = read(base / "pixel-recovery3-collection.json")
            if len(records) == 2:
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 10800:
            raise TimeoutError("Correction collection incomplete; no fit launched")
        time.sleep(3)
    prefix = Path(
        "data/city-learning/generalization-pixel-recovery3-prefixes/train-opened72-early-recovery"
    )
    prefix_manifest = read(prefix / "episode.json")
    assert prefix_manifest["source_outcome"] == "crash"
    assert prefix_manifest["CNN_qualification"] is False
    assert prefix_manifest["source_terminal_decisions_excluded_total"] == 140
    assert prefix_manifest["expert_labels_require_safe_forecast"] is True
    prior = read(base / "camera-retention3/protocol.json")["episodes"]
    prior_corrections = [e for e in prior if "replay-" not in Path(e["episode"]).name]
    if len(prior_corrections) != 10 or any(
        e["manifest"].get("outcome") != "arrived" for e in prior_corrections
    ):
        raise RuntimeError("Expected ten completed prior correction references")
    corpus = Path("data/city-learning/generalization-pixel-retention2-corpus")
    corpus.mkdir(exist_ok=False)
    selection = []
    seen = set()
    for index, entry in enumerate(read(base / "camera-retention3/protocol.json")["episodes"]):
        if entry["split"] not in {"train", "validation"}:
            continue
        source = Path(entry["episode"]).resolve()
        if source in seen:
            continue
        seen.add(source)
        alias = corpus / (
            entry["split"] + f"-replay-{index:03d}-" + source.name
            if "replay-" in Path(entry["episode"]).name
            else source.name
        )
        alias.symlink_to(source, target_is_directory=True)
        selection.append(
            {
                "source": str(source),
                "alias": str(alias),
                "role": "Retain old replay targets; consolidate recent expert corrections",
            }
        )
    for item in records:
        source = Path(item["episode"])
        report = item["report"]
        if (
            report.get("status") == "complete"
            and (source / "frames.npz").exists()
            and report.get("outcome") == "arrived"
        ):
            alias = corpus / ("train-pixel2-" + source.name.removeprefix("train-"))
            alias.symlink_to(source.resolve(), target_is_directory=True)
            selection.append(
                {
                    "source": str(source),
                    "alias": str(alias),
                    "role": "New cautious expert-labeled correction",
                }
            )
    alias = corpus / "train-pixel2-bounded-prefix72"
    alias.symlink_to(prefix.resolve(), target_is_directory=True)
    selection.append(
        {
            "source": str(prefix),
            "alias": str(alias),
            "role": (
                "Failed source outcome retained; exclude final 140 decisions; "
                "expert targets only at forecast-safe states, otherwise ancestor-CNN replay"
            ),
        }
    )
    with (base / "pixel2-selection.json").open("x") as stream:
        json.dump(
            {
                "episodes": selection,
                "failed_validation_excluded": True,
                "new_failed_references_wholly_excluded_except_explicit_bounded_prefix": True,
                "reason": (
                    "No-safe-candidate forecasts occur before terminal40 "
                    "in delayed-recovery failures"
                ),
            },
            stream,
            indent=2,
        )
    camera = base / "camera-pixel2"
    plan = "config/city_generalization_navigation_v3_pixel2.json"
    with (base / "training-camera-pixel2.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_retention_pixels",
                "--data",
                str(corpus),
                "--init",
                str(base / "camera-retention3/best.pt"),
                "--output",
                str(camera),
                "--plan",
                plan,
                "--epochs",
                "8",
                "--vision-lr",
                "0.000002",
                "--head-lr",
                "0.00002",
                "--replay-teacher",
                str(base / "camera-retention2/epoch-60.pt"),
                "--training-turn-speed",
                "18",
                "--replay-weight",
                "4",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    for name, snapshot in [
        ("dual-pixel2", "best.pt"),
        ("dual-pixel2-epoch8", "epoch-8.pt"),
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
