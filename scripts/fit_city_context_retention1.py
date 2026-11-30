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
    while not (base / "context1-labels-ready.json").exists():
        if time.monotonic() - started > 1800:
            raise TimeoutError("Recorded-future labels incomplete; no fit")
        time.sleep(3)
    assert read(base / "context1-labels-ready.json")["episodes"] == 12
    corpus = Path("data/city-learning/generalization-context1-corpus")
    corpus.mkdir(exist_ok=False)
    selected = []
    for index, entry in enumerate(read(base / "camera-pixel2/protocol.json")["episodes"]):
        if "replay-" not in Path(entry["episode"]).name:
            continue
        source = Path(entry["episode"]).resolve()
        alias = corpus / (entry["split"] + f"-replay-{index:03d}-" + source.name)
        alias.symlink_to(source, target_is_directory=True)
        selected.append({"source": str(source), "alias": str(alias), "role": "Ancestor replay"})
    for source in sorted(Path("data/city-learning/generalization-context1-labels").iterdir()):
        if not (source / "episode.json").exists():
            continue
        manifest = read(source / "episode.json")
        assert manifest["future_braking_contingencies"] is False
        assert manifest["data_sha256"] == manifest["source_data_sha256"]
        alias = corpus / source.name
        alias.symlink_to(source.resolve(), target_is_directory=True)
        selected.append(
            {"source": str(source), "alias": str(alias), "role": "Training-only future labels"}
        )
    assert len(selected) == 48
    with (base / "context1-selection.json").open("x") as stream:
        json.dump(selected, stream, indent=2)
    camera = base / "camera-context1"
    plan = "config/city_generalization_navigation_v3_context1.json"
    with (base / "training-camera-context1.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_city_context_retention",
                "--data",
                str(corpus),
                "--init",
                str(base / "camera-pixel2/epoch-8.pt"),
                "--replay-teacher",
                str(base / "camera-retention2/epoch-60.pt"),
                "--output",
                str(camera),
                "--plan",
                plan,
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
    primary = torch.load(camera / "best.pt", map_location="cpu", weights_only=True)
    last = torch.load(camera / "epoch-60.pt", map_location="cpu", weights_only=True)
    distinct = any(
        not torch.equal(value, last["state_dict"][key])
        for key, value in primary["state_dict"].items()
    )
    (base / "context1-snapshot-selection.json").write_text(
        json.dumps(
            {
                "primary_epoch": primary["epoch"],
                "final_epoch": 60,
                "distinct_weights": distinct,
                "primary_sha256": hashlib.sha256((camera / "best.pt").read_bytes()).hexdigest(),
                "last_sha256": hashlib.sha256((camera / "epoch-60.pt").read_bytes()).hexdigest(),
            },
            indent=2,
        )
        + "\n"
    )
    candidates = [("dual-context1", "best.pt")]
    if distinct:
        candidates.append(("dual-context1-epoch60", "epoch-60.pt"))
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
