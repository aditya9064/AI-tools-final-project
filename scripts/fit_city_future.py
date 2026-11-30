"""Fit a separate past-only CNN from audited, training-only recorded-future labels."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    base = Path("results/city-learning/generalization-v1")
    raw = Path("data/city-learning/generalization-future2")
    expected = len(
        [
            p
            for p in Path("data/city-learning/generalization-multiview-recovery2-corpus").iterdir()
            if p.is_dir()
        ]
    )
    started = time.monotonic()
    while (
        not (raw / "labeling.json").exists()
        or len(read(raw / "labeling.json")["episodes"]) != expected
    ):
        if time.monotonic() - started > 1800:
            raise TimeoutError("Future-label generation incomplete; no fitting")
        time.sleep(5)
    selected = Path("data/city-learning/generalization-future2-selected")
    selected.mkdir(exist_ok=False)
    for episode in sorted(raw.iterdir()):
        if not episode.is_dir() or not (episode / "episode.json").exists():
            continue
        m = read(episode / "episode.json")
        if m.get("future_braking_contingencies") is not False:
            raise ValueError("Use constant-command labels for this experiment")
        if (
            hashlib.sha256((episode / "samples.jsonl").read_bytes()).hexdigest()
            != m["samples_sha256"]
        ):
            raise ValueError("Relabeled targets changed")
        assert (
            hashlib.sha256((episode / "frames.npz").read_bytes()).hexdigest()
            == m["source_data_sha256"]
        )
        (selected / episode.name).symlink_to(episode.resolve(), target_is_directory=True)
    assert len(list(selected.iterdir())) == expected
    (base / "future2-selection.json").write_text(
        json.dumps(
            {
                "episodes": expected,
                "source_observations_reused_unchanged": True,
                "labels_are_training_only": True,
                "future_braking_contingencies": False,
                "terminal40": (
                    "Original source targets where a full future is unavailable; "
                    "failed-source terminal40 remain excluded"
                ),
                "NPC_future_limitation": (
                    "Fixed to recorded behavior; hypothetical controls not executed"
                ),
                "runtime_inputs": "Past RGB history, speed and map/navigation only",
                "native_acceptance_unchanged": True,
            },
            indent=2,
        )
        + "\n"
    )
    camera = base / "camera-future2"
    with (base / "training-camera-future2.log").open("x") as log:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.models.train_camera_traffic",
                "--data",
                str(selected),
                "--output",
                str(camera),
                "--init",
                str(base / "camera-multiview-recovery2/epoch-12.pt"),
                "--plan",
                "config/city_generalization_navigation_v1.json",
                "--epochs",
                "20",
                "--side-cameras",
                "--recovery-boost",
                "8",
                "--select-effective-speed",
                "--vision-lr",
                "0.00005",
                "--head-lr",
                "0.0003",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    output = base / "model-dual-future2"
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
    shutil.copyfile(base / "future2-selection.json", output / "labeling-selection.json")
    subprocess.run(
        [
            sys.executable,
            "scripts/test_city_development.py",
            "--checkpoint",
            str(output / "best.pt"),
            "--tag",
            "dual-future2",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
