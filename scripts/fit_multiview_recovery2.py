"""Collect mistaken-stop histories and fit a separately frozen follow-up CNN."""

import json
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    base = Path("results/city-learning/generalization-v1")
    root = Path("data/city-learning/generalization-multiview-recovery2")
    learner = base / "model-multiview-recovery-epoch5/best.pt"
    cases = [
        ("train-known30-delay25", "meridian", 30),
        ("validation-junction-delay25", "validation-junction", 5403),
    ]
    with (base / "multiview-recovery2-plan.json").open("x") as stream:
        json.dump(
            {
                "task": "Assisted training only; no CNN qualification",
                "learner": str(learner),
                "cases": cases,
                "resume_delay_decisions": 25,
                "braking_and_geometry_recovery": "immediate",
                "native_gate_unchanged": True,
            },
            stream,
            indent=2,
        )
    results = []
    for name, config, seed in cases:
        output = root / name
        print("DELAYED RESUME TRAINING", name, flush=True)
        with (base / ("multiview-recovery2-" + name + ".log")).open("x") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neurodrive.data.city_learning",
                    "--config",
                    f"config/city-generalization/{config}.json",
                    "--output",
                    str(output),
                    "--traffic-seed",
                    str(seed),
                    "--learner-checkpoint",
                    str(learner),
                    "--predictive-yield-teacher",
                    "--smooth-route-teacher",
                    "--side-cameras",
                    "--outer-lane-reference",
                    "--calibrated-dynamics",
                    "--recover-stopped-learner",
                    "--stopped-recovery-delay",
                    "25",
                    "--recovery-lateral",
                    "4.5",
                    "--recovery-heading",
                    "0.7",
                    "--recovery-disagreement",
                    "0.8",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        report = read(output / "episode.json")
        results.append(
            {
                "episode": str(output),
                "report": report,
                "exit_code": process.returncode,
                "CNN_pass": False,
            }
        )
        (base / "multiview-recovery2-collection.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )
        print("ASSISTED RESULT", name, report.get("outcome", report["status"]), flush=True)
    # Let the current immutable candidate prove itself before starting another fit.
    started = time.monotonic()
    while True:
        summary = base / "dual-multiview-recovery1-development-summary.json"
        partial = base / "development-dual-multiview-recovery1.json"
        if summary.exists() and read(summary)["passed"]:
            print(
                "Current full candidate passed development; no further fitting started", flush=True
            )
            return
        if partial.exists() and any(not item["passed"] for item in read(partial)):
            break
        if time.monotonic() - started > 2400:
            raise TimeoutError("Current candidate did not finish development")
        time.sleep(5)
    corpus = Path("data/city-learning/generalization-multiview-recovery2-corpus")
    corpus.mkdir(exist_ok=False)
    for episode in Path("data/city-learning/generalization-multiview-recovery1-corpus").iterdir():
        (corpus / episode.name).symlink_to(episode.resolve(), target_is_directory=True)
    extra = list(root.iterdir()) + list(
        Path("data/city-learning/generalization-calibrated1").iterdir()
    )
    for episode in extra:
        if not episode.is_dir() or not (episode / "episode.json").exists():
            continue
        m = read(episode / "episode.json")
        validation = episode.name.startswith("validation")
        usable = m["status"] == "complete" and (
            m.get("outcome") == "arrived" or (not validation and m.get("frames", 0) > 120)
        )
        if usable and (episode / "frames.npz").exists():
            name = ("validation-corrected-" if validation else "train-corrected-") + episode.name
            (corpus / name).symlink_to(episode.resolve(), target_is_directory=True)
    camera = base / "camera-multiview-recovery2"
    with (base / "training-camera-multiview-recovery2.log").open("x") as log:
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
                str(base / "camera-multiview-recovery1/epoch-5.pt"),
                "--plan",
                "config/city_generalization_navigation_v1.json",
                "--epochs",
                "12",
                "--side-cameras",
                "--recovery-boost",
                "8",
                "--calibrated-boost",
                "4",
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
    output = base / "model-dual-multiview-recovery2"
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
            "dual-multiview-recovery2",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
