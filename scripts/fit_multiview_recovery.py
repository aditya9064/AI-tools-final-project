"""Collect assisted corrective data, fit a new CNN, then repeat native development tests."""

import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    base = Path("results/city-learning/generalization-v1")
    root = Path("data/city-learning/generalization-multiview-recovery1")
    learner = base / "model-dual-multiview1/best.pt"
    checkpoint_sha = hashlib.sha256(learner.read_bytes()).hexdigest()
    plan = read(Path("config/city_generalization_navigation_v1.json"))
    cases = [c for c in plan["baseline_cases"] if c["traffic_seed"] != 1052]
    cases += [{"id": "regression-meridian-known30", **c} for c in plan["regression_cases"]]
    cases += [
        {
            "id": "validation-" + name,
            "config": f"config/city-generalization/validation-{name}.json",
            "traffic_seed": seed,
        }
        for name, seed in [("canal", 3401), ("market", 3402), ("junction", 3403)]
    ]
    (base / "multiview-recovery1-plan.json").write_text(
        json.dumps(
            {
                "task": "Assisted training data; these are never CNN qualification trials",
                "learner": str(learner),
                "sha256": checkpoint_sha,
                "existing_training_episode": str(root / "train-meridian1052"),
                "cases": cases,
                "qualification_gate_unchanged": "7 native development + 3 fresh final",
            },
            indent=2,
        )
        + "\n"
    )
    first = root / "train-meridian1052"
    results = [{"episode": str(first), "report": read(first / "episode.json")}]

    def collect(case):
        name = case["id"]
        if not name.startswith("validation"):
            name = "train-" + name
        output = root / name
        print("ASSISTED COLLECTION", name, flush=True)
        with (base / ("multiview-recovery1-" + name + ".log")).open("x") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neurodrive.data.city_learning",
                    "--config",
                    case["config"],
                    "--output",
                    str(output),
                    "--traffic-seed",
                    str(case["traffic_seed"]),
                    "--learner-checkpoint",
                    str(learner),
                    "--predictive-yield-teacher",
                    "--smooth-route-teacher",
                    "--side-cameras",
                    "--outer-lane-reference",
                    "--recover-stopped-learner",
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
        if hashlib.sha256(learner.read_bytes()).hexdigest() != checkpoint_sha:
            raise RuntimeError("Frozen learner changed")
        report = read(output / "episode.json")
        print(
            "ASSISTED RESULT",
            name,
            report.get("outcome"),
            report.get("training_interventions"),
            flush=True,
        )
        return {"episode": str(output), "report": report, "exit_code": process.returncode}

    with ThreadPoolExecutor(max_workers=2) as pool:
        for future in as_completed([pool.submit(collect, c) for c in cases]):
            results.append(future.result())
            (base / "multiview-recovery1-collection.json").write_text(
                json.dumps(results, indent=2) + "\n"
            )
    corpus = Path("data/city-learning/generalization-multiview-recovery1-corpus")
    corpus.mkdir(exist_ok=False)
    for episode in Path("data/city-learning/generalization-multiview1-selected").iterdir():
        (corpus / episode.name).symlink_to(episode.resolve(), target_is_directory=True)
    validation_count = 0
    for item in results:
        episode = Path(item["episode"])
        validation = episode.name.startswith("validation")
        usable = item["report"].get("outcome") == "arrived" or (
            not validation and item["report"].get("frames", 0) > 120
        )
        if usable and (episode / "frames.npz").exists():
            name = ("validation-recovery-" if validation else "train-recovery-") + episode.name
            (corpus / name).symlink_to(episode.resolve(), target_is_directory=True)
            validation_count += int(validation)
    if validation_count < 2:
        raise RuntimeError(
            "Need at least two complete on-policy validation episodes before fitting"
        )
    camera = base / "camera-multiview-recovery1"
    with (base / "training-camera-multiview-recovery1.log").open("x") as log:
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
                str(base / "camera-multiview1/best.pt"),
                "--plan",
                "config/city_generalization_navigation_v1.json",
                "--epochs",
                "15",
                "--side-cameras",
                "--recovery-boost",
                "8",
                "--vision-lr",
                "0.00003",
                "--head-lr",
                "0.00015",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    output = base / "model-dual-multiview-recovery1"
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
            "dual-multiview-recovery1",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
