"""If needed, gather shorter-horizon corrective data and fit a visual traffic CNN."""

import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def run_logged(command, log):
    with log.open("x") as stream:
        return subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)


def main():
    base = Path("results/city-learning/generalization-v1")
    prior = base / "dual-future2-development-summary.json"
    started = time.monotonic()
    while not prior.exists():
        if time.monotonic() - started > 3600:
            raise TimeoutError("Current candidate did not finish its development round")
        time.sleep(5)
    if read(prior)["passed"]:
        print("Current candidate passed development; no further fitting", flush=True)
        return
    learner = base / "model-future2-epoch20"
    subprocess.run(
        [
            sys.executable,
            "scripts/combine_city_cnns.py",
            "--route",
            str(base / "route-cnn-v2/best.pt"),
            "--camera",
            str(base / "camera-future2/epoch-20.pt"),
            "--output",
            str(learner),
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
            str(learner / "best.pt"),
            "--tag",
            "dual-future2-epoch20",
        ],
        check=True,
    )
    if read(base / "dual-future2-epoch20-development-summary.json")["passed"]:
        print("Final-epoch candidate passed development; no further fitting", flush=True)
        return
    plan = read(Path("config/city_generalization_navigation_v1.json"))
    cases = list(plan["baseline_cases"])
    cases += [{"id": "regression-known30", **c} for c in plan["regression_cases"]]
    cases += [
        {
            "id": "validation-" + name,
            "config": f"config/city-generalization/validation-{name}.json",
            "traffic_seed": seed,
        }
        for name, seed in [("canal", 6401), ("market", 6402), ("junction", 6403)]
    ]
    with (base / "short1-plan.json").open("x") as stream:
        json.dump(
            {
                "purpose": "Assisted training only; same native evaluation settings",
                "cases": cases,
                "teacher_horizon_s": 1.6,
                "constant_commands": True,
                "cruise_when_clear_kmh": 18,
                "traffic_navigation_weights": (
                    "zero in the traffic CNN; route CNN still uses map points"
                ),
                "native_gate": "All7 development plus3 fresh final, unchanged",
            },
            stream,
            indent=2,
        )
    corpus = Path("data/city-learning/generalization-short1")
    results = []
    for case in cases:
        name = case["id"]
        if not name.startswith("validation"):
            name = "train-" + name
        output = corpus / name
        print("SHORT-HORIZON ASSISTED COLLECTION", name, flush=True)
        with (base / "renderer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            process = run_logged(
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
                    str(learner / "best.pt"),
                    "--predictive-yield-teacher",
                    "--smooth-route-teacher",
                    "--side-cameras",
                    "--outer-lane-reference",
                    "--calibrated-dynamics",
                    "--teacher-horizon",
                    "1.6",
                    "--constant-command-teacher",
                    "--uniform-teacher-speed",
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
                base / ("short1-" + name + ".log"),
            )
        report = read(output / "episode.json")
        results.append(
            {
                "episode": str(output),
                "report": report,
                "exit_code": process.returncode,
                "CNN_qualification": False,
            }
        )
        (base / "short1-collection.json").write_text(json.dumps(results, indent=2) + "\n")
        print("ASSISTED RESULT", name, report.get("outcome", report["status"]), flush=True)
    selected = Path("data/city-learning/generalization-short1-selected")
    selected.mkdir(exist_ok=False)
    counts = {"train": 0, "validation": 0}
    for item in results:
        episode = Path(item["episode"])
        m = item["report"]
        validation = episode.name.startswith("validation")
        if (
            m["status"] == "complete"
            and (m.get("outcome") == "arrived" or (not validation and m.get("frames", 0) > 120))
            and (episode / "frames.npz").exists()
        ):
            (selected / episode.name).symlink_to(episode.resolve(), target_is_directory=True)
            counts["validation" if validation else "train"] += 1
    if counts["train"] < 4 or counts["validation"] < 2:
        raise RuntimeError("Insufficient completed validation or diverse training data; no fitting")
    camera = base / "camera-short1"
    process = run_logged(
        [
            sys.executable,
            "-m",
            "neurodrive.models.train_camera_traffic",
            "--data",
            str(selected),
            "--output",
            str(camera),
            "--init",
            str(base / "camera-future2/epoch-20.pt"),
            "--plan",
            "config/city_generalization_navigation_v1.json",
            "--epochs",
            "40",
            "--side-cameras",
            "--traffic-no-navigation",
            "--recovery-boost",
            "8",
            "--select-effective-speed",
            "--vision-lr",
            "0.00005",
            "--head-lr",
            "0.0003",
        ],
        base / "training-camera-short1.log",
    )
    if process.returncode:
        raise RuntimeError("Short-horizon visual CNN fit failed")
    output = base / "model-dual-short1"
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
            "dual-short1",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
