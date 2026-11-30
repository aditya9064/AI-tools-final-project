"""Collect trajectory-teacher references, fit camera speed, then run the CNN development gate."""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--side-cameras", action="store_true")
    args = parser.parse_args()
    if not args.tag.replace("-", "").isalnum():
        raise ValueError("Invalid experiment tag")
    tag = args.tag
    base = Path("results/city-learning/generalization-v1")
    corpus = Path("data/city-learning") / ("generalization-" + tag)
    probe = corpus / "train-meridian1052/episode.json"
    while not probe.exists() or read(probe)["status"] == "in_progress":
        time.sleep(5)
    first = read(probe)
    if not (probe.parent / "frames.npz").exists() or first.get("frames", 0) < 120:
        (base / (tag + "-probe-rejected.json")).write_text(
            json.dumps({"report": first, "fitting_started": False}, indent=2) + "\n"
        )
        print("No usable teaching prefix; no fitting", flush=True)
        return
    plan = read(Path("config/city_generalization_navigation_v1.json"))
    cases = [c for c in plan["baseline_cases"] if c["traffic_seed"] != 1052]
    cases += [{"id": "regression-meridian-known30", **c} for c in plan["regression_cases"]]
    cases += [
        {
            "id": "validation-" + name,
            "config": f"config/city-generalization/validation-{name}.json",
            "traffic_seed": seed,
        }
        for name, seed in [("canal", 2401), ("market", 2402), ("junction", 2403)]
    ]
    cases += [
        {
            "id": "validation-empty-" + name,
            "config": f"config/city-generalization/validation-{name}.json",
            "traffic_seed": seed,
            "empty": True,
        }
        for name, seed in [("canal", 2501), ("market", 2502), ("junction", 2503)]
    ]
    (base / (tag + "-collection-plan.json")).write_text(
        json.dumps(
            {
                "cases": cases,
                "training_failed_prefix_terminal_exclusion_decisions": 40,
                "validation_requires_complete_native_arrival": True,
                "CNN_acceptance_unchanged_all_7_development_plus_3_fresh_final": True,
            },
            indent=2,
        )
        + "\n"
    )
    results = [{"episode": str(probe.parent), "report": first}]

    def collect(case):
        name = case["id"]
        if not name.startswith("validation"):
            name = "train-" + name
        output = corpus / name
        print("COLLECT", name, flush=True)
        with (base / (tag + "-" + name + ".log")).open("x") as log:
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
                    "--predictive-yield-teacher",
                    "--smooth-route-teacher",
                ]
                + (["--side-cameras", "--outer-lane-reference"] if args.side_cameras else [])
                + (["--empty"] if case.get("empty") else []),
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        report = read(output / "episode.json")
        print("TEACHER RESULT", name, report.get("outcome", report["status"]), flush=True)
        return {"episode": str(output), "report": report, "exit_code": process.returncode}

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(collect, c) for c in cases]
        for future in as_completed(futures):
            results.append(future.result())
            (base / (tag + "-collection.json")).write_text(json.dumps(results, indent=2) + "\n")
    selected = Path("data/city-learning") / ("generalization-" + tag + "-selected")
    selected.mkdir(exist_ok=False)
    counts = {"train": 0, "validation": 0}
    for result in results:
        episode = Path(result["episode"])
        validation = episode.name.startswith("validation")
        usable = result["report"].get("outcome") == "arrived" or (
            not validation and result["report"].get("frames", 0) > 120
        )
        if usable and (episode / "frames.npz").exists():
            (selected / episode.name).symlink_to(episode.resolve(), target_is_directory=True)
            counts["validation" if episode.name.startswith("validation") else "train"] += 1
    (base / (tag + "-selection.json")).write_text(
        json.dumps(
            {
                "selected_counts": counts,
                "rule": (
                    "Complete episodes or train prefixes minus terminal40 decisions; "
                    "validation arrivals only."
                ),
            },
            indent=2,
        )
        + "\n"
    )
    if counts["train"] < 4 or counts["validation"] < 2:
        print("Teacher diversity/quality gate failed; no fitting", flush=True)
        return
    camera = base / ("camera-" + tag)
    with (base / ("training-camera-" + tag + ".log")).open("x") as log:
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
                str(
                    base
                    / (
                        "camera-traffic1/best.pt"
                        if args.side_cameras
                        else "model-navigation3/best.pt"
                    )
                ),
                "--plan",
                "config/city_generalization_navigation_v1.json",
                "--epochs",
                "25",
            ]
            + (["--side-cameras"] if args.side_cameras else ["--regression-only"]),
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    output = base / ("model-dual-" + tag)
    subprocess.run(
        [
            sys.executable,
            "scripts/combine_city_cnns.py",
            "--route",
            str(base / ("route-cnn-v2/best.pt" if args.side_cameras else "route-cnn-v1/best.pt")),
            "--camera",
            str(camera / "best.pt"),
            "--output",
            str(output),
        ]
        + (["--outer-lane", "--side-cameras"] if args.side_cameras else ["--regression-only"]),
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/test_city_development.py",
            "--checkpoint",
            str(output / "best.pt"),
            "--tag",
            "dual-" + tag,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
