"""Continue only after the corrected teacher has completed its probe; fit successful episodes."""

import json
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def main():
    base = Path("results/city-learning/generalization-v1")
    corpus = Path("data/city-learning/generalization-cautious4")
    probe = corpus / "train-meridian1051/episode.json"
    while not probe.exists() or read(probe)["status"] == "in_progress":
        time.sleep(5)
    first = read(probe)
    if first.get("outcome") != "arrived":
        (base / "cautious4-probe-rejected.json").write_text(
            json.dumps(
                {
                    "reason": "Teaching reference did not arrive; do not fit these labels yet",
                    "report": first,
                },
                indent=2,
            )
            + "\n"
        )
        print("TEACHER PROBE FAILED; no camera fitting", flush=True)
        return
    plan = read(Path("config/city_generalization_navigation_v1.json"))
    cases = [c for c in plan["baseline_cases"] if c["traffic_seed"] != 1051]
    cases += [{"id": "regression-meridian-known30", **c} for c in plan["regression_cases"]]
    cases += [
        {
            "id": "validation-" + name,
            "config": f"config/city-generalization/validation-{name}.json",
            "traffic_seed": seed,
        }
        for name, seed in [("canal", 2401), ("market", 2402), ("junction", 2403)]
    ]
    (base / "cautious4-collection-plan.json").write_text(json.dumps(cases, indent=2) + "\n")
    results = [{"episode": str(probe.parent), "report": first}]
    for case in cases:
        name = case["id"]
        if not name.startswith("validation"):
            name = "train-" + name
        output = corpus / name
        print("COLLECT", name, flush=True)
        with (base / ("cautious4-" + name + ".log")).open("x") as log:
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
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        report = read(output / "episode.json")
        results.append({"episode": str(output), "report": report, "exit_code": process.returncode})
        (base / "cautious4-collection.json").write_text(json.dumps(results, indent=2) + "\n")
        print("TEACHER RESULT", name, report.get("outcome", report["status"]), flush=True)
    selected = Path("data/city-learning/generalization-cautious4-selected")
    selected.mkdir(exist_ok=False)
    selected_counts = {"train": 0, "validation": 0}
    for result in results:
        episode = Path(result["episode"])
        if result["report"].get("outcome") == "arrived":
            (selected / episode.name).symlink_to(episode.resolve(), target_is_directory=True)
            selected_counts["validation" if episode.name.startswith("validation") else "train"] += 1
    (base / "cautious4-selection.json").write_text(
        json.dumps(
            {
                "rule": "Only native-arrived complete references; failed references not fitted",
                "selected_counts": selected_counts,
            },
            indent=2,
        )
        + "\n"
    )
    if selected_counts["train"] < 4 or selected_counts["validation"] < 1:
        print("Insufficient successful reference diversity; no fitting", flush=True)
        return
    camera = base / "camera-cautious4"
    with (base / "training-camera-cautious4.log").open("x") as log:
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
                str(base / "model-navigation3/best.pt"),
                "--plan",
                "config/city_generalization_navigation_v1.json",
                "--epochs",
                "25",
                "--regression-only",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    output = base / "model-dual-cautious4"
    subprocess.run(
        [
            sys.executable,
            "scripts/combine_city_cnns.py",
            "--route",
            str(base / "route-cnn-v1/best.pt"),
            "--camera",
            str(camera / "best.pt"),
            "--regression-only",
            "--output",
            str(output),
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
            "dual-cautious4",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
