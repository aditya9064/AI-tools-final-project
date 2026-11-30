"""Collect new training-only traffic labels along a smooth, lane-stable reference route."""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development-summary", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    while a.wait and not a.development_summary.exists():
        time.sleep(5)
    summary = json.loads(a.development_summary.read_text())
    cases = [r["case"] for r in summary["cases"] if not r["passed"]]
    if not cases:
        print("No failed development cases; extra teacher collection unnecessary", flush=True)
        return
    base = Path("results/city-learning/generalization-v1")
    corpus = Path("data/city-learning/generalization-smooth1")
    corpus.mkdir(exist_ok=False)
    for episode in Path("data/city-learning/generalization-nav-recovery1").iterdir():
        if episode.is_dir():
            (corpus / episode.name).symlink_to(episode.resolve(), target_is_directory=True)
    # Complete held-out episodes; these are offline validation, never final test seeds.
    cases += [
        {
            "id": "validation-smooth-" + name,
            "config": f"config/city-generalization/validation-{name}.json",
            "traffic_seed": seed,
        }
        for name, seed in [("canal", 2401), ("market", 2402), ("junction", 2403)]
    ]
    results = []
    (base / "smooth-collection-plan.json").write_text(json.dumps(cases, indent=2) + "\n")
    for case in cases:
        name = case["id"]
        if not name.startswith("validation"):
            name = "train-smooth-" + name
        output = corpus / name
        print("SMOOTH TEACHER", name, flush=True)
        with (base / (name + ".log")).open("x") as log:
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
        report = json.loads((output / "episode.json").read_text())
        results.append({"episode": str(output), "exit_code": process.returncode, "report": report})
        (base / "smooth-collection.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            "REFERENCE RESULT",
            name,
            report.get("outcome", report["status"]),
            report.get("frames"),
            flush=True,
        )
    (base / "smooth-collection-complete.json").write_text(
        json.dumps(
            {"episodes": len(results), "training_only": True, "used_at_inference": False}, indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
