"""Declared city-specific collection plan with independent traffic seeds and whole episodes."""

import json
import subprocess
import sys
from pathlib import Path

PLAN = [
    ("train-empty-a", 1001, False, -0.4, -0.02, False),
    ("train-empty-b", 1002, False, 0.4, 0.02, False),
    ("train-traffic-a", 1011, True, 0.0, 0.0, False),
    ("train-traffic-b", 1012, True, -0.4, 0.0, True),
    ("train-traffic-c", 1013, True, 0.4, 0.0, True),
    ("train-traffic-d", 1014, True, 0.0, 0.025, True),
    ("train-traffic-e", 1015, True, 0.0, -0.025, True),
    ("train-traffic-f", 1016, True, 0.0, 0.0, True),
    ("validation-empty", 1020, False, 0.0, 0.0, False),
    ("validation-traffic-a", 1021, True, 0.0, 0.0, False),
    ("validation-traffic-b", 1022, True, 0.0, 0.0, False),
]


def main():
    root = Path("data/city-learning/v1")
    root.mkdir(parents=True, exist_ok=True)
    logdir = Path("results/city-learning/collection-v1")
    logdir.mkdir(parents=True, exist_ok=True)
    records = []
    for name, seed, traffic, lateral, heading, perturb in PLAN:
        output = root / name
        if output.exists():
            raise FileExistsError(output)
        command = [
            sys.executable,
            "-m",
            "neurodrive.data.city_learning",
            "--output",
            str(output),
            "--traffic-seed",
            str(seed),
            "--lateral",
            str(lateral),
            "--heading",
            str(heading),
        ]
        if not traffic:
            command.append("--empty")
        if perturb:
            command.append("--perturb")
        print("COLLECTING", name, flush=True)
        with (logdir / f"{name}.log").open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        report = (
            json.loads((output / "episode.json").read_text())
            if (output / "episode.json").exists()
            else {}
        )
        records.append({"episode": name, "process_exit_code": result.returncode, "report": report})
        (logdir / "summary.json").write_text(json.dumps(records, indent=2) + "\n")
        print(name, report.get("outcome"), report.get("frames"), flush=True)
        if result.returncode != 0:
            raise RuntimeError(
                "Collection failed; inspect the preserved episode before continuing."
            )
    print("CITY COLLECTION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
