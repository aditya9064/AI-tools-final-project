"""Collect additional recoveries on the original verified traffic configuration."""

import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("data/city-learning/supplement")
    first = base / "train-known-traffic-30/episode.json"
    while not first.exists() or json.loads(first.read_text())["status"] == "in_progress":
        time.sleep(3)
    for name, lateral, heading in [
        ("train-known-recovery-a", -0.25, -0.015),
        ("train-known-recovery-b", 0.25, 0.015),
    ]:
        command = [
            sys.executable,
            "-m",
            "neurodrive.data.city_learning",
            "--output",
            str(base / name),
            "--traffic-seed",
            "30",
            "--lateral",
            str(lateral),
            "--heading",
            str(heading),
            "--perturb",
        ]
        print("COLLECTING", name, flush=True)
        with Path(f"results/city-learning/{name}.log").open("x") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    (base / "collection-complete.json").write_text(json.dumps({"status": "complete"}) + "\n")
    print("CITY SUPPLEMENT COMPLETE", flush=True)


if __name__ == "__main__":
    main()
