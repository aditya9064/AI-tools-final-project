"""Development-only expert annotations of learner states; never called by the evaluator."""

import subprocess
import sys
from pathlib import Path


def main():
    base = Path("data/city-learning/v3")
    base.mkdir(exist_ok=False)
    for original in Path("data/city-learning/v1").iterdir():
        if original.is_dir():
            (base / original.name).symlink_to(original.resolve(), target_is_directory=True)
    for name, lateral in [
        ("train-dagger-a", 0.0),
        ("train-dagger-b", -0.25),
        ("train-dagger-c", 0.25),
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
            "--learner-checkpoint",
            "results/city-learning/model-v2/best.pt",
        ]
        print("COLLECTING", name, flush=True)
        with Path(f"results/city-learning/{name}.log").open("x") as log:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT)
    print("CITY DAGGER COLLECTION COMPLETE", flush=True)


if __name__ == "__main__":
    main()
