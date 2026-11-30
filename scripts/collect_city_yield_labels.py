"""Training-only yield demonstrations for opened development scenarios."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    first = Path("data/city-learning/generalization-v1/train-yield-meridian-1051/episode.json")
    start = time.monotonic()
    while json.loads(first.read_text())["status"] == "in_progress":
        if time.monotonic() - start > 1800:
            raise RuntimeError("Initial predictive teacher timed out")
        time.sleep(5)
    results = [{"episode": str(first.parent), "report": json.loads(first.read_text())}]
    for name, traffic in [
        ("canal", 1061),
        ("market", 1062),
        ("junction", 1063),
        ("meridian-1052", 1052),
        ("meridian-1053", 1053),
    ]:
        config = "meridian" if name.startswith("meridian") else name
        output = Path("data/city-learning/generalization-v1") / ("train-yield-" + name)
        command = [
            sys.executable,
            "-m",
            "neurodrive.data.city_learning",
            "--config",
            f"config/city-generalization/{config}.json",
            "--output",
            str(output),
            "--traffic-seed",
            str(traffic),
            "--predictive-yield-teacher",
        ]
        print("COLLECT", name, flush=True)
        with (base / (output.name + ".log")).open("x") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        report = json.loads((output / "episode.json").read_text())
        results.append({"episode": str(output), "report": report, "exit_code": result.returncode})
        (base / "yield-collection.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            "RESULT",
            name,
            report.get("outcome", report["status"]),
            report.get("frames"),
            flush=True,
        )
    source = Path("src/neurodrive/data/city_teacher.py")
    (base / "yield-teacher-source.py").write_bytes(source.read_bytes())
    (base / "yield-collection-complete.json").write_text(
        json.dumps(
            {
                "episodes": len(results),
                "teacher_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "training_only": True,
                "used_at_evaluation": False,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
