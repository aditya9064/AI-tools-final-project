"""Fit a named generalization round from frozen source, then run all opened development cases."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--init", required=True)
    parser.add_argument("--data", default="data/city-learning/generalization-v1")
    parser.add_argument("--plan", default="config/city_generalization_v1.json")
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()
    base = Path("results/city-learning/generalization-v1")
    frozen = base / (args.tag + "-frozen-source")
    frozen.mkdir(exist_ok=False)
    sources = [
        Path("src/neurodrive/models/train_city.py"),
        Path("src/neurodrive/models/city_policy.py"),
        Path("src/neurodrive/data/city_learning.py"),
        Path("src/neurodrive/data/city_teacher.py"),
        Path("src/neurodrive/simulator/city.py"),
        Path("src/neurodrive/simulator/city_scene.py"),
    ]
    for source in sources:
        shutil.copyfile(source, frozen / source.name)
    plan_path = base / (args.tag + "-plan.json")
    with plan_path.open("x") as stream:
        stream.write(Path(args.plan).read_text())
    plan = json.loads(plan_path.read_text())
    model = base / ("model-" + args.tag)
    command = [
        sys.executable,
        "-m",
        "neurodrive.models.train_city",
        "--data",
        args.data,
        "--output",
        str(model),
        "--epochs",
        str(args.epochs),
        "--control-mode",
        "target-speed",
        "--recovery-boost",
        "8",
        "--init",
        args.init,
        "--no-supplement",
        "--teacher-prefixes",
        "--experiment-plan",
        str(plan_path),
    ]
    print("TRAIN", " ".join(command), flush=True)
    with (base / ("training-" + args.tag + ".log")).open("x") as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if process.returncode:
        raise RuntimeError("Training did not complete; preserved log and frozen source")
    protocol = json.loads((model / "protocol.json").read_text())
    for name, sha in protocol["source_sha256"].items():
        assert hashlib.sha256((frozen / Path(name).name).read_bytes()).hexdigest() == sha
    shutil.copytree(frozen, model / "source")
    results = []
    for case in plan["baseline_cases"]:
        output = base / (args.tag + "-dev-" + case["id"].removeprefix("baseline-"))
        print("TEST DEVELOPMENT", output.name, flush=True)
        with output.with_suffix(".log").open("x") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neurodrive.simulator.city",
                    "--config",
                    case["config"],
                    "--controller",
                    "city-cnn",
                    "--checkpoint",
                    str(model / "best.pt"),
                    "--traffic-seed",
                    str(case["traffic_seed"]),
                    "--light-traffic",
                    "--output",
                    str(output),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        report = json.loads((output / "report.json").read_text())
        results.append(
            {"case": case, "run": output.name, "report": report, "exit_code": process.returncode}
        )
        (base / ("development-" + args.tag + ".json")).write_text(
            json.dumps(results, indent=2) + "\n"
        )
        print("DEVELOPMENT", case["id"], report.get("outcome", report["status"]), flush=True)
    print("ROUND COMPLETE", args.tag, flush=True)


if __name__ == "__main__":
    main()
