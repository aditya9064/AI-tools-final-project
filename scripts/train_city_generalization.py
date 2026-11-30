"""Collect the declared diverse city corpus, fit a separate CNN, and test development cases."""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def wait_episode(path):
    started = time.monotonic()
    while True:
        report = read(path) if path.exists() else {}
        if report.get("status") in {"complete", "failed"}:
            return report
        if time.monotonic() - started > 1800:
            raise RuntimeError(f"Episode timeout: {path}")
        time.sleep(5)


def execute(command, log):
    print("RUN", " ".join(command), flush=True)
    with log.open("x") as stream:
        return subprocess.run([sys.executable, *command], stdout=stream, stderr=subprocess.STDOUT)


def main():
    base = Path("results/city-learning/generalization-v1")
    plan_path = Path("config/city_generalization_v1.json")
    plan = read(plan_path)
    dataset = Path("data/city-learning/generalization-v1")
    dataset.mkdir(exist_ok=False)
    for origin in [Path("data/city-learning/v4"), Path("data/city-learning/supplement")]:
        for item in origin.iterdir():
            if item.is_dir() and not item.name.startswith("validation"):
                (dataset / ("train-replay-" + item.name)).symlink_to(
                    item.resolve(), target_is_directory=True
                )
    diagnostic = Path("data/city-learning/generalization-diagnostic-1051")
    wait_episode(diagnostic / "episode.json")
    (dataset / "train-meridian-1051").symlink_to(diagnostic.resolve(), target_is_directory=True)
    collection = []
    for case in plan["collection_cases"]:
        name = case["id"] if case["id"].startswith("validation") else "train-" + case["id"]
        output = dataset / name
        args = [
            "-m",
            "neurodrive.data.city_learning",
            "--config",
            case["config"],
            "--output",
            str(output),
            "--traffic-seed",
            str(case["traffic_seed"]),
        ]
        if case["empty"]:
            args.append("--empty")
        else:
            args.append("--perturb")
        result = execute(args, base / (name + ".log"))
        report = read(output / "episode.json")
        collection.append({"case": case, "report": report, "exit_code": result.returncode})
        (base / "collection-round1.json").write_text(json.dumps(collection, indent=2) + "\n")
        print(
            "COLLECTED",
            name,
            report.get("outcome", report["status"]),
            report.get("frames"),
            flush=True,
        )
    model = base / "model-round1"
    sources = [
        Path("src/neurodrive/models/train_city.py"),
        Path("src/neurodrive/models/city_policy.py"),
        Path("src/neurodrive/data/city_learning.py"),
        Path("src/neurodrive/simulator/city.py"),
        Path("src/neurodrive/simulator/city_scene.py"),
    ]
    cached = {p.name: p.read_bytes() for p in sources}
    result = execute(
        [
            "-m",
            "neurodrive.models.train_city",
            "--data",
            str(dataset),
            "--output",
            str(model),
            "--epochs",
            "50",
            "--control-mode",
            "target-speed",
            "--recovery-boost",
            "8",
            "--init",
            plan["baseline_checkpoint"],
            "--no-supplement",
            "--teacher-prefixes",
            "--experiment-plan",
            str(plan_path),
        ],
        base / "training-round1.log",
    )
    if result.returncode:
        raise RuntimeError("Multi-route CNN training failed; inspect training-round1.log")
    (model / "source").mkdir()
    for name, data in cached.items():
        (model / "source" / name).write_bytes(data)
    protocol = read(model / "protocol.json")
    for name, sha in protocol["source_sha256"].items():
        assert hashlib.sha256(cached[Path(name).name]).hexdigest() == sha
    results = []
    for case in plan["baseline_cases"]:
        output = base / ("round1-dev-" + case["id"].removeprefix("baseline-"))
        result = execute(
            [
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
            output.with_suffix(".log"),
        )
        report = read(output / "report.json")
        results.append({"case": case, "report": report, "exit_code": result.returncode})
        (base / "development-round1.json").write_text(json.dumps(results, indent=2) + "\n")
        print("DEVELOPMENT", case["id"], report.get("outcome", report["status"]), flush=True)
    print("GENERALIZATION ROUND ONE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
