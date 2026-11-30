"""Expert labels at navigation-CNN visited states; training assistance is explicitly logged."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    dataset = Path("data/city-learning") / ("generalization-" + args.tag)
    dataset.mkdir(exist_ok=False)
    for p in Path("data/city-learning/generalization-nav-v1").iterdir():
        if p.is_dir():
            (dataset / p.name).symlink_to(p.resolve(), target_is_directory=True)
    base = Path("results/city-learning/generalization-v1")
    outcomes = []
    for name, seed in [("meridian", 1051), ("market", 1062), ("junction", 1063)]:
        original = Path("config/city-generalization") / (name + ".json")
        config = json.loads(original.read_text())
        config["max_steps"] = 1000
        config_path = base / (args.tag + "-" + name + "-collection-config.json")
        with config_path.open("x") as stream:
            json.dump(config, stream, indent=2)
        output = dataset / ("train-" + args.tag + "-" + name)
        print("COLLECT RECOVERY", name, flush=True)
        with (base / (args.tag + "-" + name + ".log")).open("x") as log:
            process = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "neurodrive.data.city_learning",
                    "--config",
                    str(config_path),
                    "--output",
                    str(output),
                    "--traffic-seed",
                    str(seed),
                    "--learner-checkpoint",
                    args.checkpoint,
                    "--predictive-yield-teacher",
                    "--recovery-lateral",
                    "1.5",
                    "--recovery-heading",
                    ".3",
                    "--recovery-disagreement",
                    ".3",
                    "--stall-window",
                    "150",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        report = json.loads((output / "episode.json").read_text())
        outcomes.append({"episode": str(output), "report": report, "exit_code": process.returncode})
        (base / (args.tag + "-collection.json")).write_text(json.dumps(outcomes, indent=2) + "\n")
        print(
            "RECOVERY",
            name,
            report.get("outcome", report["status"]),
            report.get("training_interventions"),
            flush=True,
        )
    (base / (args.tag + "-collection-complete.json")).write_text(
        json.dumps({"episodes": len(outcomes), "training_only": True})
    )


if __name__ == "__main__":
    main()
