"""Finish the declared local experiment after the active collection batch completes."""

import json
import subprocess
import sys
import time
from pathlib import Path


def execute(command):
    print("RUNNING", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main():
    started = time.monotonic()
    while True:
        path = Path("results/collection-v2/collection.json")
        try:
            records = json.loads(path.read_text()) if path.exists() else []
        except json.JSONDecodeError:
            # A collector report may be between truncate and write at this instant.
            time.sleep(1)
            continue
        if records and records[-1]["episode"] == "research-v2-scc-021":
            break
        if time.monotonic() - started > 2400:
            raise RuntimeError(
                "Collection did not finish; inspect preserved logs before proceeding."
            )
        time.sleep(5)
    # Record subprocess crashes accurately, without altering their partial telemetry.
    failures = Path("results/collection-v1/collection.json")
    if failures.exists():
        for record in json.loads(failures.read_text()):
            path = Path("data/raw") / record["episode"] / "episode.json"
            if path.exists() and record["exit_code"] < 0:
                manifest = json.loads(path.read_text())
                if manifest["status"] == "in_progress":
                    manifest.update(
                        status="failed",
                        process_exit_code=record["exit_code"],
                        error="Simulator process aborted under restricted graphics access.",
                    )
                    path.write_text(json.dumps(manifest, indent=2) + "\n")
    execute([sys.executable, "-m", "neurodrive.models.dataset"])
    execute([sys.executable, "-m", "neurodrive.models.train"])
    execute([sys.executable, "scripts/build_model_report.py"])
    execute(
        [
            sys.executable,
            "-m",
            "neurodrive.evaluation.learned_drive",
            "--dataset",
            "data/processed/research-v1.json",
            "--output",
            "results/closed-loop-v1",
        ]
    )
    execute([sys.executable, "scripts/build_model_report.py"])
    print("RESEARCH PIPELINE COMPLETE", flush=True)


if __name__ == "__main__":
    main()
