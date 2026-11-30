"""Recheck interrupted drives with the identical frozen CNN and one renderer at a time."""

import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    checkpoint = base / "model-dual-multiview-recovery1/best.pt"
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    plan = {
        "checkpoint": str(checkpoint),
        "sha256": sha,
        "cases": [1052, 1053],
        "reason": "Initial camera buffer/SystemExit interruptions, separately preserved",
        "settings_changed": False,
        "single_renderer_lock": True,
    }
    with (base / "renderer-retest-plan.json").open("x") as stream:
        json.dump(plan, stream, indent=2)
    started = time.monotonic()
    while not (base / "dual-multiview-recovery1-development-summary.json").exists():
        if time.monotonic() - started > 2400:
            raise TimeoutError("Initial parallel evaluation did not finish")
        time.sleep(5)
    results = []
    for seed in plan["cases"]:
        output = base / f"dual-multiview-recovery1-renderer-retest-{seed}"
        with (base / "renderer.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == sha
            print("SAME CHECKPOINT RETEST", seed, flush=True)
            with output.with_suffix(".log").open("x") as log:
                process = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "neurodrive.simulator.city",
                        "--config",
                        "config/city-generalization/meridian.json",
                        "--controller",
                        "city-cnn",
                        "--checkpoint",
                        str(checkpoint),
                        "--traffic-seed",
                        str(seed),
                        "--light-traffic",
                        "--output",
                        str(output),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
        report = json.loads((output / "report.json").read_text())
        results.append(
            {
                "run": output.name,
                "report": report,
                "exit_code": process.returncode,
                "original_interruption_preserved": True,
            }
        )
        (base / "renderer-retest-outcomes.json").write_text(json.dumps(results, indent=2) + "\n")
        print("RETEST RESULT", seed, report.get("outcome", report["status"]), flush=True)
        if report.get("outcome") in {"crash", "off_road", "step_limit"}:
            print(
                "Native policy failure: candidate cannot qualify; "
                "no further infrastructure retests needed",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
