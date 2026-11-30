"""Run an additional immutable development check without crediting it as a fresh test."""

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from neurodrive.simulator.city_spawn import valid_initial_scene_report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--traffic-seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    sha = hashlib.sha256(a.checkpoint.read_bytes()).hexdigest()
    plan = {
        "purpose": "Additional opened-development check; any failure rejects this candidate",
        "checkpoint": str(a.checkpoint),
        "sha256": sha,
        "config": str(a.config),
        "traffic_seed": a.traffic_seed,
        "native_gates_unchanged": True,
        "fresh_test": False,
    }
    with a.output.with_suffix(".plan.json").open("x") as f:
        json.dump(plan, f, indent=2)
    with (
        (a.output.parent / "renderer.lock").open("a") as lock,
        a.output.with_suffix(".log").open("x") as log,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "neurodrive.simulator.city",
                "--config",
                str(a.config),
                "--controller",
                "city-cnn",
                "--checkpoint",
                str(a.checkpoint),
                "--traffic-seed",
                str(a.traffic_seed),
                "--light-traffic",
                "--output",
                str(a.output),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    r = json.loads((a.output / "report.json").read_text())
    passed = (
        result.returncode == 0
        and r.get("arrived")
        and not r.get("collision")
        and not r.get("off_road")
        and r.get("max_moving_traffic", 0) > 0
        and r.get("expert_controls_at_runtime") is False
        and r.get("external_emergency_brake") is False
        and r.get("checkpoint_sha256") == sha
        and valid_initial_scene_report(r)
    )
    assert hashlib.sha256(a.checkpoint.read_bytes()).hexdigest() == sha
    a.output.with_suffix(".summary.json").write_text(
        json.dumps({"plan": plan, "passed": bool(passed), "report": r}, indent=2) + "\n"
    )
    print("Additional development check:", r.get("outcome"), bool(passed), flush=True)


if __name__ == "__main__":
    main()
