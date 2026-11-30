"""Run the ten-case gate only if the opened crossing-truck development probe arrives."""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

from neurodrive.simulator.city_spawn import valid_initial_scene_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", default="retention1-probe-opened62")
    parser.add_argument("--model", default="model-dual-retention1")
    parser.add_argument("--tag", default="dual-retention1")
    parser.add_argument("--record", default="retention1-probe-gate")
    args = parser.parse_args()
    base = Path("results/city-learning/generalization-v1")
    report = base / args.probe / "report.json"
    checkpoint = base / args.model / "best.pt"
    started = time.monotonic()
    while True:
        try:
            result = json.loads(report.read_text())
            if result.get("status") != "in_progress":
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        if time.monotonic() - started > 1800:
            raise TimeoutError("Development probe did not complete")
        time.sleep(3)
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    passed = (
        result.get("status") == "complete"
        and result.get("arrived")
        and not result.get("collision")
        and not result.get("off_road")
        and result.get("max_moving_traffic", 0) > 0
        and result.get("expert_controls_at_runtime") is False
        and result.get("external_emergency_brake") is False
        and result.get("checkpoint_sha256") == sha
        and valid_initial_scene_report(result)
    )
    with (base / (args.record + ".json")).open("x") as stream:
        json.dump(
            {
                "passed": bool(passed),
                "checkpoint_sha256": sha,
                "probe_report": str(report),
                "probe_report_sha256": hashlib.sha256(report.read_bytes()).hexdigest(),
                "scope": "Opened development probe; not a final-test claim",
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            stream,
            indent=2,
        )
    print("OPENED PROBE", result.get("outcome", result["status"]), bool(passed), flush=True)
    if passed:
        subprocess.run(
            [
                sys.executable,
                "scripts/test_city_development.py",
                "--checkpoint",
                str(checkpoint),
                "--tag",
                args.tag,
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
