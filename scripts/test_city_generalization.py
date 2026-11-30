"""Preserve the original frozen CNN's first tests on unseen traffic and city layouts."""

import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    base = Path("results/city-learning/generalization-v1")
    plan = json.loads(Path("config/city_generalization_v1.json").read_text())
    results = []
    for case in plan["baseline_cases"]:
        output = base / case["id"]
        if output.exists():
            start = time.monotonic()
            while True:
                report = json.loads((output / "report.json").read_text())
                if report["status"] != "in_progress":
                    break
                if time.monotonic() - start > 1200:
                    raise RuntimeError("Baseline trial timed out")
                time.sleep(5)
        else:
            command = [
                sys.executable,
                "-m",
                "neurodrive.simulator.city",
                "--config",
                case["config"],
                "--controller",
                "city-cnn",
                "--checkpoint",
                plan["baseline_checkpoint"],
                "--traffic-seed",
                str(case["traffic_seed"]),
                "--light-traffic",
                "--output",
                str(output),
            ]
            print("RUN", case["id"], flush=True)
            with output.with_suffix(".log").open("x") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            report = json.loads((output / "report.json").read_text())
            report["process_exit_code"] = result.returncode
        results.append({"case": case, "report": report})
        print(
            "RESULT",
            case["id"],
            report.get("outcome", report["status"]),
            report.get("final_route_completion"),
            flush=True,
        )
        (base / "baseline.json").write_text(json.dumps(results, indent=2) + "\n")
    (base / "baseline-complete.json").write_text(json.dumps({"cases": len(results)}))


if __name__ == "__main__":
    main()
