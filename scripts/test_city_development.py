"""Test one immutable CNN checkpoint on all opened cases and the original city regression."""

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from neurodrive.simulator.city_spawn import valid_initial_scene_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--wait-training", action="store_true")
    parser.add_argument("--workers", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--all-cases",
        action="store_true",
        help="Continue after failure; parallel mode always does this",
    )
    args = parser.parse_args()
    base = Path("results/city-learning/generalization-v1")
    if args.wait_training:
        started = time.monotonic()
        while not (args.checkpoint.parent / "training.json").exists():
            if time.monotonic() - started > 3600:
                raise RuntimeError("CNN training did not complete")
            time.sleep(5)
    elif (
        args.checkpoint.name == "best.pt"
        and not (args.checkpoint.parent / "training.json").exists()
    ):
        raise ValueError("Do not evaluate a best checkpoint while it can still change")
    protocol = json.loads((args.checkpoint.parent / "protocol.json").read_text())
    plan = protocol.get("holdout_plan")
    if not plan:
        raise ValueError("Missing experiment plan")
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    with (base / (args.tag + "-candidate.json")).open("x") as stream:
        json.dump(
            {
                "checkpoint": str(args.checkpoint),
                "sha256": sha,
                "source_protocol": str(args.checkpoint.parent / "protocol.json"),
                "evaluation_workers": args.workers,
                "stop_after_failure": args.workers == 1 and not args.all_cases,
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            },
            stream,
            indent=2,
        )
    cases = list(plan["baseline_cases"])
    cases += [{"id": "regression-meridian-known30", **c} for c in plan["regression_cases"]]
    if plan.get("development_regression_first", False):
        cases.sort(key=lambda case: not case["id"].startswith("regression-"))
    results = []
    with (base / (args.tag + "-runner.py")).open("x") as source:
        source.write(Path(__file__).read_text())

    def run_case(case):
        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == sha
        output = base / (args.tag + "-dev-" + case["id"].removeprefix("baseline-"))
        print("DEVELOPMENT", output.name, flush=True)
        with (
            output.with_suffix(".log").open("x") as log,
            (base / "renderer.lock").open("a") as lock,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX)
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
                    str(args.checkpoint),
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
        passed = (
            process.returncode == 0
            and report.get("arrived")
            and not report.get("collision")
            and not report.get("off_road")
            and report.get("max_moving_traffic", 0) > 0
            and report.get("checkpoint_sha256") == sha
            and report.get("expert_controls_at_runtime") is False
            and report.get("external_emergency_brake") is False
            and valid_initial_scene_report(report)
        )
        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == sha
        print(
            "RESULT", case["id"], report.get("outcome", report["status"]), bool(passed), flush=True
        )
        return {"case": case, "run": output.name, "report": report, "passed": bool(passed)}

    def record(result):
        results.append(result)
        order = {case["id"]: index for index, case in enumerate(cases)}
        results.sort(key=lambda row: order[row["case"]["id"]])
        (base / ("development-" + args.tag + ".json")).write_text(
            json.dumps(results, indent=2) + "\n"
        )

    if args.workers == 1:
        for case in cases:
            result = run_case(case)
            record(result)
            if not result["passed"] and not args.all_cases:
                print("STOPPED AFTER FAILED CASE; candidate cannot qualify", flush=True)
                break
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for future in as_completed([pool.submit(run_case, case) for case in cases]):
                record(future.result())
    (base / (args.tag + "-development-summary.json")).write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "sha256": sha,
                "passed": len(results) == len(cases) and all(r["passed"] for r in results),
                "expected_cases": len(cases),
                "skipped_cases": [
                    case for case in cases if case["id"] not in {r["case"]["id"] for r in results}
                ],
                "cases": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
