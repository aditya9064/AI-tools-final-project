"""Freeze a candidate and open a declared untouched city/traffic suite exactly once."""

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from neurodrive.models.train_city import verify_holdout
from neurodrive.simulator.city_spawn import valid_initial_scene_report


def read(path):
    return json.loads(path.read_text())


def layout_signature(report):
    return hashlib.sha256(
        json.dumps(
            {
                "blocks": report["blocks"],
                "lane_num": report["config"]["lane_num"],
                "lane_width": report["config"]["lane_width"],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def development_cases_match(development, plan):
    expected = list(plan["baseline_cases"]) + [
        {"id": "regression-meridian-known30", **case} for case in plan["regression_cases"]
    ]
    actual = [item.get("case") for item in development.get("cases", [])]
    if len(actual) != len(expected) or any(not isinstance(case, dict) for case in actual):
        return False

    def canonical(case):
        return json.dumps(case, sort_keys=True)

    expected_keys = [canonical(case) for case in expected]
    actual_keys = [canonical(case) for case in actual]
    return (
        len(set(expected_keys)) == len(expected_keys)
        and len(set(actual_keys)) == len(actual_keys)
        and set(expected_keys) == set(actual_keys)
    )


def additional_development_checks(base, sha):
    """A declared extra check cannot be pending or failed when the fresh suite opens."""
    checks = []
    for path in sorted(base.glob("*.plan.json")):
        plan = read(path)
        if plan.get("sha256") != sha or not plan.get("native_gates_unchanged"):
            continue
        if plan.get("fresh_test") is not False:
            continue
        run = path.name.removesuffix(".plan.json")
        summary_path = base / (run + ".summary.json")
        if not summary_path.exists():
            raise ValueError("Additional development check is still pending: " + run)
        summary = read(summary_path)
        if summary.get("passed") is not True or summary.get("plan") != plan:
            raise ValueError("Additional development check rejected this checkpoint: " + run)
        report = read(base / run / "report.json")
        if not (
            report == summary.get("report")
            and report.get("arrived")
            and not report.get("collision")
            and not report.get("off_road")
            and report.get("max_moving_traffic", 0) > 0
            and report.get("expert_controls_at_runtime") is False
            and report.get("external_emergency_brake") is False
            and report.get("checkpoint_sha256") == sha
            and valid_initial_scene_report(report)
        ):
            raise ValueError("Additional native report does not pass: " + run)
        checks.append(
            {
                "plan": str(path),
                "plan_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "summary": str(summary_path),
                "summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                "run": run,
                "report": report,
            }
        )
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--plan", type=Path, default=Path("config/city_generalization_v1.json"))
    parser.add_argument("--label", required=True)
    parser.add_argument("--development-summary", type=Path, required=True)
    args = parser.parse_args()
    base = Path("results/city-learning/generalization-v1")
    plan = read(args.plan)
    protocol = read(args.checkpoint.parent / "protocol.json")
    verify_holdout(protocol["episodes"], plan)
    all_collection_episodes = list(protocol["episodes"])
    ancestors = []
    ancestor = protocol.get("ancestor_protocol")
    while ancestor and ancestor not in ancestors:
        ancestors.append(ancestor)
        parent = read(Path(ancestor))
        verify_holdout(parent["episodes"], plan)
        all_collection_episodes.extend(parent["episodes"])
        previous = parent.get("initial_checkpoint")
        ancestor = parent.get("ancestor_protocol") or (
            str(Path(previous).parent / "protocol.json") if previous else None
        )
    seen_layouts = {
        layout_signature(e["manifest"])
        for e in all_collection_episodes
        if e["manifest"].get("blocks")
    }
    sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    development = read(args.development_summary)
    expected_development_cases = len(plan["baseline_cases"]) + len(plan["regression_cases"])
    if (
        not development.get("passed")
        or not development_cases_match(development, plan)
        or development.get("sha256") != sha
        or len(development.get("cases", [])) != expected_development_cases
        or not all(
            item.get("passed")
            and item["report"].get("arrived")
            and not item["report"].get("collision")
            and not item["report"].get("off_road")
            and item["report"].get("max_moving_traffic", 0) > 0
            and item["report"].get("expert_controls_at_runtime") is False
            and item["report"].get("external_emergency_brake") is False
            and item["report"].get("checkpoint_sha256") == sha
            and valid_initial_scene_report(item["report"])
            for item in development.get("cases", [])
        )
    ):
        raise ValueError(
            "Every development case must pass with this immutable checkpoint "
            "before opening final routes"
        )
    extra_checks = additional_development_checks(base, sha)
    frozen = base / (args.label + "-frozen.json")
    with frozen.open("x") as stream:
        json.dump(
            {
                "checkpoint": str(args.checkpoint),
                "sha256": sha,
                "plan": plan,
                "all_final_routes_and_traffic_excluded_from_corpus": True,
                "verified_ancestor_protocols": ancestors,
                "additional_development_checks": extra_checks,
                "development_summary": str(args.development_summary),
                "development_summary_sha256": hashlib.sha256(
                    args.development_summary.read_bytes()
                ).hexdigest(),
                "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "runner_source": str(base / (args.label + "-runner.py")),
            },
            stream,
            indent=2,
        )
    with (base / (args.label + "-runner.py")).open("x") as stream:
        stream.write(Path(__file__).read_text())
    results = []
    for i, case in enumerate(plan["reserved_final"], 1):
        config = case.get("config", f"config/city-generalization/reserved-{i}.json")
        configuration = read(Path(config))
        assert configuration["map"] == case["map"] and configuration["seed"] == case["map_seed"]
        output = base / (args.label + f"-route{i}")
        assert hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() == sha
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
                    config,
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
        report = read(output / "report.json")
        assert (
            report["config"]["map"] == case["map"] and report["config"]["seed"] == case["map_seed"]
        )
        assert report["traffic_seed"] == case["traffic_seed"]
        geometry_seen = layout_signature(report) in seen_layouts if report.get("blocks") else None
        passed = (
            process.returncode == 0
            and report.get("arrived")
            and not report.get("collision")
            and not report.get("off_road")
            and report.get("max_moving_traffic", 0) > 0
            and report.get("expert_controls_at_runtime") is False
            and report.get("external_emergency_brake") is False
            and report.get("checkpoint_sha256") == sha
            and geometry_seen is False
            and valid_initial_scene_report(report)
        )
        results.append(
            {
                "case": case,
                "run": output.name,
                "passed": bool(passed),
                "report": report,
                "layout_geometry_seen_in_collection": geometry_seen,
            }
        )
        (base / (args.label + "-outcomes.json")).write_text(json.dumps(results, indent=2) + "\n")
        print("HELD OUT", i, report.get("outcome", report["status"]), bool(passed), flush=True)
    passed = all(r["passed"] for r in results)
    (base / (args.label + "-summary.json")).write_text(
        json.dumps(
            {
                "passed": passed,
                "checkpoint": str(args.checkpoint),
                "sha256": sha,
                "cases": results,
                "scope": "Finite untouched layout/traffic suite, not universal driving reliability",
            },
            indent=2,
        )
        + "\n"
    )
    print("UNTOUCHED SUITE", "PASSED" if passed else "FAILED", flush=True)


if __name__ == "__main__":
    main()
