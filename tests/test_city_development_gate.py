"""The runner stops rejected candidates and can qualify only seven completed passes."""

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("arrived,expected_calls", [(False, 1), (True, 7)])
def test_development_gate_never_accepts_an_incomplete_trial_set(
    tmp_path, monkeypatch, arrived, expected_calls
):
    path = Path(__file__).resolve().parents[1] / "scripts/test_city_development.py"
    spec = importlib.util.spec_from_file_location("development_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.chdir(tmp_path)
    base = Path("results/city-learning/generalization-v1")
    model = base / "model"
    model.mkdir(parents=True)
    checkpoint = model / "best.pt"
    checkpoint.write_bytes(b"unit-test-frozen-checkpoint")
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (model / "training.json").write_text("{}")
    plan = {
        "baseline_cases": [
            {"id": f"baseline-{i}", "config": "unused.json", "traffic_seed": i} for i in range(6)
        ],
        "regression_cases": [{"config": "unused.json", "traffic_seed": 30}],
    }
    (model / "protocol.json").write_text(json.dumps({"holdout_plan": plan}))
    calls = []

    def fake_native_process(args, **kwargs):
        calls.append(args)
        output = Path(args[args.index("--output") + 1])
        output.mkdir()
        (output / "report.json").write_text(
            json.dumps(
                {
                    "status": "complete",
                    "outcome": "arrived" if arrived else "crash",
                    "arrived": arrived,
                    "collision": not arrived,
                    "off_road": False,
                    "max_moving_traffic": 10,
                    "checkpoint_sha256": sha,
                    "expert_controls_at_runtime": False,
                    "external_emergency_brake": False,
                }
            )
        )
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(runner.subprocess, "run", fake_native_process)
    monkeypatch.setattr(sys, "argv", [str(path), "--checkpoint", str(checkpoint), "--tag", "unit"])
    runner.main()
    summary = json.loads((base / "unit-development-summary.json").read_text())
    assert len(calls) == expected_calls
    assert summary["expected_cases"] == 7
    assert len(summary["skipped_cases"]) == 7 - expected_calls
    assert summary["passed"] is arrived
