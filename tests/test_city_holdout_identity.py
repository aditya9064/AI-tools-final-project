import runpy
from copy import deepcopy
from pathlib import Path


def test_final_guard_accepts_reordering_but_rejects_duplicate_or_replaced_cases():
    match = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/test_city_holdout.py")
    )["development_cases_match"]
    plan = {
        "baseline_cases": [
            {"id": "a", "config": "a.json", "traffic_seed": 10},
            {"id": "b", "config": "b.json", "traffic_seed": 20},
        ],
        "regression_cases": [{"config": "known.json", "traffic_seed": 30}],
    }
    cases = plan["baseline_cases"] + [
        {"id": "regression-meridian-known30", **plan["regression_cases"][0]}
    ]
    development = {"cases": [{"case": c} for c in reversed(cases)]}
    assert match(development, plan)
    duplicate = deepcopy(development)
    duplicate["cases"][1] = deepcopy(duplicate["cases"][0])
    assert not match(duplicate, plan)
    changed_seed = deepcopy(development)
    changed_seed["cases"][1]["case"]["traffic_seed"] += 1
    assert not match(changed_seed, plan)
    assert not match({"cases": development["cases"][:-1]}, plan)


def test_final_guard_blocks_pending_or_failed_extra_development_checks(tmp_path):
    import json

    import pytest

    guard = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "scripts/test_city_holdout.py")
    )["additional_development_checks"]
    plan = {"sha256": "chosen", "native_gates_unchanged": True, "fresh_test": False}
    (tmp_path / "priority.plan.json").write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="still pending"):
        guard(tmp_path, "chosen")
    (tmp_path / "priority.summary.json").write_text(json.dumps({"plan": plan, "passed": False}))
    with pytest.raises(ValueError, match="rejected this checkpoint"):
        guard(tmp_path, "chosen")
    assert guard(tmp_path, "different-checkpoint") == []
