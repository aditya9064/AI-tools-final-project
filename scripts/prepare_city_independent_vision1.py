"""Preserve trained non-left functions and give the learned left policy its own encoder."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

from neurodrive.models.city_maneuver_vision import (
    ManeuverVisionTrafficCNN,
    initialize_learned_maneuvers,
)
from neurodrive.models.city_multiview import MULTIVIEW_PREPROCESSING, MultiViewTrafficCNN
from neurodrive.models.train_city import verify_holdout
from neurodrive.simulator.city_spawn import valid_initial_scene_report


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(617)
    base = Path("results/city-learning/generalization-v1")
    retained_path = base / "camera-retention2/epoch-60.pt"
    left_path = base / "camera-left1/epoch-80.pt"
    baseline = read(base / "retention2-current-runtime-check62/report.json")
    assert baseline["arrived"] and not baseline["collision"] and not baseline["off_road"]
    assert baseline["expert_controls_at_runtime"] is False
    assert baseline["external_emergency_brake"] is False
    assert baseline["max_moving_traffic"] > 0 and valid_initial_scene_report(baseline)
    assert baseline["config"]["map"] == "XSXT" and baseline["config"]["seed"] == 62
    assert baseline["traffic_seed"] == 2052
    assert baseline["checkpoint_sha256"] == digest(base / "model-dual-retention2-epoch60/best.pt")
    prior_combined = read(base / "model-dual-retention2-epoch60/protocol.json")
    assert prior_combined["camera_checkpoint_sha256"] == digest(retained_path)
    plan_path = Path("config/city_generalization_navigation_v3_independent1.json")
    plan = read(plan_path)
    parent_path = left_path.parent / "protocol.json"
    ancestors = []
    while str(parent_path) not in ancestors:
        ancestors.append(str(parent_path))
        parent = read(parent_path)
        verify_holdout(parent["episodes"], plan)
        previous = parent.get("ancestor_protocol") or (
            str(Path(parent["initial_checkpoint"]).parent / "protocol.json")
            if parent.get("initial_checkpoint")
            else None
        )
        if not previous:
            break
        parent_path = Path(previous)
    assert str(retained_path.parent / "protocol.json") in ancestors
    retained_protocol = read(retained_path.parent / "protocol.json")
    left_protocol = read(left_path.parent / "protocol.json")
    assert retained_protocol["camera_preprocessing"] == MULTIVIEW_PREPROCESSING
    assert left_protocol["camera_preprocessing"] == MULTIVIEW_PREPROCESSING
    retained_sha, left_sha = digest(retained_path), digest(left_path)
    retained_saved = torch.load(retained_path, map_location="cpu", weights_only=True)
    left_saved = torch.load(left_path, map_location="cpu", weights_only=True)
    assert retained_saved["traffic_navigation_used"] is False
    assert left_saved["traffic_navigation_used"] is True
    retained, left = MultiViewTrafficCNN().eval(), MultiViewTrafficCNN().eval()
    retained.load_state_dict(retained_saved["state_dict"])
    left.load_state_dict(left_saved["state_dict"])
    model = ManeuverVisionTrafficCNN().eval()
    initialize_learned_maneuvers(model, retained, left)
    assigned = {
        **{"vision." + k: v for k, v in retained.vision.state_dict().items()},
        **{"left_vision." + k: v for k, v in left.vision.state_dict().items()},
        **{
            f"branches.{i}." + k: v
            for i in range(3)
            for k, v in (left if i == 1 else retained).branches[i].state_dict().items()
        },
    }
    assert set(model.state_dict()) == set(assigned)
    assert all(torch.equal(value, assigned[key]) for key, value in model.state_dict().items())
    images = torch.rand(12, 45, 64, 128) - 0.5
    speeds = torch.rand(12) * 30
    commands = torch.arange(12) % 3
    navigation = torch.rand(12, 50) * 2 - 1
    with torch.inference_mode():
        expected = retained(images, speeds, commands, torch.zeros_like(navigation))
        left_expected = left(images, speeds, commands, navigation)
        expected = torch.where((commands == 1)[:, None], left_expected, expected)
        actual = model(images, speeds, commands, navigation)
    error = float((actual - expected).abs().max())
    assert error < 1e-6
    output = base / "camera-independent1"
    output.mkdir(exist_ok=False)
    (output / "source").mkdir()
    sources = [Path(__file__)] + [
        Path("src/neurodrive/models") / name
        for name in (
            "city_maneuver_vision.py",
            "city_multiview.py",
            "city_dual.py",
            "city_policy.py",
            "city_navigation.py",
            "train_city.py",
        )
    ]
    sources.append(Path("src/neurodrive/simulator/city_spawn.py"))
    for path in sources:
        shutil.copyfile(path, output / "source" / path.name)
    protocol = {
        "task": "Separate learned visual encoders for left and non-left maneuvers",
        "architecture": "ManeuverVisionTrafficCNN",
        "camera_views": ["front", "left", "right"],
        "camera_preprocessing": MULTIVIEW_PREPROCESSING,
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {"forward": False, "left": True, "right": False},
        "vision_frozen": True,
        "epochs": 0,
        "new_gradient_updates": 0,
        "training_device": "CPU tensor assembly; learned source fits archived in ancestry",
        "episodes": left_protocol["episodes"],
        "sample_counts": left_protocol["sample_counts"],
        "sample_counts_scope": "Latest left-source fit, not new fitting or unique ancestry totals",
        "source_fit_sample_counts": {
            "retained_forward_right": retained_protocol["sample_counts"],
            "left": left_protocol["sample_counts"],
        },
        "holdout_plan": plan,
        "initial_checkpoint": str(left_path),
        "initial_checkpoint_sha256": left_sha,
        "ancestor_protocol": str(left_path.parent / "protocol.json"),
        "verified_ancestor_protocols": ancestors,
        "independent_visual_branches": {
            "retained_forward_right": str(retained_path),
            "retained_sha256": retained_sha,
            "left": str(left_path),
            "left_sha256": left_sha,
            "selection_input": "Existing turn instruction only; no route ID or traffic seed",
            "all_parameters_equal_declared_sources": True,
            "functional_maneuver_equivalence_verified": True,
            "max_function_probe_error": error,
            "baseline_current_runtime_report": "retention2-current-runtime-check62/report.json",
            "baseline_report_sha256": digest(
                base / "retention2-current-runtime-check62/report.json"
            ),
            "new_gradient_updates": 0,
        },
        "source_sha256": {str(p): digest(p) for p in sources},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": "ManeuverVisionTrafficCNN",
            "traffic_navigation_used": True,
            "epoch": 0,
            "validation": {
                "scope": "No new offline fit; qualify the assembled model with native driving",
                "functional_probe_error": error,
            },
        },
        output / "best.pt",
    )
    assert digest(retained_path) == retained_sha and digest(left_path) == left_sha
    (output / "training.json").write_text(
        json.dumps(
            {
                "assembly": "Copied trained maneuver functions with independent visual features",
                "new_gradient_updates": 0,
                "parameters": sum(p.numel() for p in model.parameters()),
                "seconds": time.perf_counter() - started,
                "source_checkpoints_unchanged": True,
                "closed_loop_acceptance_pending": True,
            },
            indent=2,
        )
        + "\n"
    )
    print("Prepared one conditional CNN; all native qualification remains pending", flush=True)


if __name__ == "__main__":
    main()
