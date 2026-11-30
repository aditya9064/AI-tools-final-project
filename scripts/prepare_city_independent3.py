"""Keep newly trained right-turn corrections and restore the retained forward function."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

from neurodrive.models.train_city import verify_holdout
from neurodrive.models.train_city_context_retention import traffic_model_from_saved


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(617)
    base = Path("results/city-learning/generalization-v1")
    initial = base / "camera-independent2/best.pt"
    retained = base / "camera-independent1/best.pt"
    parent = read(initial.parent / "protocol.json")
    plan = read(Path("config/city_generalization_navigation_v3_independent3.json"))
    ancestors = []
    path = initial.parent / "protocol.json"
    while str(path) not in ancestors:
        ancestors.append(str(path))
        p = read(path)
        verify_holdout(p["episodes"], plan)
        previous = p.get("ancestor_protocol")
        if not previous:
            break
        path = Path(previous)
    assert str(retained.parent / "protocol.json") in ancestors
    source_sha, retained_sha = digest(initial), digest(retained)
    source = traffic_model_from_saved(
        torch.load(initial, map_location="cpu", weights_only=True)
    ).eval()
    old = traffic_model_from_saved(
        torch.load(retained, map_location="cpu", weights_only=True)
    ).eval()
    assert type(source) is type(old)
    for key, value in old.state_dict().items():
        if key.startswith(("vision.", "left_vision.", "branches.1.")):
            assert torch.equal(source.state_dict()[key], value)
    model = traffic_model_from_saved(
        torch.load(initial, map_location="cpu", weights_only=True)
    ).eval()
    model.branches[0].load_state_dict(old.branches[0].state_dict())
    assigned = {
        key: old.state_dict()[key] if key.startswith("branches.0.") else value
        for key, value in source.state_dict().items()
    }
    assert all(torch.equal(value, assigned[key]) for key, value in model.state_dict().items())
    images = torch.rand(12, 45, 64, 128) - 0.5
    speeds, commands, navigation = torch.rand(12) * 30, torch.arange(12) % 3, torch.randn(12, 50)
    with torch.inference_mode():
        expected = torch.where(
            (commands == 0)[:, None],
            old(images, speeds, commands, navigation),
            source(images, speeds, commands, navigation),
        )
        error = float((model(images, speeds, commands, navigation) - expected).abs().max())
    assert error < 1e-6
    output = base / "camera-independent3"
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
            "train_city_context_retention.py",
        )
    ]
    for path in sources:
        shutil.copyfile(path, output / "source" / path.name)
    protocol = {
        "task": "Retained forward function with newly trained right-turn corrections",
        "architecture": type(model).__name__,
        "camera_views": parent["camera_views"],
        "camera_preprocessing": parent["camera_preprocessing"],
        "traffic_navigation_used": True,
        "per_maneuver_navigation_used": {"forward": False, "left": True, "right": False},
        "vision_frozen": True,
        "epochs": 0,
        "new_gradient_updates": 0,
        "training_device": "CPU tensor assembly; trained source head fits archived in ancestry",
        "episodes": parent["episodes"],
        "sample_counts": parent["sample_counts"],
        "sample_counts_scope": "Source head fit; no new assembly observations",
        "holdout_plan": plan,
        "initial_checkpoint": str(initial),
        "initial_checkpoint_sha256": source_sha,
        "ancestor_protocol": str(initial.parent / "protocol.json"),
        "verified_ancestor_protocols": ancestors,
        "frozen_forward_restore": {
            "base": str(initial),
            "base_sha256": source_sha,
            "forward_donor": str(retained),
            "forward_donor_sha256": retained_sha,
            "restored_parameter_prefix": "branches.0.",
            "all_other_tensors_unchanged": True,
            "same_visual_encoders_and_left_head_verified": True,
            "max_function_probe_error": error,
            "new_gradient_updates": 0,
            "selection_input": "Existing turn instruction; no route ID or traffic seed",
        },
        "source_sha256": {str(p): digest(p) for p in sources},
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "architecture": type(model).__name__,
            "traffic_navigation_used": True,
            "epoch": 0,
            "validation": {
                "scope": "Zero-SGD head restoration; every native case must be retested",
                "functional_probe_error": error,
            },
        },
        output / "best.pt",
    )
    (output / "training.json").write_text(
        json.dumps(
            {
                "new_gradient_updates": 0,
                "parameters": sum(p.numel() for p in model.parameters()),
                "seconds": time.perf_counter() - started,
                "closed_loop_acceptance_pending": True,
            },
            indent=2,
        )
        + "\n"
    )
    assert digest(initial) == source_sha and digest(retained) == retained_sha
    print(
        "Restored forward; kept trained right/left functions. Native qualification pending.",
        flush=True,
    )


if __name__ == "__main__":
    main()
