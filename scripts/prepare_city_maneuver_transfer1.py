"""Transfer compatible trained maneuver heads, then require one complete frozen-model gate."""

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from neurodrive.models.city_multiview import MultiViewTrafficCNN


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(2)
    base = Path("results/city-learning/generalization-v1")
    pending = base / "dual-context2-epoch60-development-summary.json"
    while not pending.exists():
        time.sleep(3)
    if read(pending)["passed"]:
        print("Current candidate passed development; no transfer prepared", flush=True)
        return
    started = time.monotonic()
    original = base / "camera-context1/best.pt"
    donor = base / "camera-pixel2/epoch-8.pt"
    original_sha, donor_sha = sha(original), sha(donor)
    initial = torch.load(original, map_location="cpu", weights_only=True)
    borrowed = torch.load(donor, map_location="cpu", weights_only=True)
    assert initial["traffic_navigation_used"] is True
    assert borrowed["traffic_navigation_used"] is False
    assert all(
        torch.equal(value, borrowed["state_dict"][key])
        for key, value in initial["state_dict"].items()
        if key.startswith("vision.")
    ), "Only identical visual feature spaces may share these heads"
    assert torch.count_nonzero(borrowed["state_dict"]["branches.1.0.weight"][:, -50:]) == 0
    state = {key: value.clone() for key, value in initial["state_dict"].items()}
    for key in state:
        if key.startswith("branches.1."):
            state[key] = borrowed["state_dict"][key].clone()
    models = []
    for weights in [initial["state_dict"], borrowed["state_dict"], state]:
        model = MultiViewTrafficCNN().eval()
        model.load_state_dict(weights)
        models.append(model)
    torch.manual_seed(719)
    image = torch.rand(6, 45, 64, 128) - 0.5
    speed = torch.rand(6) * 18
    command = torch.tensor([0, 1, 2, 0, 1, 2])
    navigation = torch.randn(6, 50)
    with torch.inference_mode():
        original_output = models[0](image, speed, command, navigation)
        donor_output = models[1](image, speed, command, torch.zeros_like(navigation))
        actual = models[2](image, speed, command, navigation)
    expected = torch.where((command == 1)[:, None], donor_output, original_output)
    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
    parent = original.parent / "protocol.json"
    parents = set()
    while parent and str(parent) not in parents:
        parents.add(str(parent))
        ancestor = read(parent).get("ancestor_protocol")
        parent = Path(ancestor) if ancestor else None
    assert str(donor.parent / "protocol.json") in parents
    camera = base / "camera-maneuver1"
    camera.mkdir(exist_ok=False)
    shutil.copytree(original.parent / "source", camera / "source")
    shutil.copyfile(__file__, camera / "source" / Path(__file__).name)
    source = read(original.parent / "protocol.json")
    protocol = {
        key: source[key]
        for key in [
            "architecture",
            "camera_views",
            "camera_preprocessing",
            "episodes",
            "sample_counts",
        ]
    }
    protocol.update(
        task="Transfer trained maneuver heads within an identical visual feature space",
        traffic_navigation_used=True,
        traffic_navigation_used_by_command={"forward": True, "left": False, "right": True},
        vision_frozen=True,
        training_device="CPU tensor transfer; no additional gradient updates",
        initial_checkpoint=str(original),
        initial_checkpoint_sha256=original_sha,
        ancestor_protocol=str(original.parent / "protocol.json"),
        holdout_plan=read(Path("config/city_generalization_navigation_v3_maneuver1.json")),
        source_sha256={**source["source_sha256"], str(Path(__file__)): sha(Path(__file__))},
        maneuver_transfer={
            "base": str(original),
            "base_sha256": original_sha,
            "left_donor": str(donor),
            "left_donor_sha256": donor_sha,
            "identical_encoder_verified": True,
            "functional_head_equivalence_verified": True,
            "new_gradient_updates": 0,
            "selection": "Existing maneuver instruction only; no route-ID or traffic-state switch",
        },
    )
    (camera / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    torch.save(
        {
            "state_dict": state,
            "architecture": "MultiViewTrafficCNN",
            "traffic_navigation_used": True,
            "epoch": 0,
            "validation": {},
        },
        camera / "best.pt",
    )
    (camera / "training.json").write_text(
        json.dumps(
            {
                "seconds": time.monotonic() - started,
                "parameters": sum(parameter.numel() for parameter in models[2].parameters()),
                "new_gradient_updates": 0,
                "identical_encoder_verified": True,
                "functional_head_equivalence_verified": True,
            },
            indent=2,
        )
        + "\n"
    )
    assert sha(original) == original_sha and sha(donor) == donor_sha
    tag = "dual-maneuver1"
    output = base / ("model-" + tag)
    subprocess.run(
        [
            sys.executable,
            "scripts/combine_city_cnns.py",
            "--route",
            str(base / "route-cnn-v2/best.pt"),
            "--camera",
            str(camera / "best.pt"),
            "--output",
            str(output),
            "--outer-lane",
            "--side-cameras",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            "scripts/test_city_development.py",
            "--checkpoint",
            str(output / "best.pt"),
            "--tag",
            tag,
        ],
        check=True,
    )
    summary = base / (tag + "-development-summary.json")
    if read(summary)["passed"]:
        subprocess.run(
            [
                sys.executable,
                "scripts/test_city_holdout.py",
                "--checkpoint",
                str(output / "best.pt"),
                "--plan",
                "config/city_generalization_navigation_v3_maneuver1.json",
                "--development-summary",
                str(summary),
                "--label",
                "holdout-" + tag,
            ],
            check=True,
        )
    else:
        print("Transferred model did not qualify; untouched suite remains closed", flush=True)


if __name__ == "__main__":
    main()
