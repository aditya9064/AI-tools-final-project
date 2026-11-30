"""Freeze independently trained route and camera CNNs into one driving checkpoint."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

from neurodrive.models.city_dual import (
    DUAL_OUTER_PREPROCESSING,
    DUAL_OUTER_STOP_PREPROCESSING,
    DUAL_PREPROCESSING,
    DUAL_REGRESSION_PREPROCESSING,
    DualCityCNN,
    initialize_traffic,
)
from neurodrive.models.city_multiview import MULTIVIEW_PREPROCESSING, MultiViewCityCNN


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", type=Path, required=True)
    p.add_argument("--camera", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--regression-only", action="store_true")
    p.add_argument("--outer-lane", action="store_true")
    p.add_argument("--side-cameras", action="store_true")
    a = p.parse_args()
    if a.camera.name == "best.pt" and not (a.camera.parent / "training.json").exists():
        raise ValueError("Camera best checkpoint can still change")
    a.output.mkdir(parents=True, exist_ok=False)
    route = torch.load(a.route, map_location="cpu", weights_only=True)
    camera = torch.load(a.camera, map_location="cpu", weights_only=True)
    independent = camera.get("architecture") in {
        "ManeuverVisionTrafficCNN",
        "ContextManeuverVisionTrafficCNN",
        "WideContextManeuverVisionTrafficCNN",
        "DiscreteLeftManeuverVisionTrafficCNN",
        "ResidualLeftManeuverVisionTrafficCNN",
        "WideAllManeuverVisionTrafficCNN",
    }
    residual = camera.get("architecture") == "ResidualLeftManeuverVisionTrafficCNN"
    if residual:
        if not a.side_cameras:
            raise ValueError("Residual visual branches require side cameras")
        from neurodrive.models.city_residual_left import ResidualLeftManeuverVisionCityCNN

        model = ResidualLeftManeuverVisionCityCNN()
    elif independent:
        if not a.side_cameras:
            raise ValueError("Independent visual branches require side cameras")
        from neurodrive.models.city_maneuver_vision import (
            ContextManeuverVisionCityCNN,
            DiscreteLeftManeuverVisionCityCNN,
            ManeuverVisionCityCNN,
            WideAllManeuverVisionCityCNN,
            WideContextManeuverVisionCityCNN,
        )

        model = {
            "ManeuverVisionTrafficCNN": ManeuverVisionCityCNN,
            "ContextManeuverVisionTrafficCNN": ContextManeuverVisionCityCNN,
            "WideContextManeuverVisionTrafficCNN": WideContextManeuverVisionCityCNN,
            "DiscreteLeftManeuverVisionTrafficCNN": DiscreteLeftManeuverVisionCityCNN,
            "WideAllManeuverVisionTrafficCNN": WideAllManeuverVisionCityCNN,
        }[camera["architecture"]]()
    else:
        model = MultiViewCityCNN() if a.side_cameras else DualCityCNN()
    model.route.load_state_dict(route["state_dict"])
    if camera.get("architecture") == "CityNavigationCNN":
        initialize_traffic(model.traffic, camera)
    else:
        model.traffic.load_state_dict(camera["state_dict"])
    preprocessing = DUAL_REGRESSION_PREPROCESSING if a.regression_only else DUAL_PREPROCESSING
    if a.outer_lane:
        preprocessing = (
            DUAL_OUTER_PREPROCESSING if a.regression_only else DUAL_OUTER_STOP_PREPROCESSING
        )
    if a.side_cameras:
        if not a.outer_lane or a.regression_only:
            raise ValueError(
                "Three-view city experiment uses outer route guidance and learned stop"
            )
        preprocessing = MULTIVIEW_PREPROCESSING
    protocol = json.loads((a.camera.parent / "protocol.json").read_text())
    source = a.output / "source"
    source.mkdir()
    paths = (
        [Path(__file__)]
        + [
            Path("src/neurodrive/models") / f
            for f in (
                "city_dual.py",
                "city_policy.py",
                "city_navigation.py",
                "train_camera_traffic.py",
                "train_route_cnn.py",
            )
        ]
        + [Path("src/neurodrive/simulator") / f for f in ("city.py", "route_guidance.py")]
        + [Path("src/neurodrive/simulator/city_spawn.py")]
    )
    for path in paths:
        shutil.copyfile(path, source / path.name)
    if a.side_cameras:
        extras = [
            Path("src/neurodrive/models/city_multiview.py"),
            Path("src/neurodrive/models/train_city_multiview.py"),
            Path("src/neurodrive/simulator/city_cameras.py"),
            Path("src/neurodrive/simulator/city_scene.py"),
        ]
        for path in extras:
            shutil.copyfile(path, source / path.name)
        paths += extras
    if independent:
        path = Path("src/neurodrive/models/city_maneuver_vision.py")
        shutil.copyfile(path, source / path.name)
        paths.append(path)
    if residual:
        path = Path("src/neurodrive/models/city_residual_left.py")
        shutil.copyfile(path, source / path.name)
        paths.append(path)
    protocol.update(
        task="Dual CNN city driving: learned route steering and camera traffic speed",
        architecture=type(model).__name__,
        preprocessing=preprocessing,
        camera_only=False,
        camera_views=["front", "left", "right"] if a.side_cameras else ["front"],
        route_lane_preference=preprocessing.get("route_lane_preference", "initial lane"),
        expert_at_inference=False,
        rule_based_emergency_braking=False,
        inputs=[
            "5-frame history of front/left/right mounted RGB views"
            if a.side_cameras
            else "5-frame RGB history",
            "speed",
            "turn instruction",
        ]
        + (["navigation history"] if protocol.get("traffic_navigation_used", True) else [])
        + [
            "5 planned lane points from simulator map and ego pose",
        ],
        outputs=["route Conv1D CNN steering", "camera Conv2D CNN desired speed"]
        + ([] if a.regression_only else ["camera CNN stop probability"]),
        route_checkpoint=str(a.route),
        camera_checkpoint=str(a.camera),
        route_checkpoint_sha256=hashlib.sha256(a.route.read_bytes()).hexdigest(),
        camera_checkpoint_sha256=hashlib.sha256(a.camera.read_bytes()).hexdigest(),
        route_training_protocol=json.loads((a.route.parent / "protocol.json").read_text()),
        synthetic_path_data_sha256=hashlib.sha256(
            (a.route.parent / "synthetic.npz").read_bytes()
        ).hexdigest(),
        ancestor_protocol=str(a.camera.parent / "protocol.json"),
        source_sha256={str(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in paths},
    )
    (a.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "preprocessing": preprocessing,
            "architecture": type(model).__name__,
            "control_mode": "target-speed",
            "traffic_navigation_used": protocol.get("traffic_navigation_used", True),
            "route_validation": route["validation"],
            "camera_validation": camera["validation"],
        },
        a.output / "best.pt",
    )
    (a.output / "training.json").write_text(
        json.dumps(
            {
                "parameters": sum(p.numel() for p in model.parameters()),
                "assembly": "Frozen independently trained CNN branches",
                "training_device": f"camera: {protocol.get('training_device', 'mps')}; route: cpu",
                "closed_loop_acceptance_pending": True,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
