"""Live simulator feasibility check; not learned driving or training-data collection."""

import argparse
import importlib.metadata
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
from metadrive import MetaDriveEnv
from metadrive.component.sensors.rgb_camera import RGBCamera
from PIL import Image

from neurodrive.data.preprocessing import metadrive_camera_to_rgb
from neurodrive.simulator.metadrive_support import verify_installation


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def run(output: Path) -> dict[str, object]:
    source_revision = verify_installation()
    output.mkdir(parents=True, exist_ok=False)
    env = MetaDriveEnv(
        {
            "use_render": True,
            "window_size": (640, 360),
            "image_observation": True,
            "image_on_cuda": False,
            "traffic_density": 0.0,
            "map": "S",
            "num_scenarios": 1,
            "start_seed": 0,
            "stack_size": 1,
            "sensors": {"rgb_camera": (RGBCamera, 160, 90), "main_camera": ()},
            "vehicle_config": {"image_source": "rgb_camera"},
        }
    )
    durations = []
    frames = []
    headings = []
    speeds = []
    started = time.perf_counter()
    try:
        env.reset(seed=0)
        initial_position = np.asarray(env.agent.position, dtype=float).copy()
        for step in range(60):
            action = [0.0, 0.3] if step < 35 else [0.03, 0.3] if step < 50 else [0.0, -0.5]
            before = time.perf_counter()
            observation, _, terminated, truncated, info = env.step(action)
            durations.append(time.perf_counter() - before)
            headings.append(float(env.agent.heading_theta))
            speeds.append(float(env.agent.speed_km_h))
            image = metadrive_camera_to_rgb(np.asarray(observation["image"])[..., -1])
            require(image.shape == (90, 160, 3), f"Unexpected RGB shape: {image.shape}")
            require(bool(np.isfinite(image).all()), "Camera contains non-finite values.")
            if step in {5, 30, 59}:
                require(float(image.max()) > float(image.min()), "Camera image is blank.")
                if image.dtype.kind == "f":
                    require(
                        0 <= float(image.min()) <= float(image.max()) <= 1,
                        "Expected normalized floating-point camera pixels.",
                    )
                frames.append(image.copy())
                pixels = image * 255 if image.dtype.kind == "f" else image
                Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8)).save(
                    output / f"rgb-{step:03d}.png"
                )
            require(
                not terminated and not truncated,
                f"Episode ended unexpectedly at step {step}: {info}",
            )
        displacement = float(
            np.linalg.norm(np.asarray(env.agent.position, dtype=float) - initial_position)
        )
        heading_change = abs(
            math.atan2(
                math.sin(headings[49] - headings[34]),
                math.cos(headings[49] - headings[34]),
            )
        )
        require(displacement > 1.0, f"Insufficient vehicle displacement: {displacement} m.")
        require(len(frames) == 3, "Expected three captured camera images.")
        require(not np.array_equal(frames[0], frames[-1]), "Camera frames did not change.")
        require(heading_change > math.radians(0.5), "Steering did not change vehicle heading.")
        require(speeds[-1] < speeds[49], "Braking did not reduce vehicle speed.")
        report = {
            "status": "passed",
            "mode": "scripted_control_feasibility_check",
            "platform": platform.platform(),
            "python": platform.python_version(),
            "versions": {
                package: importlib.metadata.version(package)
                for package in (
                    "metadrive-simulator",
                    "panda3d",
                    "numpy",
                    "gymnasium",
                    "opencv-python",
                )
            },
            "metadrive_source_revision": source_revision,
            "camera_shape": list(image.shape),
            "camera_dtype": str(image.dtype),
            "camera_native_color_space": "BGR",
            "saved_color_space": "RGB",
            "steps": len(durations),
            "displacement_m": displacement,
            "steering_heading_change_degrees": math.degrees(heading_change),
            "speed_before_braking_kmh": speeds[49],
            "speed_after_braking_kmh": speeds[-1],
            "mean_env_step_ms_excluding_first_five": float(np.mean(durations[5:]) * 1000),
            "p95_env_step_ms_excluding_first_five": float(np.percentile(durations[5:], 95) * 1000),
            "env_steps_per_second_excluding_first_five": float(1 / np.mean(durations[5:])),
            "elapsed_seconds_including_reset": time.perf_counter() - started,
            "images": [str(path.resolve()) for path in sorted(output.glob("rgb-*.png"))],
            "limitations": (
                "One empty straight road, low-resolution RGB, visible window, "
                "default visual overlays, no expert dataset or learned model. "
                "Environment throughput is not model-inference latency."
            ),
        }
    finally:
        env.close()
    (output / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory; never overwritten."
    )
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2, allow_nan=False))
