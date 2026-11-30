"""Small, bounded MetaDrive expert collection with explicit pre-action labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from neurodrive.data.preprocessing import metadrive_camera_to_rgb
from neurodrive.data.validation import validate_episode, validate_sample
from neurodrive.simulator.metadrive_support import verify_installation


@dataclass(frozen=True)
class CollectionConfig:
    map: str = "SC"
    seed: int = 0
    frames: int = 250
    target_speed_kmh: float = 20.0
    width: int = 160
    height: int = 90
    warmup_steps: int = 5

    def __post_init__(self) -> None:
        if not isinstance(self.map, str) or not self.map or set(self.map) - {"S", "C"}:
            raise ValueError("This initial collector supports only straight/curve maps (S and C).")
        for field in ("seed", "frames", "width", "height", "warmup_steps"):
            value = getattr(self, field)
            if type(value) is not int or value < 0:
                raise ValueError(f"{field} must be a nonnegative integer.")
        if self.frames < 2 or self.width <= 0 or self.height <= 0:
            raise ValueError("At least two frames and positive image dimensions are required.")
        if not math.isfinite(self.target_speed_kmh) or not 0 < self.target_speed_kmh <= 30:
            raise ValueError("Initial expert speed must be finite and within (0, 30] km/h.")


def write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def selected_action(expert) -> tuple[list[float], list[float]]:
    raw = np.asarray(expert.act(), dtype=float)
    if raw.shape != (2,) or not np.isfinite(raw).all():
        raise RuntimeError("Expert returned an invalid steering/longitudinal action.")
    return np.clip(raw, -1, 1).tolist(), raw.tolist()


def capture_image(env, width: int, height: int) -> np.ndarray:
    position = np.asarray(env.agent.position).copy()
    step = env.episode_step
    # Flush camera rendering without ticking physics or advancing the decision step.
    env.engine.graphicsEngine.renderFrame()
    env.engine.graphicsEngine.renderFrame()
    pixels = env.engine.get_sensor("rgb_camera").perceive(to_float=False)
    if env.episode_step != step or not np.array_equal(position, np.asarray(env.agent.position)):
        raise RuntimeError("Camera capture unexpectedly advanced vehicle state.")
    if pixels.shape != (height, width, 3) or pixels.dtype != np.uint8:
        raise RuntimeError("Camera must return an HxWx3 uint8 RGB image.")
    if not np.isfinite(pixels).all() or pixels.max() == pixels.min():
        raise RuntimeError("Camera returned an invalid or blank image.")
    return metadrive_camera_to_rgb(pixels)


def environment_config(config: CollectionConfig) -> dict:
    """Share camera, physics and control settings between collection and reference tests."""
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.policy.env_input_policy import EnvInputPolicy

    return {
        "use_render": True,
        "window_size": (640, 360),
        "multi_thread_render": False,
        "image_observation": True,
        "image_on_cuda": False,
        "norm_pixel": False,
        "stack_size": 1,
        "agent_policy": EnvInputPolicy,
        "manual_control": False,
        "traffic_density": 0.0,
        "map": config.map,
        "start_seed": config.seed,
        "num_scenarios": 1,
        "horizon": config.frames + config.warmup_steps + 1,
        "physics_world_step_size": 0.02,
        "decision_repeat": 5,
        "show_interface": False,
        "show_interface_navi_mark": False,
        "show_policy_mark": False,
        "sensors": {
            "rgb_camera": (RGBCamera, config.width, config.height),
            "main_camera": (),
        },
        "vehicle_config": {
            "image_source": "rgb_camera",
            "show_navi_mark": False,
            "show_dest_mark": False,
            "show_line_to_dest": False,
            "show_line_to_navi_mark": False,
            "show_navigation_arrow": False,
            "enable_reverse": False,
        },
    }


def collect(output: Path, config: CollectionConfig) -> dict[str, object]:
    source_revision = verify_installation()
    from metadrive import MetaDriveEnv
    from metadrive.policy.idm_policy import IDMPolicy

    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    manifest = {
        "schema_version": 1,
        "status": "in_progress",
        "mode": "expert_behavioral_cloning",
        "episode_id": output.name,
        "simulator": "MetaDrive",
        "source_revision": source_revision,
        "config": asdict(config),
        "width": config.width,
        "height": config.height,
        "frames": 0,
        "visual_navigation_overlays": False,
        "camera_native_color_space": "BGR",
        "color_space": "RGB",
        "label_timing": "observation_before_selected_action",
        "expert": "IDMPolicy",
        "model_input_fields": ["image", "speed_kmh", "navigation_command"],
    }
    write_json(output / "episode.json", manifest)
    started = time.perf_counter()
    try:
        with ExitStack() as cleanup:
            env = MetaDriveEnv(environment_config(config))
            cleanup.callback(env.close)
            _, info = env.reset(seed=config.seed)
            expert = IDMPolicy(env.agent, random_seed=config.seed)
            cleanup.callback(expert.destroy)
            expert.target_speed = config.target_speed_kmh
            expert.enable_lane_change = False
            route = {
                "blocks": env.current_map.get_meta_data()["block_sequence"],
                "spawn_lane_index": list(env.agent.lane_index),
                "checkpoints": list(env.agent.navigation.checkpoints),
            }
            route_json = json.dumps(route, sort_keys=True, allow_nan=False)
            manifest.update(
                {
                    "route_id": hashlib.sha256(route_json.encode()).hexdigest(),
                    "route": route,
                    "decision_dt_s": 0.1,
                    "first_observation_step": config.warmup_steps,
                    "camera_position": list(env.engine.get_sensor("rgb_camera").cam.getPos()),
                    "camera_hpr": list(env.engine.get_sensor("rgb_camera").cam.getHpr()),
                }
            )
            write_json(output / "episode.json", manifest)
            for _ in range(config.warmup_steps):
                action, _ = selected_action(expert)
                _, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    raise RuntimeError(f"Expert episode ended during warmup: {info}")
            outcome = "frame_limit"
            with (output / "samples.jsonl").open("x", encoding="utf-8") as samples:
                for index in range(config.frames):
                    step = env.episode_step
                    pixels = capture_image(env, config.width, config.height)
                    image_path = output / f"images/{index:06d}.png"
                    Image.fromarray(pixels).save(image_path)
                    row = {
                        "episode_id": manifest["episode_id"],
                        "route_id": manifest["route_id"],
                        "observation_step": step,
                        "sim_time_s": step * 0.1,
                        "image": f"images/{index:06d}.png",
                        "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        "speed_kmh": float(env.agent.speed_km_h),
                        "position": np.asarray(env.agent.position, dtype=float).tolist(),
                        "heading_rad": float(env.agent.heading_theta),
                        "navigation_command": info["navigation_command"],
                    }
                    action, raw = selected_action(expert)
                    if env.episode_step != step:
                        raise RuntimeError("Expert selection advanced the simulation.")
                    _, _, terminated, truncated, next_info = env.step(action)
                    row.update(
                        {
                            "steer": action[0],
                            "throttle_brake": action[1],
                            "expert_raw_steer": raw[0],
                            "expert_raw_throttle_brake": raw[1],
                            "applied_steer": float(next_info["steering"]),
                            "applied_throttle_brake": float(next_info["acceleration"]),
                            "next_step": env.episode_step,
                            "next_terminated": bool(terminated),
                            "next_truncated": bool(truncated),
                            "next_crash": bool(next_info["crash"]),
                            "next_out_of_road": bool(next_info["out_of_road"]),
                            "next_arrived": bool(next_info["arrive_dest"]),
                            "next_route_completion": float(next_info["route_completion"]),
                        }
                    )
                    validate_sample(row, index=index, manifest=manifest)
                    samples.write(json.dumps(row, allow_nan=False) + "\n")
                    samples.flush()
                    manifest["frames"] = index + 1
                    if terminated or truncated:
                        if next_info["crash"]:
                            outcome = "crash"
                        elif next_info["out_of_road"]:
                            outcome = "out_of_road"
                        elif next_info["arrive_dest"]:
                            outcome = "arrived"
                        elif truncated:
                            outcome = "timeout"
                        else:
                            raise RuntimeError(f"Unrecognized episode termination: {next_info}")
                        break
            manifest.update(
                {
                    "status": "complete",
                    "outcome": outcome,
                    "elapsed_seconds": time.perf_counter() - started,
                }
            )
        write_json(output / "episode.json", manifest)
        quality = validate_episode(output)
        write_json(output / "quality.json", quality)
        return quality
    except (OSError, RuntimeError, ValueError, KeyError, KeyboardInterrupt) as exc:
        manifest.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        write_json(output / "episode.json", manifest)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New episode directory.")
    parser.add_argument("--map", default="SC")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", type=int, default=250)
    parser.add_argument("--target-speed", type=float, default=20.0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        config = CollectionConfig(
            map=args.map, seed=args.seed, frames=args.frames, target_speed_kmh=args.target_speed
        )
        report = collect(args.output, config)
        print(json.dumps(report, indent=2, allow_nan=False))
        if report["failed_expert_episode"]:
            logging.error(
                "Expert episode failed: %s. Retained and flagged, not hidden.", report["outcome"]
            )
            return 2
    except KeyboardInterrupt:
        logging.error("Collection interrupted; incomplete episode is not valid training data.")
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as exc:
        logging.error("Collection failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
