"""Verify the rule-based expert stops behind one stationary vehicle."""

from __future__ import annotations

import argparse
import json
import logging
import math
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from neurodrive.data.collector import (
    CollectionConfig,
    capture_image,
    environment_config,
    selected_action,
    write_json,
)
from neurodrive.simulator.metadrive_support import verify_installation


@dataclass(frozen=True)
class StopCriteria:
    max_steps: int = 300
    hold_steps: int = 20
    stopped_speed_kmh: float = 0.5
    minimum_clearance_m: float = 2.0
    minimum_approach_m: float = 2.0
    minimum_peak_speed_kmh: float = 3.0

    def __post_init__(self) -> None:
        for name in ("max_steps", "hold_steps"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")
        if self.hold_steps > self.max_steps:
            raise ValueError("Hold duration cannot exceed episode limit.")
        for name in (
            "stopped_speed_kmh",
            "minimum_clearance_m",
            "minimum_approach_m",
            "minimum_peak_speed_kmh",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")


@dataclass
class StopTracker:
    criteria: StopCriteria
    peak_speed_kmh: float = 0.0
    minimum_clearance_m: float = math.inf
    consecutive_stopped_steps: int = 0
    brake_steps: int = 0
    obstacle_detected: bool = False

    def update(
        self,
        *,
        speed_kmh: float,
        clearance_m: float,
        approach_m: float,
        longitudinal_action: float,
        detected: bool,
    ) -> bool:
        for value in (speed_kmh, clearance_m, approach_m, longitudinal_action):
            if not math.isfinite(value):
                raise ValueError("Stop-test measurements must be finite.")
        if speed_kmh < 0 or not -1 <= longitudinal_action <= 1:
            raise ValueError("Invalid speed or longitudinal action.")
        self.peak_speed_kmh = max(self.peak_speed_kmh, speed_kmh)
        self.minimum_clearance_m = min(self.minimum_clearance_m, clearance_m)
        self.brake_steps += longitudinal_action < -0.01
        self.obstacle_detected |= detected
        stopped = (
            speed_kmh <= self.criteria.stopped_speed_kmh
            and clearance_m >= self.criteria.minimum_clearance_m
            and approach_m >= self.criteria.minimum_approach_m
            and self.peak_speed_kmh >= self.criteria.minimum_peak_speed_kmh
            and self.brake_steps > 0
            and self.obstacle_detected
            and self.minimum_clearance_m >= self.criteria.minimum_clearance_m
        )
        self.consecutive_stopped_steps = self.consecutive_stopped_steps + 1 if stopped else 0
        return self.consecutive_stopped_steps >= self.criteria.hold_steps


def run(output: Path, *, seed: int = 0, criteria: StopCriteria | None = None) -> dict[str, object]:
    criteria = criteria if criteria is not None else StopCriteria()
    config = CollectionConfig(map="S", seed=seed, frames=criteria.max_steps, warmup_steps=0)
    revision = verify_installation()
    from metadrive import MetaDriveEnv
    from metadrive.component.vehicle.vehicle_type import TrafficDefaultVehicle
    from metadrive.constants import DEFAULT_AGENT
    from metadrive.policy.idm_policy import IDMPolicy

    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "in_progress",
        "mode": "expert_obstacle_stop_reference_not_learned_driving",
        "source_revision": revision,
        "seed": seed,
        "map": "S",
        "target_speed_kmh": config.target_speed_kmh,
        "criteria": asdict(criteria),
        "decision_dt_s": 0.1,
        "obstacle_center_distance_at_spawn_m": 25.0,
        "visual_navigation_overlays": False,
        "color_space": "RGB",
        "longitudinal_control": "IDMPolicy; no external emergency brake or learned model",
    }
    write_json(output / "report.json", report)
    tracker = StopTracker(criteria)
    try:
        with ExitStack() as cleanup:
            options = environment_config(config)
            options["random_spawn_lane_index"] = False
            options["agent_configs"] = {
                DEFAULT_AGENT: {
                    "spawn_lane_index": (">>", ">>>", 0),
                    "spawn_longitude": 5.0,
                    "spawn_lateral": 0.0,
                }
            }
            env = MetaDriveEnv(options)
            cleanup.callback(env.close)
            env.reset(seed=seed)
            ego = env.agent
            lane = ego.lane
            initial_longitude, _ = lane.local_coordinates(ego.position)
            obstacle_longitude = initial_longitude + 25.0
            if obstacle_longitude + ego.LENGTH / 2 >= lane.length:
                raise RuntimeError(
                    "Straight lane is too short for the specified obstacle placement."
                )
            blocker = env.engine.spawn_object(
                TrafficDefaultVehicle,
                vehicle_config={
                    "spawn_lane_index": ego.lane_index,
                    "spawn_longitude": obstacle_longitude,
                    "spawn_lateral": 0.0,
                    "enable_reverse": False,
                    "show_navi_mark": False,
                    "show_dest_mark": False,
                    "show_line_to_dest": False,
                    "show_line_to_navi_mark": False,
                    "show_navigation_arrow": False,
                },
            )
            cleanup.callback(env.engine.clear_objects, [blocker.id], force_destroy=True)
            # Bullet's vehicle suspension also needs a zero-mass chassis to remain stationary.
            blocker.body.setMass(0.0)
            blocker.set_static(True)
            initial_blocker_position = np.asarray(blocker.position, dtype=float).copy()
            expert = IDMPolicy(ego, random_seed=seed)
            cleanup.callback(expert.destroy)
            expert.enable_lane_change = False
            expert.target_speed = config.target_speed_kmh
            outcome = "timeout"
            collision = False
            off_road = False
            with (output / "trajectory.jsonl").open("x", encoding="utf-8") as trajectory:
                for step in range(criteria.max_steps):
                    pixels = capture_image(env, config.width, config.height)
                    if step in {0, 30}:
                        Image.fromarray(pixels).save(output / f"rgb-{step:03d}.png")
                    surroundings = ego.lidar.get_surrounding_objects(ego)
                    detected = any(obj.id == blocker.id for obj in surroundings)
                    action, raw = selected_action(expert)
                    _, _, terminated, truncated, info = env.step(action)
                    if not np.allclose(
                        [info["steering"], info["acceleration"]], action, rtol=0, atol=1e-6
                    ):
                        raise RuntimeError("Selected expert action was not applied to the vehicle.")
                    obstacle_displacement = float(
                        np.linalg.norm(np.asarray(blocker.position) - initial_blocker_position)
                    )
                    obstacle_speed = float(blocker.speed_km_h)
                    if obstacle_displacement > 0.01 or obstacle_speed > 0.01:
                        raise RuntimeError(
                            f"Obstacle moved: displacement={obstacle_displacement:.6f} m, "
                            f"speed={obstacle_speed:.6f} km/h."
                        )
                    longitude, lateral = lane.local_coordinates(ego.position)
                    blocker_longitude, blocker_lateral = lane.local_coordinates(blocker.position)
                    if (
                        abs(blocker_lateral) > 0.1
                        or abs(blocker_longitude - obstacle_longitude) > 0.1
                    ):
                        raise RuntimeError("Obstacle placement does not match the scenario.")
                    clearance = blocker_longitude - longitude - (ego.LENGTH + blocker.LENGTH) / 2
                    speed = float(ego.speed_km_h)
                    collision |= bool(info["crash"])
                    off_road |= bool(info["out_of_road"])
                    stopped = tracker.update(
                        speed_kmh=speed,
                        clearance_m=float(clearance),
                        approach_m=float(longitude - initial_longitude),
                        longitudinal_action=action[1],
                        detected=detected,
                    )
                    row = {
                        "decision_step": env.episode_step,
                        "speed_kmh": speed,
                        "bumper_clearance_m": float(clearance),
                        "approach_m": float(longitude - initial_longitude),
                        "lateral_offset_m": float(lateral),
                        "steer": action[0],
                        "throttle_brake": action[1],
                        "raw_expert_action": raw,
                        "obstacle_detected": detected,
                        "obstacle_displacement_m": obstacle_displacement,
                        "obstacle_speed_kmh": obstacle_speed,
                        "consecutive_stopped_steps": tracker.consecutive_stopped_steps,
                        "crash": collision,
                        "out_of_road": off_road,
                    }
                    trajectory.write(json.dumps(row, allow_nan=False) + "\n")
                    trajectory.flush()
                    if collision or off_road:
                        outcome = "collision" if collision else "out_of_road"
                        break
                    if abs(lateral) > lane.width / 2:
                        outcome = "left_obstacle_lane"
                        break
                    if clearance < criteria.minimum_clearance_m:
                        outcome = "unsafe_clearance"
                        break
                    if stopped:
                        outcome = "safe_stop"
                        Image.fromarray(capture_image(env, config.width, config.height)).save(
                            output / "rgb-stopped.png"
                        )
                        break
                    if terminated or truncated:
                        outcome = "unexpected_termination"
                        break
            report.update(
                {
                    "status": "passed" if outcome == "safe_stop" else "failed",
                    "outcome": outcome,
                    "steps": step + 1,
                    "peak_speed_kmh": tracker.peak_speed_kmh,
                    "final_speed_kmh": speed,
                    "minimum_bumper_clearance_m": tracker.minimum_clearance_m,
                    "final_bumper_clearance_m": float(clearance),
                    "approach_distance_m": float(longitude - initial_longitude),
                    "held_stop_sim_seconds": tracker.consecutive_stopped_steps * 0.1,
                    "braking_steps": tracker.brake_steps,
                    "obstacle_detected": tracker.obstacle_detected,
                    "collision": collision,
                    "off_road": off_road,
                    "obstacle_stationary_verified": True,
                    "limitations": (
                        "One stationary vehicle on a straight road; expert uses lidar/world state."
                    ),
                }
            )
        write_json(output / "report.json", report)
        return report
    except (OSError, RuntimeError, ValueError, KeyError, KeyboardInterrupt) as exc:
        report.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        write_json(output / "report.json", report)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New results directory.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report = run(args.output, seed=args.seed)
        print(json.dumps(report, indent=2, allow_nan=False))
        if report["status"] != "passed":
            logging.error("Obstacle stopping test failed: %s", report["outcome"])
            return 1
    except KeyboardInterrupt:
        logging.error("Obstacle stopping test interrupted; no successful result.")
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, ImportError) as exc:
        logging.error("Obstacle stopping test failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
