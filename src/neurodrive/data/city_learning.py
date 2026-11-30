"""Expert annotations for the separate known-city learning task; not the v1 benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image

from neurodrive.data.city_recovery import (
    preferred_training_speed,
    recovery_action,
    recovery_decision,
    recovery_enabled,
)
from neurodrive.data.collector import capture_image, selected_action, write_json
from neurodrive.simulator.city_scene import CityConfig, add_city, city_environment
from neurodrive.simulator.metadrive_support import verify_installation


def make_environment(config, traffic_seed, side_cameras=False):
    from metadrive import MetaDriveEnv
    from metadrive.manager.traffic_manager import PGTrafficManager

    class SeededTraffic(PGTrafficManager):
        def seed(self, random_seed):
            super().seed(traffic_seed)

        def reset(self):
            self.seed(traffic_seed)
            return super().reset()

    class CityLearningEnv(MetaDriveEnv):
        def setup_engine(self):
            super().setup_engine()
            self.engine.update_manager("traffic_manager", SeededTraffic())

    return CityLearningEnv(city_environment(config, side_cameras=side_cameras))


def collect(
    output,
    traffic_seed,
    traffic=True,
    lateral=0.0,
    heading=0.0,
    perturb=False,
    learner_checkpoint=None,
    recovery_lateral=1.0,
    recovery_heading=0.18,
    recovery_disagreement=0.2,
    config=None,
    predictive_yield_teacher=False,
    stall_window=0,
    smooth_route_teacher=False,
    side_cameras=False,
    outer_lane_reference=False,
    recover_stopped_learner=False,
    calibrated_dynamics=False,
    stopped_recovery_delay=0,
    teacher_horizon=4.0,
    constant_command_teacher=False,
    uniform_teacher_speed=False,
    training_turn_speed=None,
    recovery_start_step=0,
    longitudinal_only_recovery=False,
):
    if longitudinal_only_recovery and (learner_checkpoint is None or perturb):
        raise ValueError("Speed-only training assistance requires an unperturbed CNN learner")
    if stopped_recovery_delay < 0:
        raise ValueError("Training recovery delay must be nonnegative")
    if not np.isfinite(teacher_horizon) or not 0.8 <= teacher_horizon <= 4.0:
        raise ValueError("Training forecast horizon must be between 0.8 and 4 seconds")
    preferred_training_speed(18, "left", training_turn_speed)
    recovery_enabled(0, recovery_start_step)
    if not output.resolve().is_relative_to(Path("data/city-learning").resolve()):
        raise ValueError("City learning episodes must remain outside the original dataset.")
    verify_installation()
    config = config or CityConfig(max_steps=900)
    if traffic:
        config = replace(config, traffic_density=0.05, traffic_mode="respawn")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema": "city_learning_v1",
        "status": "in_progress",
        "config": asdict(config),
        "traffic_seed": traffic_seed,
        "lateral_offset_m": lateral,
        "heading_offset_rad": heading,
        "perturbed_behavior": perturb,
        "label_timing": "pre_action_observation_to_expert_action",
        "benchmark_eligible": False,
        "task": "known city; episode/traffic-seed partitions",
        "training_mode": "expert_annotated_learner"
        if learner_checkpoint
        else "expert_demonstration",
        "learner_checkpoint": str(learner_checkpoint) if learner_checkpoint else None,
        "teacher": "IDM steering + privileged predicted-overlap yield labels"
        if predictive_yield_teacher
        else "IDM",
        "training_only_stall_window": stall_window,
        "smooth_route_teacher": smooth_route_teacher,
        "camera_views": ["front", "left", "right"] if side_cameras else ["front"],
        "outer_lane_reference": outer_lane_reference,
        "calibrated_training_ego_dynamics": calibrated_dynamics,
        "training_teacher_horizon_s": teacher_horizon,
        "constant_command_training_teacher": constant_command_teacher,
        "uniform_training_cruise": uniform_teacher_speed,
        "training_turn_preference_kmh": training_turn_speed,
        "training_recovery_start_step": recovery_start_step,
        "training_longitudinal_only_recovery": longitudinal_only_recovery,
        "training_recovery_thresholds": {
            "lateral_m": recovery_lateral,
            "heading_rad": recovery_heading,
            "steering_disagreement": recovery_disagreement,
            "symmetric_longitudinal_disagreement": recover_stopped_learner,
            "unnecessary_braking_delay_decisions": stopped_recovery_delay,
        },
        "source_sha256": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__),
                Path(__file__).with_name("city_teacher.py"),
                Path(__file__).with_name("pursuit_teacher.py"),
                Path(__file__).with_name("planned_speed_teacher.py"),
                Path(__file__).with_name("city_speed_dynamics.py"),
                Path(__file__).with_name("city_recovery.py"),
                Path("src/neurodrive/simulator/route_guidance.py"),
                Path("src/neurodrive/simulator/city_cameras.py"),
                Path("src/neurodrive/simulator/city_scene.py"),
                Path("src/neurodrive/simulator/city_spawn.py"),
            ]
        },
    }
    source = output / "source"
    source.mkdir()
    for path in report["source_sha256"]:
        (source / Path(path).name).write_bytes(Path(path).read_bytes())
    write_json(output / "episode.json", report)
    images, labels, commands, speeds, navigation_features = [], [], [], [], []
    side_images = {"left": [], "right": []}
    rng = np.random.default_rng(traffic_seed + 7919)
    started = time.perf_counter()
    try:
        with ExitStack() as cleanup:
            env = make_environment(config, traffic_seed, side_cameras=side_cameras)
            cleanup.callback(env.close)
            _, info = env.reset(seed=config.seed)
            if side_cameras:
                from neurodrive.simulator.city_cameras import mount_side_cameras

                report["camera_calibration"] = mount_side_cameras(env)
            scene, buildings, _ = add_city(env, config)
            cleanup.callback(scene.removeNode)
            lane = env.agent.lane
            longitude, current_lat = lane.local_coordinates(env.agent.position)
            env.agent.set_position(lane.position(longitude, current_lat + lateral))
            env.agent.set_heading_theta(env.agent.heading_theta + heading)
            if config.ensure_clear_spawn:
                from neurodrive.simulator.city_spawn import separate_initial_overlaps

                report["initial_spawn_protocol"] = separate_initial_overlaps(env)
            report.update(
                blocks=env.current_map.get_meta_data()["block_sequence"],
                spawn_lane_index=list(env.agent.lane_index),
                building_count=len(buildings),
            )
            from metadrive.policy.idm_policy import IDMPolicy

            expert = IDMPolicy(env.agent, random_seed=traffic_seed)
            cleanup.callback(expert.destroy)
            expert.target_speed = config.target_speed_kmh
            expert.enable_lane_change = False
            route_lane_index = int(env.agent.lane_index[-1])
            if outer_lane_reference:
                route_lane_index = len(env.agent.navigation.current_ref_lanes) - 1
            report["planned_lane_index"] = route_lane_index
            if smooth_route_teacher:
                from neurodrive.data.pursuit_teacher import PursuitTeacher

                smooth_teacher = PursuitTeacher(
                    env, config.target_speed_kmh, cautious=not uniform_teacher_speed
                )
                smooth_teacher.lane_index = route_lane_index
                report["teacher"] = (
                    "Pursuit steering + multi-speed trajectory teacher; training only"
                )
            learner = None
            if learner_checkpoint is not None:
                import torch

                from neurodrive.models.city_policy import CityPolicy

                torch.set_num_threads(2)
                learner = CityPolicy(learner_checkpoint)
                if learner.requires_side_views and not side_cameras:
                    raise ValueError("This learner requires --side-cameras")
                if learner.requires_local_route and (
                    learner.route_lane_preference.startswith("outer legal lane")
                    != outer_lane_reference
                ):
                    raise ValueError("Teaching and learner planned-lane preferences must match")
            recovery_steps = 0
            resume_error_streak = 0
            interventions = 0
            outcome = "step_limit"
            noise = 0.0
            clearance_hold = 0
            max_traffic = 0
            recent = deque(maxlen=stall_window or 1)
            with (output / "samples.jsonl").open("x") as log:
                for index in range(config.max_steps):
                    image = capture_image(env, 640, 360)
                    views = None
                    if side_cameras:
                        from neurodrive.simulator.city_cameras import capture_side_views

                        views = capture_side_views(env)
                    image = np.asarray(
                        Image.fromarray(image).resize((160, 90), Image.Resampling.BILINEAR)
                    )
                    speed = float(env.agent.speed_km_h)
                    command = info["navigation_command"]
                    navigation = np.asarray(
                        env.agent.navigation.get_navi_info(), dtype=np.float32
                    ).copy()
                    debug_scene = None
                    if smooth_route_teacher:
                        debug_scene = {
                            "ego_heading": float(env.agent.heading_theta),
                            "ego_size": [env.agent.LENGTH, env.agent.WIDTH],
                            "traffic": [
                                {
                                    "position": np.asarray(v.position).tolist(),
                                    "velocity": np.asarray(v.velocity).tolist(),
                                    "heading": float(v.heading_theta),
                                    "size": [v.LENGTH, v.WIDTH],
                                }
                                for v in env.engine.traffic_manager.traffic_vehicles
                            ],
                        }
                    if command not in {"forward", "left", "right"}:
                        raise ValueError("Unexpected city navigation instruction.")
                    action, raw = selected_action(expert)
                    if smooth_route_teacher:
                        action = smooth_teacher.act()
                        raw = action.copy()
                    yield_time = None
                    target_label = None
                    speed_forecast = None
                    if predictive_yield_teacher and smooth_route_teacher:
                        from neurodrive.data.planned_speed_teacher import choose_speed

                        target_label, speed_forecast = choose_speed(
                            env,
                            route_lane_index,
                            preferred_speed=preferred_training_speed(
                                smooth_teacher.target_speed, command, training_turn_speed
                            ),
                            calibrated_dynamics=calibrated_dynamics,
                            horizon=teacher_horizon,
                            allow_future_braking=not constant_command_teacher,
                        )
                        action[1] = float(np.clip(0.2 * (target_label - speed), -1, 1))
                    elif predictive_yield_teacher:
                        from neurodrive.data.city_teacher import collision_lookahead

                        yield_teacher = expert
                        if smooth_route_teacher:
                            from types import SimpleNamespace

                            from neurodrive.simulator.route_guidance import route_anchor

                            lane = route_anchor(env.agent, route_lane_index)[3]
                            yield_teacher = SimpleNamespace(
                                routing_target_lane=lane, target_speed=smooth_teacher.target_speed
                            )
                            target_label = smooth_teacher.target_speed
                        yield_time = collision_lookahead(
                            env,
                            yield_teacher,
                            horizon=3.0,
                            search_radius=80 if smooth_route_teacher else 35,
                            planned_lane_index=route_lane_index if smooth_route_teacher else None,
                            traffic_routes=smooth_route_teacher,
                        )
                        if smooth_route_teacher:
                            clearance_hold = (
                                5 if yield_time is not None else max(0, clearance_hold - 1)
                            )
                        if yield_time is not None or clearance_hold:
                            target_label = 0.0
                            action[1] = float(np.clip(-0.2 * speed, -1, 1))
                    behavior = action.copy()
                    learner_action = None
                    intervened = False
                    if learner is not None:
                        from neurodrive.simulator.route_guidance import (
                            local_route_points,
                            route_anchor,
                        )

                        extra = {"side_views": views} if side_cameras else {}
                        learner_action = learner(
                            image,
                            speed,
                            command,
                            navigation=navigation if learner.traffic_navigation_used else None,
                            local_route=local_route_points(env.agent, route_lane_index)
                            if learner.requires_local_route
                            else None,
                            **extra,
                        )
                        target_lane = (
                            route_anchor(env.agent, route_lane_index)[3]
                            if (smooth_route_teacher)
                            else expert.routing_target_lane
                        )
                        longitudinal, lateral_error = target_lane.local_coordinates(
                            env.agent.position
                        )
                        heading_error = (
                            env.agent.heading_theta
                            - target_lane.heading_theta_at(longitudinal)
                            + np.pi
                        ) % (2 * np.pi) - np.pi
                        geometry_error = (
                            abs(lateral_error) > recovery_lateral
                            or abs(heading_error) > recovery_heading
                            or abs(learner_action[0] - action[0]) > recovery_disagreement
                        )
                        needs_recovery, resume_error_streak = recovery_decision(
                            geometry_error,
                            learner_action[1] - action[1],
                            recover_stopped_learner,
                            stopped_recovery_delay,
                            resume_error_streak,
                            recovery_steps > 0,
                        )
                        if not recovery_enabled(index, recovery_start_step):
                            needs_recovery = False
                            resume_error_streak = 0
                            recovery_steps = 0
                        if needs_recovery:
                            recovery_steps = 12
                        intervened = recovery_steps > 0
                        if intervened:
                            recovery_steps -= 1
                            interventions += 1
                        behavior = recovery_action(
                            action, learner_action, intervened, longitudinal_only_recovery
                        )
                        if longitudinal_only_recovery and behavior[0] != learner_action[0]:
                            raise RuntimeError("Speed-only training changed the CNN steering")
                    if perturb and index > 20 and index % 45 < 4:
                        if index % 45 == 0:
                            noise = float(rng.choice([-1, 1]) * 0.07)
                        behavior[0] = float(np.clip(behavior[0] + noise, -1, 1))
                    position = np.asarray(env.agent.position, dtype=float).tolist()
                    images.append(image.copy())
                    if side_cameras:
                        for name in side_images:
                            side_images[name].append(views[name].copy())
                    labels.append(action)
                    commands.append(command)
                    speeds.append(speed)
                    navigation_features.append(navigation)
                    _, _, terminated, truncated, info = env.step(behavior)
                    if not np.allclose(
                        [info["steering"], info["acceleration"]], behavior, atol=1e-6, rtol=0
                    ):
                        raise RuntimeError(
                            "Applied city collection behavior does not match command."
                        )
                    count = len(env.engine.traffic_manager.traffic_vehicles)
                    max_traffic = max(max_traffic, count)
                    row = {
                        "observation_step": index,
                        "next_step": index + 1,
                        "speed_kmh": speed,
                        "navigation_command": command,
                        "navigation_features": navigation.tolist(),
                        "expert_action": action,
                        "expert_raw": raw,
                        "target_speed_label_kmh": target_label,
                        "training_teacher_predicted_overlap_s": yield_time,
                        "training_only_speed_forecast": speed_forecast,
                        "behavior_action": behavior,
                        "learner_action": learner_action,
                        "learner_target_speed_kmh": learner.last_target_speed if learner else None,
                        "learner_speed_head_kmh": learner.last_speed_head_kmh if learner else None,
                        "learner_stop_probability": learner.last_stop_probability
                        if learner
                        else None,
                        "unnecessary_braking_streak": resume_error_streak,
                        "training_intervention": intervened,
                        "position": position,
                        "next_crash": bool(info["crash"]),
                        "next_crash_types": {
                            key: bool(info.get(key, False))
                            for key in (
                                "crash_vehicle",
                                "crash_object",
                                "crash_building",
                                "crash_sidewalk",
                            )
                        },
                        "training_only_privileged_scene": debug_scene,
                        "next_off_road": bool(info["out_of_road"]),
                        "next_arrived": bool(info["arrive_dest"]),
                        "route_completion": float(info["route_completion"]),
                        "active_traffic": count,
                    }
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    recent.append((row["route_completion"], speed))
                    if terminated or truncated or row["next_crash"] or row["next_off_road"]:
                        outcome = (
                            "crash"
                            if row["next_crash"]
                            else "off_road"
                            if row["next_off_road"]
                            else "arrived"
                            if row["next_arrived"]
                            else "timeout"
                            if truncated
                            else "unexpected_termination"
                        )
                        break
                    if stall_window and len(recent) == stall_window:
                        progress, recent_speeds = zip(*recent, strict=True)
                        if max(progress) - min(progress) < 0.003 and max(recent_speeds) < 0.5:
                            outcome = "training_stall"
                            break
            report.update(
                status="complete",
                outcome=outcome,
                frames=len(images),
                max_active_traffic=max_traffic,
                final_route_completion=float(info["route_completion"]),
                elapsed_seconds=time.perf_counter() - started,
                training_interventions=interventions,
            )
        np.savez_compressed(
            output / "frames.npz",
            images=np.stack(images),
            actions=np.asarray(labels, dtype=np.float32),
            speeds=np.asarray(speeds, dtype=np.float32),
            commands=np.asarray(commands, dtype="U7"),
            navigation_features=np.asarray(navigation_features, dtype=np.float32),
            **{
                name + "_images": np.stack(frames)
                for name, frames in side_images.items()
                if side_cameras
            },
        )
        report["data_sha256"] = hashlib.sha256((output / "frames.npz").read_bytes()).hexdigest()
        report["samples_sha256"] = hashlib.sha256(
            (output / "samples.jsonl").read_bytes()
        ).hexdigest()
        write_json(output / "episode.json", report)
        return report
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", frames=len(images))
        write_json(output / "episode.json", report)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--traffic-seed", type=int, required=True)
    p.add_argument("--empty", action="store_true")
    p.add_argument("--lateral", type=float, default=0.0)
    p.add_argument("--heading", type=float, default=0.0)
    p.add_argument("--perturb", action="store_true")
    p.add_argument("--learner-checkpoint", type=Path)
    p.add_argument("--recovery-lateral", type=float, default=1.0)
    p.add_argument("--recovery-heading", type=float, default=0.18)
    p.add_argument("--recovery-disagreement", type=float, default=0.2)
    p.add_argument("--config", type=Path)
    p.add_argument("--predictive-yield-teacher", action="store_true")
    p.add_argument("--stall-window", type=int, default=200)
    p.add_argument("--smooth-route-teacher", action="store_true")
    p.add_argument("--side-cameras", action="store_true")
    p.add_argument("--outer-lane-reference", action="store_true")
    p.add_argument("--recover-stopped-learner", action="store_true")
    p.add_argument("--calibrated-dynamics", action="store_true")
    p.add_argument("--stopped-recovery-delay", type=int, default=0)
    p.add_argument("--teacher-horizon", type=float, default=4.0)
    p.add_argument("--constant-command-teacher", action="store_true")
    p.add_argument("--uniform-teacher-speed", action="store_true")
    p.add_argument("--training-turn-speed", type=float)
    p.add_argument("--recovery-start-step", type=int, default=0)
    p.add_argument("--longitudinal-only-recovery", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            collect(
                a.output,
                a.traffic_seed,
                not a.empty,
                a.lateral,
                a.heading,
                a.perturb,
                a.learner_checkpoint,
                a.recovery_lateral,
                a.recovery_heading,
                a.recovery_disagreement,
                CityConfig(**json.loads(a.config.read_text())) if a.config else None,
                a.predictive_yield_teacher,
                a.stall_window,
                a.smooth_route_teacher,
                a.side_cameras,
                a.outer_lane_reference,
                a.recover_stopped_learner,
                a.calibrated_dynamics,
                a.stopped_recovery_delay,
                a.teacher_horizon,
                a.constant_command_teacher,
                a.uniform_teacher_speed,
                a.training_turn_speed,
                a.recovery_start_step,
                a.longitudinal_only_recovery,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
