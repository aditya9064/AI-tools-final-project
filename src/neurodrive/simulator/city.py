"""Run an opt-in fictional city scenario; never writes into the original benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from neurodrive.data.collector import capture_image, selected_action, write_json
from neurodrive.data.preprocessing import metadrive_camera_to_rgb
from neurodrive.simulator.city_scene import CityConfig, add_city, city_environment
from neurodrive.simulator.metadrive_support import verify_installation


def compose_video(
    ego,
    chase,
    config,
    controller,
    step,
    speed,
    command,
    outcome=None,
    action=None,
    target_speed=None,
    navigation_aided=False,
    planned_lane_points=None,
    side_views=None,
):
    canvas = Image.new("RGB", (960, 640), "#0b1423")
    canvas.paste(Image.fromarray(chase).resize((960, 540)), (0, 100))
    canvas.paste(Image.fromarray(ego).resize((240, 135)), (704, 116))
    draw = ImageDraw.Draw(canvas)
    font_path = "/System/Library/Fonts/Supplemental/Arial.ttf"
    big = ImageFont.truetype(font_path, 25)
    small = ImageFont.truetype(font_path, 17)
    label = (
        "SMOOTH TEACHER REFERENCE / NOT A CNN"
        if controller == "pursuit-reference"
        else "RULE-BASED EXPERT REFERENCE"
        if controller == "expert"
        else "FRONT + SIDE CAMERA CNN / ROUTE CNN + MAP GUIDANCE"
        if side_views is not None
        else "CAMERA SPEED CNN + ROUTE CNN / MAP GUIDANCE"
        if planned_lane_points is not None
        else "TRAINED CNN + ROUTE GUIDANCE"
        if navigation_aided
        else "TRAINED CITY CNN / STEERING + SPEED CHOICE"
        if controller == "city-cnn"
        else "EXISTING CNN / CITY OOD TEST"
    )
    draw.text((20, 12), f"NEURODRIVE / {config.name.upper()}", font=big, fill="#43ddbb")
    draw.text((20, 49), f"{label}  |  SIMULATION ONLY", font=small, fill="white")
    draw.text(
        (20, 76),
        f"t={step * 0.1:.1f}s  speed={speed:.1f}km/h  nav={command}  "
        f"traffic={config.traffic_density:.2f}",
        font=small,
        fill="#b7c6dc",
    )
    draw.rectangle((704, 251, 944, 274), fill="#0b1423")
    if controller == "city-cnn" and action is not None:
        draw.rectangle((16, 116, 460, 184), fill="#0b1423")
        longitudinal = f"BRAKE {-action[1]:.3f}" if action[1] < 0 else f"THROTTLE {action[1]:.3f}"
        draw.text(
            (26, 126), f"CNN STEER {action[0]:+.3f}  |  {longitudinal}", font=small, fill="#43ddbb"
        )
        if target_speed is not None:
            draw.text(
                (26, 154),
                f"CNN target {target_speed:.1f} km/h | P speed tracker",
                font=small,
                fill="white",
            )
    draw.text(
        (711, 253),
        "FRONT CAMERA / ACTUAL RENDER",
        font=ImageFont.truetype(font_path, 12),
        fill="white",
    )
    if planned_lane_points is not None:
        draw.rounded_rectangle((16, 430, 214, 590), radius=8, fill="#0b1423")
        draw.text(
            (26, 440),
            "PLANNED LANE / CNN INPUT",
            font=ImageFont.truetype(font_path, 11),
            fill="#b7c6dc",
        )
        route = np.asarray(planned_lane_points).reshape(5, 2)
        points = [(108, 574)] + [
            (float(np.clip(108 - 4 * y, 25, 204)), float(np.clip(574 - 5 * x, 461, 580)))
            for x, y in route
        ]
        draw.line(points, fill="#43ddbb", width=3)
        for x, y in points[1:]:
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill="white")
        draw.polygon([(108, 564), (102, 578), (114, 578)], fill="#43ddbb")
    if side_views is not None:
        for name, x in [("left", 704), ("right", 824)]:
            canvas.paste(Image.fromarray(side_views[name]).resize((120, 68)), (x, 300))
            draw.rectangle((x, 368, x + 120, 385), fill="#0b1423")
            draw.text(
                (x + 3, 371),
                name.upper() + " RGB / CNN INPUT",
                font=ImageFont.truetype(font_path, 8),
                fill="white",
            )
        draw.text(
            (706, 580),
            "CHASE VIEW / RECORDING ONLY",
            font=ImageFont.truetype(font_path, 10),
            fill="white",
        )
    draw.rectangle((12, 604, 947, 635), fill="#0b1423")
    playback = config.video_stride * config.video_fps / 10
    footer = f"Recorded run · {playback:g}x playback · Fictional city · Unsignalized intersections"
    draw.text(
        (20, 611),
        footer if outcome is None else f"FINAL OUTCOME: {outcome} | {footer}",
        font=ImageFont.truetype(font_path, 14),
        fill="white",
    )
    return np.asarray(canvas)


def run(
    config,
    output,
    controller="expert",
    models=Path("results/model-v1"),
    city_checkpoint=None,
    traffic_seed=None,
):
    output = output.resolve()
    if not any(
        output.is_relative_to(Path(root).resolve())
        for root in ("results/city", "results/city-learning")
    ):
        raise ValueError(
            "City outputs must live in results/city/, outside all benchmark directories."
        )
    if controller == "city-cnn" and city_checkpoint is None:
        raise ValueError("The trained city CNN requires --checkpoint.")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("FFmpeg is required for the actual-run MP4.")
    revision = verify_installation()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "in_progress",
        "scenario": "fictional_city_opt_in",
        "config": asdict(config),
        "controller": controller,
        "traffic_seed": traffic_seed,
        "source_revision": revision,
        "benchmark_eligible": False,
        "evidence_label": (
            "rule-based expert reference"
            if controller in {"expert", "pursuit-reference"}
            else "trained city CNN; actual closed-loop simulation trial; inspect model_inputs"
            if controller == "city-cnn"
            else "existing model out-of-distribution city evaluation; not retrained"
        ),
        "visual_buildings_have_collision_bodies": False,
        "video_playback_speed": config.video_stride * config.video_fps / 10,
        "limitations": (
            "Unsignalized synthetic intersections; no pedestrian or traffic-safety qualification."
        ),
    }
    write_json(output / "report.json", report)
    from metadrive import MetaDriveEnv

    video = None
    error = None
    trace = []
    side_enabled = False
    started = time.perf_counter()
    try:
        with ExitStack() as cleanup:
            if controller == "city-cnn":
                import torch

                from neurodrive.models.city_policy import CityPolicy

                torch.set_num_threads(2)
                predictor = CityPolicy(city_checkpoint)
                side_enabled = predictor.requires_side_views
            if traffic_seed is not None:
                from neurodrive.data.city_learning import make_environment

                env = make_environment(config, traffic_seed, side_cameras=side_enabled)
            else:
                env = MetaDriveEnv(city_environment(config, side_cameras=side_enabled))
            cleanup.callback(env.close)
            _, info = env.reset(seed=config.seed)
            if config.ensure_clear_spawn:
                from neurodrive.simulator.city_spawn import separate_initial_overlaps

                report["initial_spawn_protocol"] = separate_initial_overlaps(env)
            if side_enabled:
                from neurodrive.simulator.city_cameras import mount_side_cameras

                report["camera_calibration"] = mount_side_cameras(env)
            root, buildings, polylines = add_city(env, config)
            cleanup.callback(root.removeNode)
            blocks = env.current_map.get_meta_data()["block_sequence"]
            if not any(b["id"] in {"X", "T"} for b in blocks):
                raise RuntimeError("City did not generate an actual intersection.")
            report.update(
                blocks=blocks,
                building_count=len(buildings),
                min_building_lane_clearance_m=min(
                    b["conservative_lane_clearance_m"] for b in buildings
                ),
                source_sha256={
                    p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in [Path(__file__), Path(__file__).with_name("city_scene.py")]
                    + (
                        [Path(__file__).with_name("city_spawn.py")]
                        if config.ensure_clear_spawn
                        else []
                    )
                },
            )
            write_json(
                output / "scene.json",
                {
                    "buildings": buildings,
                    "lane_polylines": [p.tolist() for p in polylines],
                    "placement": (
                        "Bounding circle, all lane center samples at 1m, "
                        "global half-width, extra 1m allowance."
                    ),
                },
            )
            write_json(output / "report.json", report)
            if controller == "pursuit-reference":
                from neurodrive.data.pursuit_teacher import PursuitTeacher

                expert = PursuitTeacher(env, config.target_speed_kmh)
                cleanup.callback(expert.destroy)
                report.update(
                    expert_controls_at_runtime=True,
                    evidence_label="Smooth geometric teaching reference; not CNN performance",
                )
                write_json(output / "report.json", report)
            elif controller == "expert":
                from metadrive.policy.idm_policy import IDMPolicy

                expert = IDMPolicy(env.agent, random_seed=config.seed)
                cleanup.callback(expert.destroy)
                expert.enable_lane_change = False
                expert.target_speed = config.target_speed_kmh
            elif controller == "city-cnn":
                import torch

                from neurodrive.models.city_policy import CityPolicy

                torch.set_num_threads(2)
                route_lane_index = int(env.agent.lane_index[-1])
                if predictor.route_lane_preference.startswith("outer legal lane"):
                    route_lane_index = len(env.agent.navigation.current_ref_lanes) - 1
                report.update(
                    checkpoint=str(city_checkpoint),
                    checkpoint_sha256=hashlib.sha256(
                        Path(city_checkpoint).read_bytes()
                    ).hexdigest(),
                    steering_control="Conv1D route CNN"
                    if predictor.requires_local_route
                    else "navigation-aided CNN"
                    if predictor.requires_navigation
                    else "CNN",
                    longitudinal_control=(
                        "CNN target speed + P speed tracker"
                        if predictor.control_mode == "target-speed"
                        else "CNN throttle/brake"
                    ),
                    learned_control_mode=predictor.control_mode,
                    expert_controls_at_runtime=False,
                    external_emergency_brake=False,
                    model_inputs=[
                        "front/left/right RGB history"
                        if side_enabled
                        else "RGB history"
                        if predictor.temporal
                        else "RGB",
                        "current_speed",
                        "navigation_instruction",
                    ]
                    + (
                        ["route waypoint and curvature history"]
                        if predictor.requires_navigation and predictor.traffic_navigation_used
                        else []
                    )
                    + (
                        ["local planned lane points at 3,5,8,12,20m"]
                        if predictor.requires_local_route
                        else []
                    ),
                    camera_only=False if predictor.requires_navigation else True,
                    local_route_uses_simulator_map_and_ego_pose=predictor.requires_local_route,
                    route_lane_preference=predictor.route_lane_preference,
                    planned_lane_index=route_lane_index if predictor.requires_local_route else None,
                    learned_stop_head=predictor.learned_stop_head,
                    traffic_navigation_used=predictor.requires_navigation
                    and predictor.traffic_navigation_used,
                    camera_views=["front", "left", "right"] if side_enabled else ["front"],
                    rgb_history_offsets_s=[round(o * 0.1, 2) for o in predictor.frame_offsets],
                    navigation_aided=predictor.requires_navigation,
                    navigation_encoding=predictor.navigation_encoding
                    if predictor.traffic_navigation_used
                    else None,
                    policy_architecture=type(predictor.model).__name__,
                )
                write_json(output / "report.json", report)
            else:
                import torch

                from neurodrive.models.predict import Predictor

                torch.set_num_threads(2)
                predictor = Predictor(models, "cnn_augmented")
            log = (output / "trajectory.jsonl").open("x")
            cleanup.callback(log.close)
            video_log = (output / "ffmpeg.log").open("x")
            cleanup.callback(video_log.close)
            video = subprocess.Popen(
                [
                    shutil.which("ffmpeg"),
                    "-hide_banner",
                    "-loglevel",
                    "warning",
                    "-f",
                    "rawvideo",
                    "-pixel_format",
                    "rgb24",
                    "-video_size",
                    "960x640",
                    "-framerate",
                    str(config.video_fps),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(output / "run.mp4"),
                ],
                stdin=subprocess.PIPE,
                stdout=video_log,
                stderr=video_log,
            )
            outcome = "step_limit"
            commands = Counter()
            max_traffic = 0
            max_moving_traffic = 0
            captured = 0
            for step in range(config.max_steps):
                pixels = capture_image(env, 640, 360)
                side_views = None
                if side_enabled:
                    from neurodrive.simulator.city_cameras import capture_side_views

                    side_views = capture_side_views(env)
                speed = float(env.agent.speed_km_h)
                command = info["navigation_command"]
                commands[command] += 1
                max_traffic = max(max_traffic, len(env.engine.traffic_manager.traffic_vehicles))
                max_moving_traffic = max(
                    max_moving_traffic,
                    sum(
                        vehicle.speed_km_h > 1
                        for vehicle in env.engine.traffic_manager.traffic_vehicles
                    ),
                )
                if controller in {"expert", "pursuit-reference"}:
                    action, raw = selected_action(expert)
                else:
                    low = Image.fromarray(pixels).resize((160, 90), Image.Resampling.BILINEAR)
                    local_route = None
                    if controller == "city-cnn" and predictor.requires_local_route:
                        from neurodrive.simulator.route_guidance import local_route_points

                        local_route = local_route_points(env.agent, route_lane_index)
                    action = (
                        predictor(
                            low,
                            speed,
                            command,
                            navigation=env.agent.navigation.get_navi_info()
                            if predictor.requires_navigation and predictor.traffic_navigation_used
                            else None,
                            local_route=local_route,
                            side_views=side_views,
                        )
                        if controller == "city-cnn"
                        else [
                            predictor(low, speed, command),
                            float(np.clip((config.target_speed_kmh - speed) * 0.15, -1, 1)),
                        ]
                    )
                    raw = action.copy()
                if step % config.video_stride == 0:
                    chase = metadrive_camera_to_rgb(env.engine.main_camera.perceive(to_float=False))
                    frame = compose_video(
                        pixels,
                        chase,
                        config,
                        controller,
                        step,
                        speed,
                        command,
                        action=action,
                        target_speed=predictor.last_target_speed
                        if controller == "city-cnn"
                        else None,
                        navigation_aided=predictor.requires_navigation
                        if controller == "city-cnn"
                        else False,
                        planned_lane_points=local_route if controller == "city-cnn" else None,
                        side_views=side_views,
                    )
                    video.stdin.write(frame.tobytes())
                    captured += 1
                    if step % 100 == 0:
                        Image.fromarray(frame).save(output / f"view-{step:04d}.png")
                _, _, terminated, truncated, info = env.step(action)
                if not np.allclose(
                    [info["steering"], info["acceleration"]], action, rtol=0, atol=1e-6
                ):
                    raise RuntimeError("The simulator did not apply the selected city action.")
                row = {
                    "step": env.episode_step,
                    "sim_time_s": env.episode_step * 0.1,
                    "selected_action": action,
                    "raw_action": raw,
                    "speed_before_kmh": speed,
                    "speed_after_kmh": float(env.agent.speed_km_h),
                    "position": np.asarray(env.agent.position, dtype=float).tolist(),
                    "navigation_command": command,
                    "route_completion": float(info["route_completion"]),
                    "arrived": bool(info["arrive_dest"]),
                    "crash": bool(info["crash"]),
                    "off_road": bool(info["out_of_road"]),
                    "active_traffic": len(env.engine.traffic_manager.traffic_vehicles),
                    "cnn_target_speed_kmh": predictor.last_target_speed
                    if controller == "city-cnn"
                    else None,
                    "cnn_speed_head_kmh": predictor.last_speed_head_kmh
                    if controller == "city-cnn"
                    else None,
                    "cnn_stop_probability": predictor.last_stop_probability
                    if controller == "city-cnn"
                    else None,
                    "local_planned_route_points": local_route.tolist()
                    if controller == "city-cnn" and local_route is not None
                    else None,
                }
                log.write(json.dumps(row, allow_nan=False) + "\n")
                log.flush()
                trace.append(row)
                if terminated or truncated or row["crash"] or row["off_road"] or row["arrived"]:
                    outcome = (
                        "crash"
                        if row["crash"]
                        else "off_road"
                        if row["off_road"]
                        else "arrived"
                        if row["arrived"]
                        else "timeout"
                        if truncated
                        else "unexpected_termination"
                    )
                    break
            final = capture_image(env, 640, 360)
            final_sides = capture_side_views(env) if side_enabled else None
            chase = metadrive_camera_to_rgb(env.engine.main_camera.perceive(to_float=False))
            image = compose_video(
                final,
                chase,
                config,
                controller,
                len(trace),
                float(env.agent.speed_km_h),
                info["navigation_command"],
                outcome,
                action=trace[-1]["selected_action"] if trace else None,
                target_speed=predictor.last_target_speed if controller == "city-cnn" else None,
                navigation_aided=predictor.requires_navigation
                if controller == "city-cnn"
                else False,
                planned_lane_points=trace[-1].get("local_planned_route_points") if trace else None,
                side_views=final_sides,
            )
            Image.fromarray(image).save(output / "final.png")
            for _ in range(config.video_fps * 2):
                video.stdin.write(image.tobytes())
                captured += 1
            video.stdin.close()
            if video.wait(timeout=60) != 0:
                raise RuntimeError("MP4 encoding failed; inspect ffmpeg.log.")
            video = None
            report.update(
                status="complete",
                outcome=outcome,
                steps=len(trace),
                simulation_seconds=len(trace) * 0.1,
                final_route_completion=trace[-1]["route_completion"],
                arrived=outcome == "arrived",
                collision=any(r["crash"] for r in trace),
                off_road=any(r["off_road"] for r in trace),
                max_active_traffic=max_traffic,
                max_moving_traffic=max_moving_traffic,
                braking_decisions=sum(r["selected_action"][1] < -0.05 for r in trace),
                traffic_presence_verified=config.traffic_density == 0 or max_moving_traffic > 0,
                navigation_commands=dict(commands),
                mean_speed_kmh=float(np.mean([r["speed_before_kmh"] for r in trace])),
                observed_path_distance_m=sum(
                    math.dist(a["position"], b["position"])
                    for a, b in zip(trace, trace[1:], strict=False)
                ),
                video_frames=captured,
                video_path=str(output / "run.mp4"),
                elapsed_seconds=time.perf_counter() - started,
            )
        write_json(output / "report.json", report)
        return report
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        error = f"{type(exc).__name__}: {exc}"
        report.update(status="failed", error=error, recorded_steps=len(trace))
        write_json(output / "report.json", report)
        raise
    finally:
        if video is not None:
            if video.stdin is not None and not video.stdin.closed:
                video.stdin.close()
            try:
                video.wait(timeout=15)
            except subprocess.TimeoutExpired:
                video.terminate()
                video.wait(timeout=15)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/city.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--controller", choices=["expert", "cnn", "city-cnn", "pursuit-reference"], default="expert"
    )
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--traffic-seed", type=int)
    parser.add_argument("--light-traffic", action="store_true")
    parser.add_argument("--max-steps", type=int)
    args = parser.parse_args()
    config = CityConfig(**json.loads(args.config.read_text()))
    if args.light_traffic:
        # Trigger mode floors the tiny blocks' vehicle counts to zero at this density.
        config = replace(config, traffic_density=0.05, traffic_mode="respawn")
    if args.max_steps is not None:
        config = replace(config, max_steps=args.max_steps)
    try:
        print(
            json.dumps(
                run(
                    config,
                    args.output,
                    args.controller,
                    city_checkpoint=args.checkpoint,
                    traffic_seed=args.traffic_seed,
                ),
                indent=2,
            )
        )
    except KeyboardInterrupt:
        return 130
    except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
        print(f"City scenario failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
