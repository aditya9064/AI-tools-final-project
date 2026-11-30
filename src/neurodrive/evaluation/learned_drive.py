"""Bounded camera-based steering evaluation with a fixed speed-only P controller."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from neurodrive.data.collector import (
    CollectionConfig,
    capture_image,
    environment_config,
    write_json,
)
from neurodrive.models.predict import Predictor
from neurodrive.simulator.metadrive_support import verify_installation


def speed_action(speed):
    if not math.isfinite(speed) or speed < 0:
        raise ValueError("Invalid measured speed.")
    return float(np.clip((20.0 - speed) * 0.15, -1, 1))


def run(directory, kind, road, seed, output, max_steps=1200):
    revision = verify_installation()
    from metadrive import MetaDriveEnv

    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=False)
    (output / "frames").mkdir()
    predictor = Predictor(directory, kind)
    report = {
        "status": "in_progress",
        "mode": "learned_steering_closed_loop",
        "model": kind,
        "map": road,
        "seed": seed,
        "source_revision": revision,
        "speed_policy": "clip(0.15 * (20 - speed_kmh), -1, 1), no lidar or expert",
        "model_inputs": "RGB, current speed, navigation command; LSTM also recent images",
        "max_steps": max_steps,
        "startup_history": "repeat first observation for LSTM",
        "fixed_criteria": "Arrival succeeds. Collision, off-road or timeout fails.",
        "camera_only_steering": True,
        "traffic_density": 0.0,
    }
    write_json(output / "report.json", report)
    started = time.perf_counter()
    try:
        with ExitStack() as cleanup:
            config = CollectionConfig(map=road, seed=seed, frames=max_steps, warmup_steps=0)
            env = MetaDriveEnv(environment_config(config))
            cleanup.callback(env.close)
            _, info = env.reset(seed=seed)
            route = {
                "blocks": env.current_map.get_meta_data()["block_sequence"],
                "spawn_lane_index": list(env.agent.lane_index),
                "checkpoints": list(env.agent.navigation.checkpoints),
            }
            report["route"] = route
            report["route_id"] = hashlib.sha256(
                json.dumps(route, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            progress = []
            outcome = "timeout"
            prediction_times = []
            with (output / "trajectory.jsonl").open("x") as trace:
                for step in range(max_steps):
                    pixels = capture_image(env, 160, 90)
                    speed = float(env.agent.speed_km_h)
                    before = time.perf_counter()
                    steer = predictor(pixels, speed, info["navigation_command"])
                    prediction_times.append(time.perf_counter() - before)
                    longitudinal = speed_action(speed)
                    if step % 4 == 0:
                        Image.fromarray(pixels).save(output / "frames" / f"{step:06d}.png")
                    _, _, terminated, truncated, info = env.step([steer, longitudinal])
                    if not np.allclose(
                        [info["steering"], info["acceleration"]],
                        [steer, longitudinal],
                        rtol=0,
                        atol=1e-6,
                    ):
                        raise RuntimeError("Simulator did not apply the selected model action.")
                    row = {
                        "step": step,
                        "steer": steer,
                        "speed_kmh": speed,
                        "throttle_brake": longitudinal,
                        "route_completion": float(info["route_completion"]),
                        "position": np.asarray(env.agent.position, dtype=float).tolist(),
                        "crash": bool(info["crash"]),
                        "off_road": bool(info["out_of_road"]),
                        "arrived": bool(info["arrive_dest"]),
                    }
                    trace.write(json.dumps(row, allow_nan=False) + "\n")
                    trace.flush()
                    progress.append(row)
                    if row["crash"] or row["off_road"] or row["arrived"] or terminated or truncated:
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
                        Image.fromarray(capture_image(env, 160, 90)).save(output / "final.png")
                        break
            report.update(
                status="complete",
                outcome=outcome,
                arrived=outcome == "arrived",
                steps=len(progress),
                simulation_seconds=len(progress) * 0.1,
                final_route_completion=progress[-1]["route_completion"],
                collision=any(r["crash"] for r in progress),
                off_road=any(r["off_road"] for r in progress),
                mean_speed_kmh=float(np.mean([r["speed_kmh"] for r in progress])),
                mean_inference_ms=float(np.mean(prediction_times) * 1000),
                elapsed_seconds=time.perf_counter() - started,
            )
        write_json(output / "report.json", report)
        return report
    except (Exception, KeyboardInterrupt) as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_json(output / "report.json", report)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("results/model-v1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--kind")
    parser.add_argument("--map", default="C")
    parser.add_argument("--seed", type=int, default=10)
    parser.add_argument("--dataset", type=Path)
    args = parser.parse_args()
    if args.dataset:
        payload = json.loads(args.dataset.read_text())
        selected = json.loads((args.models / "selection.json").read_text())["selected_model"]
        args.output.mkdir(parents=True, exist_ok=False)
        reports = []
        for episode in payload["episodes"]:
            if episode["split"] != "test":
                continue
            manifest = json.loads(
                (Path("data/raw") / episode["episode"] / "episode.json").read_text()
            )
            config = manifest["config"]
            for kind in ("always_straight", selected):
                output = args.output / f"{episode['episode']}-{kind}"
                command = [
                    sys.executable,
                    "-m",
                    "neurodrive.evaluation.learned_drive",
                    "--models",
                    str(args.models),
                    "--output",
                    str(output),
                    "--kind",
                    kind,
                    "--map",
                    config["map"],
                    "--seed",
                    str(config["seed"]),
                ]
                print("EVALUATING", output.name, flush=True)
                with (args.output / f"{output.name}.log").open("x") as log:
                    completed = subprocess.run(
                        command, stdout=log, stderr=subprocess.STDOUT, check=False
                    )
                report = json.loads((output / "report.json").read_text())
                if (
                    report.get("status") == "complete"
                    and report.get("route_id") != episode["route_id"]
                ):
                    raise RuntimeError("Evaluation route differs from the frozen test identity.")
                report["process_exit_code"] = completed.returncode
                reports.append(report)
                write_json(
                    args.output / "summary.json",
                    {
                        "runs": reports,
                        "selection": (
                            "validation only; fixed speed controller; no retuning after test"
                        ),
                        "limitations": (
                            "One run per model/route; deterministic empty-road scenarios."
                        ),
                    },
                )
                print(kind, report.get("outcome"), report.get("final_route_completion"), flush=True)
                if completed.returncode < 0:
                    raise RuntimeError("Graphics process crashed; inspect before continuing.")
    else:
        if not args.kind:
            parser.error("--kind or --dataset is required")
        print(json.dumps(run(args.models, args.kind, args.map, args.seed, args.output), indent=2))


if __name__ == "__main__":
    main()
