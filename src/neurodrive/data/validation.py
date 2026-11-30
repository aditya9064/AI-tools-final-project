"""Reject malformed recordings and summarize a single expert episode."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import statistics
from pathlib import Path

from PIL import Image


def number(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return float(value)


def integer(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return value


def validate_sample(row: dict[str, object], *, index: int, manifest: dict[str, object]) -> None:
    for field in ("episode_id", "route_id"):
        if row.get(field) != manifest[field]:
            raise ValueError(f"Sample {index}: inconsistent {field}.")
    expected_step = integer(manifest["first_observation_step"], "first_observation_step") + index
    if type(row.get("observation_step")) is not int or row["observation_step"] != expected_step:
        raise ValueError(f"Sample {index}: missing, duplicate or reordered observation step.")
    if type(row.get("next_step")) is not int or row["next_step"] != expected_step + 1:
        raise ValueError(f"Sample {index}: action must advance exactly one decision step.")
    if row.get("image") != f"images/{index:06d}.png":
        raise ValueError(f"Sample {index}: unexpected image path.")
    expected_time = expected_step * number(manifest["decision_dt_s"], "decision_dt_s")
    if not math.isclose(
        number(row.get("sim_time_s"), "sim_time_s"), expected_time, rel_tol=0, abs_tol=1e-8
    ):
        raise ValueError(f"Sample {index}: incorrect simulation-relative timestamp.")
    for field in ("steer", "throttle_brake", "applied_steer", "applied_throttle_brake"):
        if not -1 <= number(row.get(field), field) <= 1:
            raise ValueError(f"Sample {index}: {field} outside [-1, 1].")
    for selected, applied in (
        ("steer", "applied_steer"),
        ("throttle_brake", "applied_throttle_brake"),
    ):
        if not math.isclose(
            number(row[selected], selected), number(row[applied], applied), abs_tol=1e-6
        ):
            raise ValueError(f"Sample {index}: selected action differs from applied action.")
    for field in ("expert_raw_steer", "expert_raw_throttle_brake", "heading_rad"):
        number(row.get(field), field)
    for raw, selected in (
        ("expert_raw_steer", "steer"),
        ("expert_raw_throttle_brake", "throttle_brake"),
    ):
        expected = max(-1.0, min(1.0, number(row[raw], raw)))
        if not math.isclose(number(row[selected], selected), expected, abs_tol=1e-6):
            raise ValueError(
                f"Sample {index}: selected action does not match clipped expert action."
            )
    if number(row.get("speed_kmh"), "speed_kmh") < 0:
        raise ValueError(f"Sample {index}: negative speed.")
    position = row.get("position")
    if not isinstance(position, list) or len(position) != 2:
        raise ValueError(f"Sample {index}: position must be a two-element list.")
    for coordinate in position:
        number(coordinate, "position")
    command = row.get("navigation_command")
    if not isinstance(command, str) or command not in {"forward", "left", "right"}:
        raise ValueError(f"Sample {index}: invalid navigation instruction.")
    if not 0 <= number(row.get("next_route_completion"), "next_route_completion") <= 1:
        raise ValueError(f"Sample {index}: route completion outside [0, 1].")
    for field in (
        "next_terminated",
        "next_truncated",
        "next_crash",
        "next_out_of_road",
        "next_arrived",
    ):
        if type(row.get(field)) is not bool:
            raise ValueError(f"Sample {index}: {field} must be a boolean.")
    checksum = row.get("image_sha256")
    if (
        not isinstance(checksum, str)
        or len(checksum) != 64
        or any(character not in "0123456789abcdef" for character in checksum)
    ):
        raise ValueError(f"Sample {index}: invalid image checksum.")


def validate_episode(episode: Path) -> dict[str, object]:
    manifest = json.loads((episode / "episode.json").read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("schema_version")) is not int
        or manifest["schema_version"] != 1
    ):
        raise ValueError("Unknown or missing episode schema.")
    if manifest.get("status") != "complete":
        raise ValueError("Episode capture is incomplete or failed.")
    if manifest.get("mode") != "expert_behavioral_cloning":
        raise ValueError("This is not an expert behavioral-cloning recording.")
    if manifest.get("color_space") != "RGB" or manifest.get("camera_native_color_space") != "BGR":
        raise ValueError("Recording must declare verified CPU BGR-to-RGB conversion.")
    for field in ("episode_id", "route_id"):
        if not isinstance(manifest.get(field), str) or not manifest[field]:
            raise ValueError(f"Missing {field}.")
    first_step = integer(manifest.get("first_observation_step"), "first_observation_step")
    frames = integer(manifest.get("frames"), "frames")
    width = integer(manifest.get("width"), "width")
    height = integer(manifest.get("height"), "height")
    if frames <= 0 or width <= 0 or height <= 0:
        raise ValueError("Episode frames and image dimensions must be positive.")
    if number(manifest.get("decision_dt_s"), "decision_dt_s") <= 0:
        raise ValueError("Decision timestep must be positive.")
    if manifest.get("visual_navigation_overlays") is not False:
        raise ValueError("Visual navigation overlays must be disabled.")
    if manifest.get("label_timing") != "observation_before_selected_action":
        raise ValueError("Incorrect observation/action timing declaration.")
    outcome = manifest.get("outcome")
    if not isinstance(outcome, str) or outcome not in {
        "arrived",
        "frame_limit",
        "crash",
        "out_of_road",
        "timeout",
    }:
        raise ValueError("Unknown episode outcome.")
    rows = []
    hashes = []
    with (episode / "samples.jsonl").open(encoding="utf-8") as samples:
        for index, line in enumerate(samples):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Sample {index} must be a JSON object.")
            validate_sample(row, index=index, manifest=manifest)
            if rows and (rows[-1]["next_terminated"] or rows[-1]["next_truncated"]):
                raise ValueError("A recording continues after episode termination.")
            image_path = episode / f"images/{index:06d}.png"
            actual_hash = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if actual_hash != row["image_sha256"]:
                raise ValueError(f"Sample {index}: image checksum mismatch.")
            with Image.open(image_path) as image:
                image.load()
                if image.mode != "RGB" or image.size != (width, height):
                    raise ValueError(f"Sample {index}: image format or dimensions mismatch.")
                if all(low == high for low, high in image.getextrema()):
                    raise ValueError(f"Sample {index}: image is spatially constant.")
            rows.append(row)
            hashes.append(actual_hash)
    if len(rows) != frames:
        raise ValueError("Manifest frame count does not match samples.")
    if len(list((episode / "images").glob("*.png"))) != len(rows):
        raise ValueError("Image count does not match samples.")
    if len(set(hashes)) < 2:
        raise ValueError("Camera images never changed; recording is not useful.")
    last = rows[-1]
    outcome = manifest["outcome"]
    flags = {
        "arrived": "next_arrived",
        "crash": "next_crash",
        "out_of_road": "next_out_of_road",
        "timeout": "next_truncated",
    }
    if outcome == "frame_limit":
        if last["next_terminated"] or last["next_truncated"]:
            raise ValueError("Frame-limited recording unexpectedly terminated.")
    elif not last[flags[outcome]] or not (last["next_terminated"] or last["next_truncated"]):
        raise ValueError("Episode outcome does not match final transition.")
    steering = [number(row["steer"], "steer") for row in rows]
    speeds = [number(row["speed_kmh"], "speed_kmh") for row in rows]
    commands = {
        name: sum(row["navigation_command"] == name for row in rows)
        for name in ("forward", "left", "right")
    }
    return {
        "status": "valid",
        "episode_id": manifest["episode_id"],
        "route_id": manifest["route_id"],
        "frames": len(rows),
        "outcome": manifest["outcome"],
        "decision_dt_s": manifest["decision_dt_s"],
        "first_observation_step": first_step,
        "steering_min": min(steering),
        "steering_max": max(steering),
        "steering_mean": statistics.mean(steering),
        "steering_std": statistics.pstdev(steering),
        "near_straight_frames_abs_steer_lt_0_05": sum(abs(value) < 0.05 for value in steering),
        "turning_frames_abs_steer_ge_0_05": sum(abs(value) >= 0.05 for value in steering),
        "negative_steering_frames_le_minus_0_05": sum(value <= -0.05 for value in steering),
        "positive_steering_frames_ge_0_05": sum(value >= 0.05 for value in steering),
        "mean_speed_kmh": statistics.mean(speeds),
        "crash_transitions": sum(row["next_crash"] for row in rows),
        "off_road_transitions": sum(row["next_out_of_road"] for row in rows),
        "observed_path_distance_m": sum(
            math.dist(
                [number(value, "position") for value in previous["position"]],
                [number(value, "position") for value in current["position"]],
            )
            for previous, current in zip(rows, rows[1:], strict=False)
        ),
        "navigation_commands": commands,
        "clipped_action_frames": sum(
            abs(number(row["expert_raw_steer"], "expert_raw_steer")) > 1
            or abs(number(row["expert_raw_throttle_brake"], "expert_raw_throttle_brake")) > 1
            for row in rows
        ),
        "unique_images": len(set(hashes)),
        "final_route_completion": rows[-1]["next_route_completion"],
        "failed_expert_episode": manifest["outcome"] in {"crash", "out_of_road", "timeout"},
        "limitations": "Structural/timing checks are not proof of sufficient training coverage.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--report", type=Path, help="New JSON report file; never overwritten.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report = validate_episode(args.episode)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as file:
                file.write(text)
        print(text, end="")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        logging.error("Dataset validation failed: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
