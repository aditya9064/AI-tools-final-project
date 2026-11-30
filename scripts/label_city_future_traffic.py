"""Relabel existing city observations with privileged recorded NPC futures for training only."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np

from neurodrive.data.future_traffic_teacher import RoutePolyline, future_speed_label
from neurodrive.models.train_city import verify_holdout
from neurodrive.simulator.city_scene import CityConfig, city_environment


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalize(value):
    return json.loads(
        json.dumps(value, default=lambda x: x.item() if isinstance(x, np.generic) else x.tolist())
    )


def build_geometry(manifest, destination):
    from metadrive import MetaDriveEnv

    config = CityConfig(**manifest["config"])
    settings = city_environment(config)
    settings.update(use_render=False, image_observation=False, sensors={}, traffic_density=0.0)
    env = MetaDriveEnv(settings)
    try:
        env.reset(seed=config.seed)
        blocks = normalize(env.current_map.get_meta_data()["block_sequence"])
        if blocks != manifest["blocks"]:
            raise ValueError("Headless geometry does not match the recorded source")
        assert list(env.agent.lane_index) == manifest["spawn_lane_index"]
        assert env.episode_step == 0 and env.engine.mode == "none"
        points, headings = [], []
        roads = list(
            zip(
                env.agent.navigation.checkpoints[:-1],
                env.agent.navigation.checkpoints[1:],
                strict=True,
            )
        )
        lane_index = manifest["planned_lane_index"]
        for start, end in roads:
            lanes = env.current_map.road_network.graph[start][end]
            lane = lanes[min(lane_index, len(lanes) - 1)]
            for longitude in np.linspace(0, lane.length, int(np.ceil(lane.length / 0.25)) + 1):
                point = np.asarray(lane.position(longitude, 0), dtype=float)
                if points and np.linalg.norm(point - points[-1]) < 1e-7:
                    continue
                points.append(point)
                headings.append(lane.heading_theta_at(longitude))
        route = RoutePolyline(points, headings)
        if route.lengths.max() > 0.3:
            raise ValueError("Disconnected selected-lane centerline")
        np.savez_compressed(destination, points=route.points, headings=route.headings)
        destination.with_suffix(".json").write_text(
            json.dumps(
                {
                    "map": config.map,
                    "seed": config.seed,
                    "lane_index": lane_index,
                    "recorded_blocks_match": True,
                    "headless_episode_steps": 0,
                    "route_length_m": float(route.arc[-1]),
                    "geometry_sha256": sha(destination),
                },
                indent=2,
            )
            + "\n"
        )
        return route
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--future-braking", action="store_true")
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(Path("data/city-learning").resolve()):
        raise ValueError("Relabeled data must stay in the separate city-learning tree")
    sources = sorted(p for p in args.source.iterdir() if p.is_dir())
    manifests = [{"episode": str(p), "manifest": read(p / "episode.json")} for p in sources]
    verify_holdout(manifests, read(args.plan))
    args.output.mkdir(parents=True, exist_ok=False)
    geometry = args.output / "geometry"
    geometry.mkdir()
    cache, results = {}, []
    added_sources = [
        Path(__file__),
        Path("src/neurodrive/data/future_traffic_teacher.py"),
        Path("src/neurodrive/data/city_speed_dynamics.py"),
        Path("src/neurodrive/simulator/city_scene.py"),
    ]
    started = time.monotonic()
    for source in sources:
        original = read(source / "episode.json")
        if original["status"] != "complete" or original.get("camera_views") != [
            "front",
            "left",
            "right",
        ]:
            raise ValueError("Require a finalized synchronized three-camera source")
        if sha(source / "frames.npz") != original["data_sha256"]:
            raise ValueError("Source image archive changed")
        rows = [json.loads(line) for line in (source / "samples.jsonl").read_text().splitlines()]
        if len(rows) != original["frames"] or [r["observation_step"] for r in rows] != list(
            range(len(rows))
        ):
            raise ValueError("Source timing is not a complete 0.1s episode sequence")
        key = (
            original["config"]["map"],
            original["config"]["seed"],
            original["planned_lane_index"],
            original["config"]["lane_num"],
            original["config"]["lane_width"],
        )
        if key not in cache:
            print("HEADLESS GEOMETRY", key, flush=True)
            cache[key] = build_geometry(original, geometry / ("-".join(map(str, key)) + ".npz"))
        output = args.output / source.name
        output.mkdir()
        (output / "frames.npz").symlink_to((source / "frames.npz").resolve())
        shutil.copyfile(source / "episode.json", output / "recorded-source-manifest.json")
        archived = output / "source"
        archived.mkdir()
        hashes = dict(original["source_sha256"])
        for name, expected in hashes.items():
            source_copy = source / "source" / Path(name).name
            if sha(source_copy) != expected:
                raise ValueError("Source collection snapshot changed")
            shutil.copyfile(source_copy, archived / Path(name).name)
        for path in added_sources:
            if str(path) in hashes and hashes[str(path)] != sha(path):
                raise ValueError("Geometry source version differs from recorded source")
            hashes[str(path)] = sha(path)
            shutil.copyfile(path, archived / path.name)
        changed, stops = 0, 0
        with (output / "samples.jsonl").open("x") as log:
            for index, row in enumerate(rows):
                revised = dict(row)
                if index + 40 < len(rows):
                    target, evidence = future_speed_label(
                        cache[key], rows, index, args.future_braking
                    )
                    previous = row.get("target_speed_label_kmh")
                    changed += int(previous is not None and abs(previous - target) > 0.01)
                    revised.update(
                        original_expert_action=row["expert_action"],
                        original_expert_raw=row["expert_raw"],
                        original_target_speed_label_kmh=previous,
                        target_speed_label_kmh=target,
                        expert_action=[
                            row["expert_action"][0],
                            float(np.clip(0.2 * (target - row["speed_kmh"]), -1, 1)),
                        ],
                        training_only_recorded_future_label=evidence,
                    )
                    revised["expert_raw"] = revised["expert_action"].copy()
                else:
                    revised["terminal_label_fallback"] = (
                        "Original source target; four-second future unavailable"
                    )
                stops += int(revised.get("target_speed_label_kmh") == 0)
                log.write(json.dumps(revised, allow_nan=False) + "\n")
        manifest = dict(original)
        manifest.update(
            task="Offline counterfactual traffic-speed labels over unchanged recorded observations",
            training_mode="offline_future_traffic_labels",
            teacher=(
                "Recorded future NPC footprints, training only; "
                "hypothetical controls were not executed"
            ),
            recorded_behavior_outcome=original["outcome"],
            outcome_describes="Original complete recorded behavior; new labels were not executed",
            source_episode=str(source.resolve().relative_to(Path.cwd())),
            source_samples_sha256=sha(source / "samples.jsonl"),
            source_data_sha256=original["data_sha256"],
            samples_sha256=sha(output / "samples.jsonl"),
            future_braking_contingencies=args.future_braking,
            label_timing="pre_action_observation_to_training_only_future_traffic_label",
            calibrated_training_ego_dynamics=True,
            future_labeled_frames=max(0, len(rows) - 40),
            terminal_source_label_frames=min(40, len(rows)),
            labels_changed=changed,
            stopped_target_frames=stops,
            source_sha256=hashes,
            required_training_control_mode="target-speed",
            npz_action_semantics=(
                "Original source labels; use explicit relabeled desired-speed targets"
            ),
            limitations=(
                "NPC futures are fixed to the recorded behavior, not guaranteed under hypothetical "
                "ego controls. Only labels use future information; model inputs remain past-only."
            ),
        )
        (output / "episode.json").write_text(json.dumps(manifest, indent=2) + "\n")
        results.append(
            {
                "episode": str(output),
                "source_episode": str(source),
                "frames": len(rows),
                "future_labels": manifest["future_labeled_frames"],
                "changed_labels": changed,
                "stop_labels": stops,
            }
        )
        (args.output / "labeling.json").write_text(
            json.dumps(
                {
                    "episodes": results,
                    "seconds": time.monotonic() - started,
                    "CNN_runtime_changed": False,
                    "reserved_final_opened": False,
                },
                indent=2,
            )
            + "\n"
        )
        print(
            "RELABELLED",
            source.name,
            changed,
            "changed of",
            manifest["future_labeled_frames"],
            flush=True,
        )


if __name__ == "__main__":
    main()
