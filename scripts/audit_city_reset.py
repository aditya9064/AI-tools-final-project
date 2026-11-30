"""Inspect reset contacts and first-step controls; never a CNN qualification result."""

import argparse
import fcntl
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurodrive.data.city_learning import make_environment
from neurodrive.data.collector import capture_image
from neurodrive.simulator.city_cameras import mount_side_cameras
from neurodrive.simulator.city_scene import CityConfig, add_city


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--traffic-seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    config = replace(
        CityConfig(**json.loads(a.config.read_text())),
        traffic_density=0.05,
        traffic_mode="respawn",
    )
    results = []
    with Path("results/city-learning/generalization-v1/renderer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for action in [[0.0, 0.0], [0.0, -1.0]]:
            env = make_environment(config, a.traffic_seed, side_cameras=True)
            try:
                env.reset(seed=config.seed)
                repair = None
                if config.ensure_clear_spawn:
                    from neurodrive.simulator.city_spawn import separate_initial_overlaps

                    repair = separate_initial_overlaps(env)
                mount_side_cameras(env)
                root, _, _ = add_city(env, config)
                capture_image(env, 640, 360)
                ego = env.agent
                vehicles = []
                for v in env.engine.traffic_manager.traffic_vehicles:
                    contacts = env.engine.physics_world.dynamic_world.contactTestPair(
                        ego.chassis.node(), v.chassis.node()
                    )
                    vehicles.append(
                        {
                            "position": np.asarray(v.position).tolist(),
                            "heading": float(v.heading_theta),
                            "length": v.LENGTH,
                            "width": v.WIDTH,
                            "bullet_contacts_with_ego_before_action": contacts.getNumContacts(),
                        }
                    )
                initial = {
                    "ego_position": np.asarray(ego.position).tolist(),
                    "ego_heading": float(ego.heading_theta),
                    "ego_length": ego.LENGTH,
                    "ego_width": ego.WIDTH,
                    "episode_step": env.episode_step,
                    "traffic": vehicles,
                }
                _, _, _, _, info = env.step(action)
                results.append(
                    {
                        "requested_first_action": action,
                        "initial_spawn_protocol": repair,
                        "initial": initial,
                        "first_step": {
                            k: info.get(k)
                            for k in [
                                "crash",
                                "crash_vehicle",
                                "out_of_road",
                                "acceleration",
                                "steering",
                            ]
                        },
                    }
                )
                root.removeNode()
            finally:
                env.close()
    report = {
        "scope": "Reset and first-step diagnostics only; no learned policy or route completion",
        "config": str(a.config),
        "traffic_seed": a.traffic_seed,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "results": results,
    }
    (a.output / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
