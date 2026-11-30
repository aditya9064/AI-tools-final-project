"""Bounded, scripted control demonstration, NOT learned autonomous driving."""

from __future__ import annotations

import json
import math
import queue
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from neurodrive.simulator.client import SimulatorError, load_carla

if TYPE_CHECKING:
    import carla


@dataclass(frozen=True)
class DemoConfig:
    fixed_delta_seconds: float = 0.1
    width: int = 160
    height: int = 90
    fov: float = 90.0
    vehicle_blueprint: str = "vehicle.tesla.model3"
    spawn_index: int = 0
    steps: int = 20
    throttle: float = 0.2
    steer: float = 0.0
    sensor_timeout: float = 10.0

    def __post_init__(self) -> None:
        for name in ("width", "height", "spawn_index", "steps"):
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} must be an integer.")
        if self.width <= 0 or self.height <= 0 or self.spawn_index < 0 or self.steps <= 0:
            raise ValueError("Dimensions/steps must be positive; spawn_index must be nonnegative.")
        bounds = {
            "fixed_delta_seconds": (0.001, 0.1),
            "fov": (1.0, 179.0),
            "throttle": (0.0, 1.0),
            "steer": (-1.0, 1.0),
        }
        for name, (low, high) in bounds.items():
            value = getattr(self, name)
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be finite and within [{low}, {high}].")
        if not math.isfinite(self.sensor_timeout) or self.sensor_timeout <= 0:
            raise ValueError("sensor_timeout must be finite and positive.")
        if not self.vehicle_blueprint.startswith("vehicle."):
            raise ValueError("vehicle_blueprint must identify a vehicle.")

    @classmethod
    def from_json(cls, path: Path) -> DemoConfig:
        """Reject unknown fields and malformed configuration before connecting."""
        values = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Demo configuration must be a JSON object.")
        try:
            return cls(**values)
        except TypeError as exc:
            raise ValueError(f"Invalid demo configuration: {exc}") from exc


def wait_for_frame(images: queue.Queue[carla.Image], frame: int, timeout: float) -> carla.Image:
    """Discard stale callbacks, but never silently accept a mismatched future frame."""
    deadline = time.monotonic() + timeout
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SimulatorError(f"Timed out waiting for camera frame {frame}.")
        try:
            image = images.get(timeout=remaining)
        except queue.Empty as exc:
            raise SimulatorError(f"Timed out waiting for camera frame {frame}.") from exc
        if image.frame == frame:
            return image
        if image.frame > frame:
            raise SimulatorError(
                f"Expected camera frame {frame}, received future frame {image.frame}. "
                "Another client may be ticking the server."
            )


def destroy_actor(actor: carla.Actor) -> None:
    if not actor.destroy():
        raise SimulatorError(f"Failed to destroy demo actor {actor.id}.")


def run_demo(
    world: carla.World,
    config: DemoConfig,
    output: Path,
    *,
    exclusive_server: bool,
) -> dict[str, object]:
    """Capture exact frame IDs and controls while restoring settings on all exit paths."""
    if not exclusive_server:
        raise SimulatorError(
            "The demo changes global world settings. Use --exclusive-server only on "
            "a dedicated server with no other ticking clients or Traffic Manager."
        )
    original = world.get_settings()
    if original.synchronous_mode:
        raise SimulatorError("World is already synchronous; refusing to take over another session.")
    if original.no_rendering_mode:
        raise SimulatorError(
            "RGB cameras require rendering. Restart CARLA without no-rendering mode."
        )
    output.mkdir(parents=True, exist_ok=False)
    api = load_carla()
    images: queue.Queue[carla.Image] = queue.Queue()
    recorded = 0

    with ExitStack() as cleanup:
        cleanup.callback(world.apply_settings, original)
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = config.fixed_delta_seconds
        settings.substepping = True
        settings.max_substep_delta_time = 0.01
        settings.max_substeps = 10
        world.apply_settings(settings)

        blueprints = world.get_blueprint_library()
        spawns = world.get_map().get_spawn_points()
        if config.spawn_index >= len(spawns):
            raise SimulatorError(
                f"spawn_index {config.spawn_index} unavailable; map has {len(spawns)} spawn points."
            )
        vehicle = world.try_spawn_actor(
            blueprints.find(config.vehicle_blueprint), spawns[config.spawn_index]
        )
        if vehicle is None:
            raise SimulatorError("Vehicle spawn point is occupied; choose a different spawn_index.")
        cleanup.callback(destroy_actor, vehicle)
        cleanup.callback(vehicle.apply_control, api.VehicleControl(brake=1.0))

        camera_bp = blueprints.find("sensor.camera.rgb")
        for name, value in {
            "image_size_x": config.width,
            "image_size_y": config.height,
            "fov": config.fov,
            "sensor_tick": 0.0,
        }.items():
            camera_bp.set_attribute(name, str(value))
        camera = world.spawn_actor(
            camera_bp,
            api.Transform(api.Location(x=1.5, z=2.4)),
            attach_to=vehicle,
        )
        cleanup.callback(destroy_actor, camera)
        cleanup.callback(camera.stop)
        camera.listen(images.put)

        metadata = {
            "mode": "scripted_control_smoke_test_not_training_data",
            "map": world.get_map().name,
            "weather": str(world.get_weather()),
            "config": asdict(config),
            "camera_mount": {"x": 1.5, "y": 0.0, "z": 2.4},
            "vehicle_id": vehicle.id,
            "control_timing": "applied before tick; image/state captured after that tick",
            "phases": "5 brake warmup frames, configured drive steps, 5 brake frames",
        }
        (output / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )
        with (output / "frames.jsonl").open("x", encoding="utf-8") as records:
            for step in range(config.steps + 10):
                driving = 5 <= step < config.steps + 5
                control = api.VehicleControl(
                    throttle=config.throttle if driving else 0.0,
                    steer=config.steer if driving else 0.0,
                    brake=0.0 if driving else 1.0,
                )
                vehicle.apply_control(control)
                frame = world.tick(config.sensor_timeout)
                image = wait_for_frame(images, frame, config.sensor_timeout)
                snapshot = world.get_snapshot()
                if snapshot.frame != frame:
                    raise SimulatorError(
                        "World advanced unexpectedly; ensure exclusive server use."
                    )
                if image.width != config.width or image.height != config.height:
                    raise SimulatorError("Camera image dimensions do not match configuration.")
                if len(image.raw_data) != config.width * config.height * 4:
                    raise SimulatorError("Camera returned an invalid BGRA buffer length.")
                if not math.isclose(
                    image.timestamp, snapshot.timestamp.elapsed_seconds, abs_tol=1e-5
                ):
                    raise SimulatorError("Camera and world timestamps do not match.")
                relative_image = f"{frame:08d}.png"
                image.save_to_disk(str(output / relative_image))
                if not (output / relative_image).is_file():
                    raise SimulatorError(f"Camera image was not saved: {relative_image}.")
                velocity = vehicle.get_velocity()
                transform = vehicle.get_transform()
                record = {
                    "frame": frame,
                    "timestamp": image.timestamp,
                    "image": relative_image,
                    "phase": "drive" if driving else "brake",
                    "throttle": control.throttle,
                    "steer": control.steer,
                    "brake": control.brake,
                    "speed_kmh": 3.6 * math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2),
                    "location": {
                        axis: getattr(transform.location, axis) for axis in ("x", "y", "z")
                    },
                    "rotation": {
                        axis: getattr(transform.rotation, axis) for axis in ("pitch", "yaw", "roll")
                    },
                }
                records.write(json.dumps(record, allow_nan=False) + "\n")
                records.flush()
                recorded += 1

    summary = {"status": "completed", "frames": recorded, "output": str(output.resolve())}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
