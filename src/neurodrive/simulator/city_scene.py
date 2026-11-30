"""Opt-in fictional streetscape; visual buildings are conservatively outside every lane."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CityConfig:
    name: str = "Meridian Quarter"
    map: str = "XST"
    seed: int = 30
    max_steps: int = 1200
    target_speed_kmh: float = 18.0
    lane_num: int = 2
    lane_width: float = 3.5
    traffic_density: float = 0.0
    traffic_mode: str = "trigger"
    building_spacing_m: float = 22.0
    building_clearance_m: float = 6.0
    max_buildings: int = 100
    video_stride: int = 2
    video_fps: int = 10
    ensure_clear_spawn: bool = False

    def __post_init__(self):
        if type(self.ensure_clear_spawn) is not bool:
            raise ValueError("ensure_clear_spawn must be boolean")
        if not self.map or set(self.map) - set("SCXT") or not set(self.map) & set("XT"):
            raise ValueError("City maps require X/T intersections and support only S/C/X/T.")
        for key in ("seed", "max_steps", "lane_num", "max_buildings", "video_stride", "video_fps"):
            value = getattr(self, key)
            if type(value) is not int or value < (0 if key == "seed" else 1):
                raise ValueError(f"Invalid {key}.")
        for key in ("target_speed_kmh", "lane_width", "building_spacing_m", "building_clearance_m"):
            value = getattr(self, key)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid {key}.")
        if not 0 <= self.traffic_density <= 0.1 or self.target_speed_kmh > 25:
            raise ValueError("City tier is limited to light traffic and low speed.")
        if self.traffic_mode not in {"trigger", "respawn"}:
            raise ValueError("Unsupported city traffic mode.")
        if self.building_clearance_m < 4:
            raise ValueError("Keep at least 4m conservative clearance beyond all lane surfaces.")


def city_environment(config, side_cameras=False):
    from neurodrive.data.collector import CollectionConfig, environment_config

    # The original S/C-only collector remains unchanged. Override only this city's environment.
    base = environment_config(
        CollectionConfig(
            map="S",
            seed=config.seed,
            frames=config.max_steps,
            width=640,
            height=360,
            warmup_steps=0,
        )
    )
    base.update(
        # Explicit map_config requires the default easy-map sentinel in the pinned parser.
        map=3,
        traffic_density=config.traffic_density,
        traffic_mode=config.traffic_mode,
        # Zero scale triggers a singular terrain transform in the pinned Panda3D build.
        height_scale=0.1,
        show_sidewalk=True,
        show_crosswalk=True,
        random_lane_num=False,
        random_lane_width=False,
        map_config={
            "type": "block_sequence",
            "config": config.map,
            "lane_num": config.lane_num,
            "lane_width": config.lane_width,
            "exit_length": 50,
        },
    )
    if side_cameras:
        from metadrive.component.sensors.rgb_camera import RGBCamera

        base["sensors"].update(
            city_left_camera=(RGBCamera, 160, 90), city_right_camera=(RGBCamera, 160, 90)
        )
    return base


def lane_geometry(road_network):
    polylines, half_width = [], 0.0
    for destinations in road_network.graph.values():
        for lanes in destinations.values():
            for lane in lanes:
                points = np.asarray(lane.get_polyline(interval=1.0), dtype=float)
                polylines.append(points)
                half_width = max(half_width, lane.width_at(lane.length / 2) / 2)
    if not polylines:
        raise ValueError("City road network contains no lane geometry.")
    return polylines, half_width


def plan_buildings(polylines, half_width, config):
    """Bounding circles + 1m sampling allowance guarantee lane clearance conservatively."""
    samples = np.concatenate(polylines)
    low, high = samples.min(axis=0) - 35, samples.max(axis=0) + 35
    rng = np.random.default_rng(config.seed + 7919)
    buildings = []
    for x in np.arange(low[0], high[0], config.building_spacing_m):
        for y in np.arange(low[1], high[1], config.building_spacing_m):
            center = np.array([x, y]) + rng.uniform(-2, 2, 2)
            width, depth = rng.uniform(9, 15, 2)
            radius = math.hypot(width, depth) / 2
            distance = float(np.linalg.norm(samples - center, axis=1).min())
            clearance = distance - half_width - radius - 1.0
            if clearance < config.building_clearance_m or distance > 50:
                continue
            if any(
                np.linalg.norm(center - np.array(b["center"])) < radius + b["radius"] + 2
                for b in buildings
            ):
                continue
            buildings.append(
                {
                    "center": center.tolist(),
                    "width": float(width),
                    "depth": float(depth),
                    "height": float(rng.choice([9, 12, 16, 21, 27])),
                    "radius": radius,
                    "conservative_lane_clearance_m": clearance,
                    "palette": int(rng.integers(0, 4)),
                }
            )
            if len(buildings) >= config.max_buildings:
                return buildings
    return buildings


def box_geometry():
    from panda3d.core import (
        Geom,
        GeomNode,
        GeomTriangles,
        GeomVertexData,
        GeomVertexFormat,
        GeomVertexWriter,
    )

    data = GeomVertexData("city-box", GeomVertexFormat.getV3n3t2(), Geom.UHStatic)
    vertex, normal, uv = [GeomVertexWriter(data, name) for name in ("vertex", "normal", "texcoord")]
    faces = [
        ((0, -1, 0), [(-0.5, -0.5, 0), (0.5, -0.5, 0), (0.5, -0.5, 1), (-0.5, -0.5, 1)]),
        ((1, 0, 0), [(0.5, -0.5, 0), (0.5, 0.5, 0), (0.5, 0.5, 1), (0.5, -0.5, 1)]),
        ((0, 1, 0), [(0.5, 0.5, 0), (-0.5, 0.5, 0), (-0.5, 0.5, 1), (0.5, 0.5, 1)]),
        ((-1, 0, 0), [(-0.5, 0.5, 0), (-0.5, -0.5, 0), (-0.5, -0.5, 1), (-0.5, 0.5, 1)]),
        ((0, 0, 1), [(-0.5, -0.5, 1), (0.5, -0.5, 1), (0.5, 0.5, 1), (-0.5, 0.5, 1)]),
    ]
    triangles = GeomTriangles(Geom.UHStatic)
    for i, (n, corners) in enumerate(faces):
        for point, tex in zip(corners, [(0, 0), (1, 0), (1, 1), (0, 1)], strict=True):
            vertex.addData3(*point)
            normal.addData3(*n)
            uv.addData2(*tex)
        triangles.addVertices(i * 4, i * 4 + 1, i * 4 + 2)
        triangles.addVertices(i * 4, i * 4 + 2, i * 4 + 3)
    geometry = Geom(data)
    geometry.addPrimitive(triangles)
    node = GeomNode("city-building")
    node.addGeom(geometry)
    return node


def facade_texture(palette):
    import io

    from panda3d.core import PNMImage, StringStream, Texture
    from PIL import Image, ImageDraw

    colors = [(184, 170, 147), (87, 112, 128), (164, 112, 91), (202, 199, 181)]
    image = Image.new("RGB", (128, 256), colors[palette])
    draw = ImageDraw.Draw(image)
    for floor in range(8):
        y = floor * 32
        draw.rectangle((0, y, 127, y + 2), fill=tuple(max(0, c - 24) for c in colors[palette]))
        for column in range(4):
            x = 8 + column * 30
            draw.rectangle((x, y + 8, x + 17, y + 26), fill=(41, 65, 80))
            draw.rectangle((x + 2, y + 10, x + 15, y + 14), fill=(128, 173, 188))
            draw.line((x + 8, y + 8, x + 8, y + 26), fill=(196, 192, 176), width=1)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    pnm = PNMImage()
    if not pnm.read(StringStream(buffer.getvalue())):
        raise RuntimeError("Could not create procedural facade texture.")
    texture = Texture(f"city-facade-{palette}")
    texture.load(pnm)
    return texture


def add_city(env, config):
    from panda3d.core import NodePath

    polylines, half_width = lane_geometry(env.current_map.road_network)
    buildings = plan_buildings(polylines, half_width, config)
    if len(buildings) < 12:
        raise RuntimeError("Insufficient clear building plots for a convincing city scene.")
    root = env.engine.worldNP.attachNewNode("neurodrive-city-streetscape")
    template = NodePath(box_geometry())
    textures = [facade_texture(i) for i in range(4)]
    for building in buildings:
        node = template.copyTo(root)
        node.setPos(*building["center"], 0.15)
        node.setScale(building["width"], building["depth"], building["height"])
        node.setTexture(textures[building["palette"]], 1)
        # Procedural meshes have no glTF/PBR material state; render their facade explicitly.
        node.setShaderOff(1)
        node.setLightOff(1)
        node.setColor(1, 1, 1, 1)
        node.setTwoSided(True)
    root.flattenStrong()
    return root, buildings, polylines
