"""Opt-in mounted side-front RGB cameras; no traffic-state observations."""

import math

import numpy as np

from neurodrive.data.preprocessing import metadrive_camera_to_rgb

SIDE_CAMERAS = {"left": ("city_left_camera", 60.0), "right": ("city_right_camera", -60.0)}


def mount_side_cameras(env):
    front = env.engine.get_sensor("rgb_camera").cam
    parent = front.getParent()
    position = front.getPos()
    hpr = front.getHpr()
    front_vector = np.asarray(front.getQuat(env.engine.render).getForward())[:2]
    front_vector /= np.linalg.norm(front_vector)
    vehicle_heading = np.asarray(env.agent.heading, dtype=float)
    calibration = {"front_alignment": float(front_vector @ vehicle_heading), "views": {}}
    for name, (sensor_id, yaw) in SIDE_CAMERAS.items():
        sensor = env.engine.get_sensor(sensor_id)
        sensor.track(parent, position, (hpr[0] + yaw, hpr[1], hpr[2]))
        sensor.cam.node().getLens().setFov(90.0)
        vector = np.asarray(sensor.cam.getQuat(env.engine.render).getForward())[:2]
        vector /= np.linalg.norm(vector)
        left = np.array([-front_vector[1], front_vector[0]])
        bearing = math.degrees(math.atan2(vector @ left, vector @ front_vector))
        if abs(bearing - yaw) > 1:
            raise RuntimeError(f"Side camera {name} has incorrect bearing {bearing}")
        calibration["views"][name] = {
            "bearing_degrees_from_front": bearing,
            "field_of_view_degrees": list(sensor.cam.node().getLens().getFov()),
            "buffer_size": [160, 90],
            "parent_is_front_camera_parent": True,
        }
    return calibration


def capture_side_views(env):
    position = np.asarray(env.agent.position).copy()
    step = env.episode_step
    views = {}
    for name, (sensor_id, _) in SIDE_CAMERAS.items():
        pixels = env.engine.get_sensor(sensor_id).perceive(to_float=False)
        if pixels.shape != (90, 160, 3) or pixels.dtype != np.uint8 or pixels.max() == pixels.min():
            raise RuntimeError(f"Invalid mounted {name} camera image")
        views[name] = metadrive_camera_to_rgb(pixels)
    if env.episode_step != step or not np.array_equal(position, np.asarray(env.agent.position)):
        raise RuntimeError("Side-camera capture advanced simulation state")
    return views
