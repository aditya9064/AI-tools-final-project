"""Smooth geometric teaching reference only; CNN evaluation never calls this controller."""

import math

import numpy as np

from neurodrive.simulator.route_guidance import local_route_points


def pursuit_label(points, wheelbase=2.46894, max_steering_degrees=40.0):
    x, y = np.asarray(points).reshape(5, 2)[1]
    angle = math.atan2(2 * wheelbase * float(y), max(float(x * x + y * y), 1e-3))
    return float(np.clip(angle / math.radians(max_steering_degrees), -1, 1))


class PursuitTeacher:
    def __init__(self, env, target_speed, cautious=False):
        self.env = env
        self.target_speed = target_speed
        self.cruise_speed = target_speed
        self.cautious = cautious
        self.lane_index = int(env.agent.lane_index[-1])

    def act(self):
        vehicle = self.env.agent
        points = local_route_points(vehicle, self.lane_index)
        if self.cautious:
            # Training reference only: teach a slow approach before visible planned turns.
            in_turn = abs(float(points.reshape(5, 2)[1, 1])) > 0.15
            self.target_speed = self.cruise_speed if in_turn else min(self.cruise_speed, 10.0)
        steering = pursuit_label(
            points, vehicle.FRONT_WHEELBASE + vehicle.REAR_WHEELBASE, vehicle.max_steering
        )
        acceleration = float(np.clip(0.2 * (self.target_speed - vehicle.speed_km_h), -1, 1))
        return [steering, acceleration]

    def destroy(self):
        pass
