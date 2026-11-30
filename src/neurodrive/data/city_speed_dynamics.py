"""Measured longitudinal forecast for teaching only; never an evaluation controller."""

import numpy as np

# Fitted from training transitions only. The separate validation results and
# episode provenance are retained in longitudinal-forecast-calibration-v1.json.
POSITIVE_ACTION_GAIN = 2.8941164983665626
NEGATIVE_ACTION_GAIN = 22.0
MAXIMUM_DECELERATION = 14.5


def forecast_speed_step(speed_mps, target_kmh, dt=0.1):
    """Forecast the existing P tracker, including its asymmetric measured response."""
    if speed_mps < 0 or dt <= 0:
        raise ValueError("Invalid training speed forecast state")
    remaining = float(dt)
    speed = float(speed_mps)
    distance = 0.0
    while remaining > 1e-9:
        step = min(0.1, remaining)
        action = float(np.clip(0.2 * (target_kmh - speed * 3.6), -1, 1))
        acceleration = (
            POSITIVE_ACTION_GAIN * action
            if action >= 0
            else max(-MAXIMUM_DECELERATION, NEGATIVE_ACTION_GAIN * action)
        )
        next_speed = max(0.0, speed + acceleration * step)
        distance += (speed + next_speed) * step / 2
        speed = next_speed
        remaining -= step
    return speed, distance
