"""Training forecasts match recorded transitions without changing the simulator."""

import pytest

from neurodrive.data.city_speed_dynamics import forecast_speed_step


def test_training_forecast_matches_recorded_market_braking_transition():
    # Recorded decision 952: 15.55 km/h, target14, next13.14. The legacy
    # symmetric acceleration model substantially underestimated this brake.
    speed, distance = forecast_speed_step(15.55 / 3.6, 14.0)
    assert speed * 3.6 == pytest.approx(13.14, abs=0.1)
    assert 0.35 < distance < 0.45


def test_training_forecast_matches_recorded_acceleration_and_cannot_reverse():
    # Same recorded episode, decision951: 14.91 -> 15.55 km/h, target18.
    speed, _ = forecast_speed_step(14.91 / 3.6, 18.0)
    assert speed * 3.6 == pytest.approx(15.55, abs=0.05)
    speed, distance = forecast_speed_step(0.3, 0.0, 1.0)
    assert speed == 0
    assert 0 <= distance < 0.1
    assert forecast_speed_step(0.0, 0.0, 4.0) == (0.0, 0.0)
