import pytest

from neurodrive.data.city_recovery import preferred_training_speed, recovery_enabled


def test_cautious_preference_changes_only_training_turn_reference():
    assert preferred_training_speed(18, "forward", 10) == 18
    assert preferred_training_speed(18, "left", 10) == 10
    assert preferred_training_speed(6, "right", 10) == 6
    assert preferred_training_speed(18, "left") == 18
    with pytest.raises(ValueError):
        preferred_training_speed(18, "left", 0)


def test_recovery_can_start_after_a_recorded_learner_prefix():
    assert not recovery_enabled(849, 850)
    assert recovery_enabled(850, 850)
    assert recovery_enabled(0)
    with pytest.raises(ValueError):
        recovery_enabled(0, -1)
