"""Optional training delay visits mistaken stops without delaying needed braking."""

from neurodrive.data.city_recovery import recovery_action, recovery_decision


def test_speed_only_assistance_keeps_cnn_steering_during_and_between_interventions():
    expert, learner = [0.7, -1.0], [-0.2, 0.6]
    assert recovery_action(expert, learner, True, True) == [-0.2, -1.0]
    assert recovery_action(expert, learner, False, True) == learner
    assert recovery_action(expert, learner, True) == expert
    assert expert == [0.7, -1.0] and learner == [-0.2, 0.6]


def test_delayed_resume_collects_a_stationary_history_before_expert_rescue():
    streak = 0
    for _ in range(25):
        recover, streak = recovery_decision(False, -1.0, True, 25, streak, False)
        assert not recover
    assert recovery_decision(False, -1.0, True, 25, streak, False) == (True, 26)
    assert recovery_decision(False, -1.0, True, 25, streak, True) == (False, 0)


def test_needed_braking_and_geometry_recovery_are_never_delayed():
    assert recovery_decision(False, 1.0, True, 25, 20, False) == (True, 0)
    assert recovery_decision(True, -1.0, True, 25, 20, False) == (True, 0)
    assert recovery_decision(False, 1.0, True, 25, 20, True) == (True, 0)


def test_default_training_recovery_keeps_its_previous_behavior():
    assert recovery_decision(False, -1.0, True, 0, 0, False) == (True, 0)
    assert recovery_decision(False, -1.0, False, 0, 0, False) == (False, 0)
    assert recovery_decision(False, 0.0, True, 25, 24, False) == (False, 0)
