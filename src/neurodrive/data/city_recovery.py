"""Training-only learner-state coverage; never part of CNN evaluation."""


def preferred_training_speed(original, command, turn_speed=None):
    """Optional cautious turn preference for label generation, never a runtime cap."""
    if turn_speed is not None and not 0 < turn_speed <= 18:
        raise ValueError("Training turn preference must be in (0, 18] km/h")
    return (
        min(original, turn_speed) if turn_speed is not None and command != "forward" else original
    )


def recovery_enabled(step, start_step=0):
    if start_step < 0:
        raise ValueError("Training recovery start must be nonnegative")
    return step >= start_step


def recovery_action(expert, learner, intervened, longitudinal_only=False):
    """Optional training assistance leaves the CNN's steering active at every step."""
    if not intervened:
        return list(learner)
    return [learner[0], expert[1]] if longitudinal_only else list(expert)


def recovery_decision(
    geometry_error,
    longitudinal_difference,
    recover_stopped,
    stopped_delay,
    consecutive_resume_errors,
    already_recovering,
):
    """Delay optional resume corrections, while retaining immediate braking corrections."""
    if stopped_delay < 0:
        raise ValueError("Training recovery delay must be nonnegative")
    if geometry_error or longitudinal_difference > 0.25:
        return True, 0
    if not recover_stopped or longitudinal_difference >= -0.25:
        return False, 0
    if stopped_delay == 0:
        return True, 0
    if already_recovering:
        return False, 0
    consecutive_resume_errors += 1
    return consecutive_resume_errors > stopped_delay, consecutive_resume_errors
