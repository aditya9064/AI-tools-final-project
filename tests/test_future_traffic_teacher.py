"""Recorded-future labels stay offline and preserve the verified footprint geometry."""

import numpy as np
import pytest

from neurodrive.data.city_speed_dynamics import forecast_speed_step
from neurodrive.data.city_teacher import rectangles_overlap
from neurodrive.data.future_traffic_teacher import (
    RoutePolyline,
    candidate_distances,
    future_speed_label,
    overlaps_future,
)


def test_batched_footprints_match_scalar_geometry_with_unordered_npc_sets():
    rng = np.random.default_rng(81)
    positions = rng.normal(0, 4, (8, 6, 2))
    headings = rng.normal(0, 2, (8, 6))
    frames = [
        [
            (rng.normal(0, 4, 2), rng.uniform(-3, 3), rng.uniform(3, 8), rng.uniform(1, 3))
            for _ in range(tick % 4)
        ]
        for tick in range(6)
    ]
    actual = overlaps_future(positions, headings, [4.4, 1.8], frames)
    expected = np.zeros((8, 6), bool)
    for candidate in range(8):
        for tick in range(6):
            expected[candidate, tick] = any(
                rectangles_overlap(
                    positions[candidate, tick], headings[candidate, tick], 4.4, 1.8, *npc
                )
                for npc in frames[tick]
            )
    assert np.array_equal(actual, expected)
    assert np.array_equal(
        actual,
        overlaps_future(
            positions, headings, [4.4, 1.8], [list(reversed(frame)) for frame in frames]
        ),
    )


def test_candidate_dynamics_match_recorded_response_model_substeps():
    distances = candidate_distances(3.0)
    speed, traveled = 3.0, 0.0
    expected = [0.0]
    # Candidate index8 is target10, with no braking before horizon end.
    for tick in range(1, 41):
        speed, distance = forecast_speed_step(speed, 10.0, 0.1)
        traveled += distance
        if tick % 2 == 0:
            expected.append(traveled)
    assert distances[8] == pytest.approx(expected, abs=1e-9)
    assert candidate_distances(0.0)[:3] == pytest.approx(np.zeros((3, 21)))


def make_rows(crossing):
    return [
        {
            "position": [0.0, 0.0],
            "speed_kmh": 0.0,
            "training_only_privileged_scene": {
                "ego_heading": 0.0,
                "ego_size": [4.4, 1.8],
                "traffic": [
                    {
                        "position": [4.5, -6 + 6 * tick * 0.1],
                        "heading": np.pi / 2,
                        "size": [4.0, 1.8],
                    }
                ]
                if crossing
                else [],
            },
        }
        for tick in range(41)
    ]


def test_future_supervision_identifies_crossing_and_requires_one_episode_future():
    route = RoutePolyline([[-20, 0], [80, 0]], [0, 0])
    assert future_speed_label(route, make_rows(False), 0)[0] == 10
    assert future_speed_label(route, make_rows(True), 0)[0] == 0
    with pytest.raises(ValueError, match="complete four-second"):
        future_speed_label(route, make_rows(False)[:-1], 0)


def test_constant_target_labels_do_not_assume_an_unobserved_future_braking_action():
    route = RoutePolyline([[-20, 0], [80, 0]], [0, 0])
    rows = make_rows(True)
    for tick, row in enumerate(rows):
        row["training_only_privileged_scene"]["traffic"][0]["position"] = [6.0, -6 + 3 * tick * 0.1]
    assert future_speed_label(route, rows, 0)[0] == 0
    assert future_speed_label(route, rows, 0, allow_future_braking=True)[0] == 10
