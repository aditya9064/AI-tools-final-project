"""City isolation and streetscape clearance checks, independent of rendering."""

from dataclasses import replace

import numpy as np
import pytest

from neurodrive.data.collector import CollectionConfig
from neurodrive.simulator.city import run
from neurodrive.simulator.city_scene import CityConfig, plan_buildings


@pytest.mark.parametrize("road", ["S", "SC", "", "XQ", "BOGUS"])
def test_city_requires_supported_actual_intersection(road):
    with pytest.raises(ValueError):
        CityConfig(map=road)


@pytest.mark.parametrize("road", ["X", "T", "XST"])
def test_city_support_does_not_widen_original_collector(road):
    assert CityConfig(map=road).map == road
    with pytest.raises(ValueError, match="straight/curve"):
        CollectionConfig(map=road)


def test_buildings_are_clear_of_crossing_streets_and_each_other():
    x = np.arange(-100, 101, dtype=float)
    lines = [np.column_stack([x, np.zeros_like(x)]), np.column_stack([np.zeros_like(x), x])]
    config = CityConfig(max_buildings=60)
    buildings = plan_buildings(lines, 1.75, config)
    assert len(buildings) >= 12
    for building in buildings:
        center = np.asarray(building["center"])
        # Analytic distances to the two finite continuous street segments, including endpoints.
        horizontal = np.hypot(center[0] - np.clip(center[0], -100, 100), center[1])
        vertical = np.hypot(center[0], center[1] - np.clip(center[1], -100, 100))
        actual_clearance = min(horizontal, vertical) - 1.75 - building["radius"]
        assert actual_clearance >= config.building_clearance_m
        for other in buildings:
            if other is building:
                continue
            assert np.linalg.norm(center - np.asarray(other["center"])) >= (
                building["radius"] + other["radius"] + 2
            )


def test_city_refuses_outputs_outside_separate_results_tier(tmp_path):
    with pytest.raises(ValueError, match="results/city"):
        run(CityConfig(), tmp_path / "forbidden")


def test_light_traffic_is_explicit_and_building_margin_cannot_be_removed():
    baseline = CityConfig()
    light = replace(baseline, traffic_density=0.05, traffic_mode="respawn")
    assert baseline.traffic_density == 0
    assert light.traffic_density == 0.05
    assert baseline.traffic_mode == "trigger"
    assert light.traffic_mode == "respawn"
    with pytest.raises(ValueError):
        replace(baseline, building_clearance_m=0)
