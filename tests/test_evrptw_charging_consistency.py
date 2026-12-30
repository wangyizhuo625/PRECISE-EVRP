"""Regression tests for the single-source-of-truth charge target."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.data.schema import Instance
from src.evrptw.solver import Problem

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMALL_INSTANCE = PROJECT_ROOT / "data" / "schneider_json" / "r104C5.json"


@pytest.fixture()
def problem() -> Problem:
    return Problem(Instance.load_json(SMALL_INSTANCE), charge_mode="partial")


def test_partial_station_levels_match_charge_target(problem: Problem):
    route = [7, 1]  # customer -> station: arrival is below full, and no further customer follows
    levels = problem.station_levels(route)
    assert len(levels) == 1
    pos, node, soc = levels[0]
    assert node == 1
    assert 0.0 < soc < 1.0

    target = problem._charge_target(route, pos, soc * problem.Q)
    assert target < problem.Q + 1e-9
    assert target == pytest.approx(problem.Q * soc, rel=1e-9)


def test_charge_ratio_is_a_floor():
    p = Problem(
        Instance.load_json(SMALL_INSTANCE), charge_mode="partial", charge_ratio=0.5
    )
    target = p._charge_target([4, 1], 1, 0.1 * p.Q)
    assert target >= 0.5 * p.Q - 1e-9


def test_full_mode_always_returns_battery_capacity():
    full = Problem(Instance.load_json(SMALL_INSTANCE), charge_mode="full")
    assert full._charge_target([4, 1], 1, 0.1 * full.Q) == full.Q
