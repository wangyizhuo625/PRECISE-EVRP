"""Shared fixtures for the core test-suite."""

from __future__ import annotations

import pytest

from src.data.schema import CUSTOMER, DEPOT, STATION, Instance, Node, VehicleParams


@pytest.fixture()
def instance() -> Instance:
    nodes = [
        Node("D0", DEPOT, 0.0, 0.0, 0.0, 0.0, 1000.0, 0.0),
        Node("S0", STATION, 10.0, 0.0, 0.0, 0.0, 1000.0, 0.0),
        Node("C1", CUSTOMER, 20.0, 0.0, 5.0, 0.0, 500.0, 10.0),
        Node("C2", CUSTOMER, 30.0, 10.0, 4.0, 0.0, 600.0, 10.0),
    ]
    vehicle = VehicleParams(
        battery_capacity=100.0,
        load_capacity=20.0,
        consumption_rate=1.0,
        inverse_recharge_rate=1.0,
        velocity=1.0,
    )
    return Instance(name="toy", nodes=nodes, vehicle=vehicle)