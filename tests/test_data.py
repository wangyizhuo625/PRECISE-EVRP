"""Tests for instance schema round-trip and validation."""

from __future__ import annotations

from src.data.loader import validate_instance
from src.data.schema import CUSTOMER, DEPOT, STATION, Instance


def test_instance_roundtrip_preserves_nodes(instance, tmp_path):
    path = tmp_path / "instance.json"
    instance.save_json(path)
    reloaded = Instance.load_json(path)
    assert len(reloaded.nodes) == len(instance.nodes)
    assert reloaded.vehicle.battery_capacity == instance.vehicle.battery_capacity
    assert reloaded.depot.id == instance.depot.id


def test_instance_indexed_views(instance):
    assert instance.num_customers == sum(
        1 for node in instance.nodes if node.type == CUSTOMER
    )
    assert instance.num_stations == sum(
        1 for node in instance.nodes if node.type == STATION
    )
    assert instance.depot.type == DEPOT


def test_validate_instance_accepts_good_instance(instance):
    assert validate_instance(instance) == []
