"""Tests for the independent full-recharge verifier and benchmark driver."""

from __future__ import annotations

import json
from pathlib import Path

from src.data.schema import CUSTOMER, DEPOT, STATION, Instance, Node, VehicleParams
from src.evrptw.benchmark import load_bks, main, run_one, verify

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def make_instance(nodes, *, q=100.0, capacity=10.0, rate=1.0, recharge=1.0, velocity=1.0):
    return Instance(
        name="tiny",
        nodes=nodes,
        vehicle=VehicleParams(
            battery_capacity=q,
            load_capacity=capacity,
            consumption_rate=rate,
            inverse_recharge_rate=recharge,
            velocity=velocity,
        ),
    )


def node(node_id, kind, x, y, *, demand=0.0, due=1000.0, ready=0.0, service=0.0):
    return Node(node_id, kind, x, y, demand, ready, due, service)


def test_verifier_rejects_negative_energy_on_return_leg():
    instance = make_instance(
        [node("D0", DEPOT, 0, 0), node("C1", CUSTOMER, 45, 0)],
        q=60.0,
    )
    ok, _, errors = verify(instance, [[1]])
    assert not ok
    assert any("return to depot" in error for error in errors)


def test_verifier_accepts_feasible_route_with_full_recharge():
    instance = make_instance(
        [
            node("D0", DEPOT, 0, 0, due=400.0),
            node("C1", CUSTOMER, 40, 0),
            node("F1", STATION, 20, 0),
        ],
        q=60.0,
        recharge=2.0,
    )
    # D0 -> C1 = 40 energy, C1 -> F1 = 20 (battery empty, allowed), recharge to Q
    # takes 2 * (60 - 0) = 120 time units, then F1 -> D0 = 20 distance.
    ok, distance, errors = verify(instance, [[1, 2]])
    assert ok, errors
    assert distance == 80.0


def test_verifier_charges_full_battery_time_and_rejects_late_depot():
    instance = make_instance(
        [
            node("D0", DEPOT, 0, 0, due=100.0),
            node("C1", CUSTOMER, 40, 0),
            node("F1", STATION, 20, 0),
        ],
        q=60.0,
        recharge=2.0,
    )
    ok, _, errors = verify(instance, [[1, 2]])
    assert not ok
    assert any("late at depot" in error for error in errors)


def test_verifier_checks_fleet_cap():
    instance = make_instance(
        [
            node("D0", DEPOT, 0, 0),
            node("C1", CUSTOMER, 10, 0),
            node("C2", CUSTOMER, 20, 0),
        ]
    )
    assert verify(instance, [[1], [2]])[0]
    ok, _, errors = verify(instance, [[1], [2]], vehicles=1)
    assert not ok
    assert any("fleet" in error for error in errors)


def test_verifier_detects_missing_and_duplicate_customers():
    instance = make_instance(
        [
            node("D0", DEPOT, 0, 0),
            node("C1", CUSTOMER, 10, 0),
            node("C2", CUSTOMER, 20, 0),
        ]
    )
    ok, _, errors = verify(instance, [[1, 1]])
    assert not ok
    assert any("duplicated" in error for error in errors)
    assert any("missing" in error for error in errors)


def test_fixed_fleet_uses_reference_cap_for_small_instances():
    bks = load_bks(PROJECT_ROOT / "data" / "bks_schneider.json")
    cfg = {"seed": 1, "small_time_limit": 1.0, "time_limit": 1.0,
           "relaxed_fleet": 0, "device": "cpu"}
    row = run_one(PROJECT_ROOT / "data" / "schneider_json" / "c101C5.json", bks, cfg)
    assert row["vehicles_allowed"] == bks["small"]["c101C5"]["vehicles"]
    assert row["feasible"]
    assert row["vehicles_used"] <= row["vehicles_allowed"]


def test_relaxed_fleet_raises_cap_by_requested_amount():
    bks = load_bks(PROJECT_ROOT / "data" / "bks_schneider.json")
    cfg = {"seed": 1, "small_time_limit": 1.0, "time_limit": 1.0,
           "relaxed_fleet": 2, "device": "cpu"}
    row = run_one(PROJECT_ROOT / "data" / "schneider_json" / "c101C5.json", bks, cfg)
    assert row["vehicles_allowed"] == bks["small"]["c101C5"]["vehicles"] + 2
    assert row["feasible"]


def test_cli_persists_protocol_and_subset_scope(tmp_path):
    out = tmp_path / "smoke.json"
    rc = main(
        [
            "--only",
            "c101C5",
            "--time-limit",
            "1.0",
            "--small-time-limit",
            "1.0",
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["config"]["scope"] == "subset"
    assert payload["config"]["charge"] == "full"
    assert payload["config"]["relaxed_fleet"] == 0
    assert payload["config"]["baseline"].startswith("Schneider")
    assert out.with_suffix(".md").exists()
    assert out.with_suffix(".csv").exists()