"""JSON instance loading and structural validation."""

from __future__ import annotations

import math
from pathlib import Path

from src.data.schema import (
    CUSTOMER,
    DEPOT,
    STATION,
    VALID_TYPES,
    Instance,
    Node,
)

_TOL = 1e-6


def load_instance(path: str | Path) -> Instance:
    """Load a converted JSON instance."""
    return Instance.load_json(path)


def _distance(a: Node, b: Node) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def validate_instance(instance: Instance) -> list[str]:
    """Return a list of validation error strings; empty list means valid."""
    errors: list[str] = []
    nodes = instance.nodes
    vehicle = instance.vehicle

    # ------------------------------------------------------------- node level
    if not nodes:
        return ["Instance contains no nodes"]

    seen_ids: set[str] = set()
    for node in nodes:
        if node.type not in VALID_TYPES:
            errors.append(f"{node.id}: invalid type {node.type!r}")
        if node.id in seen_ids:
            errors.append(f"Duplicate node id: {node.id}")
        seen_ids.add(node.id)
        if node.ready_time > node.due_date + _TOL:
            errors.append(f"{node.id}: ready time {node.ready_time} > due date")
        if node.service_time < -_TOL:
            errors.append(f"{node.id}: negative service time")
        if node.demand < -_TOL:
            errors.append(f"{node.id}: negative demand")
        if node.type in (DEPOT, STATION) and abs(node.demand) > _TOL:
            errors.append(f"{node.id}: {node.type} node must have zero demand")
        if node.type == CUSTOMER and node.demand <= _TOL:
            errors.append(f"{node.id}: customer must have positive demand")

    # ------------------------------------------------------------- structure
    depots = [n for n in nodes if n.type == DEPOT]
    stations = [n for n in nodes if n.type == STATION]
    customers = [n for n in nodes if n.type == CUSTOMER]
    if len(depots) != 1:
        errors.append(f"Expected exactly one depot, found {len(depots)}")
    if not stations:
        errors.append("Instance has no recharging stations")
    if not customers:
        errors.append("Instance has no customers")

    # ------------------------------------------------------------- vehicle
    for name in (
        "battery_capacity",
        "load_capacity",
        "consumption_rate",
        "inverse_recharge_rate",
        "velocity",
    ):
        if getattr(vehicle, name) <= _TOL:
            errors.append(f"Vehicle parameter {name} must be positive")

    for customer in customers:
        if customer.demand > vehicle.load_capacity + _TOL:
            errors.append(
                f"{customer.id}: demand {customer.demand} exceeds load capacity "
                f"{vehicle.load_capacity}"
            )

    # --------------------------------------------- energy topology reachability
    energy_points = stations + depots
    if energy_points and vehicle.battery_capacity > 0:
        for node in nodes:
            nearest = min(_distance(node, s) for s in energy_points)
            energy_needed = nearest * vehicle.consumption_rate
            if energy_needed > vehicle.battery_capacity + _TOL:
                errors.append(
                    f"{node.id}: nearest station/depot requires "
                    f"{energy_needed:.3f} energy > battery capacity "
                    f"{vehicle.battery_capacity}"
                )

    return errors
