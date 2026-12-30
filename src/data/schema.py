"""Core data schema shared across the PRECISE layers.

The schema is the in-memory representation of a Schneider EVRPTW instance and
the JSON format written by :mod:`src.data.convert_schneider`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEPOT = "d"
STATION = "f"
CUSTOMER = "c"
VALID_TYPES = (DEPOT, STATION, CUSTOMER)


@dataclass(frozen=True)
class Node:
    """A single location (depot, recharging station or customer)."""

    id: str
    type: str
    x: float
    y: float
    demand: float
    ready_time: float
    due_date: float
    service_time: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "x": self.x,
            "y": self.y,
            "demand": self.demand,
            "ready_time": self.ready_time,
            "due_date": self.due_date,
            "service_time": self.service_time,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Node:
        return cls(
            id=str(data["id"]),
            type=str(data["type"]),
            x=float(data["x"]),
            y=float(data["y"]),
            demand=float(data["demand"]),
            ready_time=float(data["ready_time"]),
            due_date=float(data["due_date"]),
            service_time=float(data["service_time"]),
        )


@dataclass(frozen=True)
class VehicleParams:
    """Homogeneous electric-vehicle parameters (trailer of a Schneider file)."""

    battery_capacity: float          # Q
    load_capacity: float             # C
    consumption_rate: float          # r, energy per unit distance
    inverse_recharge_rate: float     # g, time per unit energy
    velocity: float                  # v

    def to_dict(self) -> dict[str, Any]:
        return {
            "battery_capacity": self.battery_capacity,
            "load_capacity": self.load_capacity,
            "consumption_rate": self.consumption_rate,
            "inverse_recharge_rate": self.inverse_recharge_rate,
            "velocity": self.velocity,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VehicleParams:
        return cls(
            battery_capacity=float(data["battery_capacity"]),
            load_capacity=float(data["load_capacity"]),
            consumption_rate=float(data["consumption_rate"]),
            inverse_recharge_rate=float(data["inverse_recharge_rate"]),
            velocity=float(data["velocity"]),
        )


@dataclass
class Instance:
    """A parsed EVRPTW instance with indexed views."""

    name: str
    nodes: list[Node]
    vehicle: VehicleParams
    tag: str = ""
    # Optional all-pairs metric (distance or travel time, indexed like
    # ``nodes``) for instances built on a real road network.  ``None`` means
    # the Euclidean metric derived from the node coordinates is used.
    distance_matrix: list[list[float]] | None = None

    def __post_init__(self) -> None:
        self._idx = {node.id: i for i, node in enumerate(self.nodes)}
        self._depot = [n for n in self.nodes if n.type == DEPOT]
        self._stations = [n for n in self.nodes if n.type == STATION]
        self._customers = [n for n in self.nodes if n.type == CUSTOMER]

    # ------------------------------------------------------------------ views
    @property
    def depot(self) -> Node:
        return self._depot[0]

    @property
    def stations(self) -> list[Node]:
        return list(self._stations)

    @property
    def customers(self) -> list[Node]:
        return list(self._customers)

    @property
    def num_customers(self) -> int:
        return len(self._customers)

    @property
    def num_stations(self) -> int:
        return len(self._stations)

    def node_index(self, node_id: str) -> int:
        """Return the global node index (order in ``nodes``) for an ID."""
        return self._idx[node_id]

    def get(self, node_id: str) -> Node:
        return self.nodes[self._idx[node_id]]

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "tag": self.tag,
            "nodes": [n.to_dict() for n in self.nodes],
            "vehicle": self.vehicle.to_dict(),
        }
        if self.distance_matrix is not None:
            out["distance_matrix"] = [
                [round(float(v), 6) for v in row] for row in self.distance_matrix
            ]
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Instance:
        matrix = data.get("distance_matrix")
        return cls(
            name=str(data["name"]),
            tag=str(data.get("tag", "")),
            nodes=[Node.from_dict(n) for n in data["nodes"]],
            vehicle=VehicleParams.from_dict(data["vehicle"]),
            distance_matrix=None if matrix is None else [[float(v) for v in row] for row in matrix],
        )

    def save_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load_json(cls, path: str | Path) -> Instance:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)
