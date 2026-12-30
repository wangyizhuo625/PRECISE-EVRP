"""Regression tests for the regret repair used by the ALNS loop.

The regret-2/3 repair keeps one insertion-cost row per pending customer and
deletes the row once the customer is reinserted.  A destroy operator that hands
the same customer over twice therefore used to raise ``KeyError`` on the second
lookup; the multi-depot decomposition hit this on ``c109_21`` style instances.
"""

from __future__ import annotations

from pathlib import Path

from src.data.loader import load_instance
from src.evrptw.solver import ALNS, CUSTOMER_KIND, Problem

ROOT = Path(__file__).resolve().parents[1]
INSTANCE = ROOT / "data" / "schneider_json" / "c101C5.json"


def _setup():
    instance = load_instance(INSTANCE)
    problem = Problem(instance)
    customers = list(problem.customers)[:3]
    solver = ALNS(problem, vehicles=len(problem.customers), seed=1, time_limit=5.0)
    return problem, customers, solver


def test_regret2_tolerates_duplicate_removals():
    problem, customers, solver = _setup()
    removed = [customers[0], customers[0], customers[1], customers[2]]
    routes = solver._repair([], removed, "regret2")
    assert routes is not None
    served = [n for route in routes for n in route if problem.kind[n] == CUSTOMER_KIND]
    assert sorted(served) == sorted({customers[0], customers[1], customers[2]})


def test_regret3_tolerates_duplicate_removals():
    problem, customers, solver = _setup()
    removed = [customers[1], customers[0], customers[1], customers[2]]
    routes = solver._repair([], removed, "regret3")
    assert routes is not None
    served = [n for route in routes for n in route if problem.kind[n] == CUSTOMER_KIND]
    assert sorted(served) == sorted({customers[0], customers[1], customers[2]})