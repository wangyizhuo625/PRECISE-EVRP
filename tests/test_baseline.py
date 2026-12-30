"""Baseline audit: the BKS table must be the one published in the paper."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BKS_PATH = ROOT / "data" / "bks_schneider.json"
JSON_DIR = ROOT / "data" / "schneider_json"
TXT_DIR = ROOT / "data" / "evrptw_instances"


def _load():
    return json.loads(BKS_PATH.read_text(encoding="utf-8"))


def test_baseline_covers_the_92_schneider_instances():
    bks = _load()
    assert len(bks["large"]) == 56
    assert len(bks["small"]) == 36
    instance_names = {p.stem for p in JSON_DIR.glob("*.json")}
    assert len(instance_names) == 92
    assert set(bks["large"]) | set(bks["small"]) == instance_names
    assert {p.stem for p in TXT_DIR.glob("*.txt") if p.stem.lower() != "readme"} == instance_names


def test_baseline_values_match_the_paper_tables():
    bks = _load()
    # Spot values from Schneider, Stenger & Goeke (2014), Table 4 and Table 3.
    assert bks["large"]["c101_21"] == {"vehicles": 12, "distance": 1053.83}
    assert bks["large"]["r101_21"] == {"vehicles": 18, "distance": 1670.8}
    assert bks["large"]["rc208_21"] == {"vehicles": 3, "distance": 837.82}
    assert bks["small"]["c103C5"] == {"vehicles": 1, "distance": 176.05}
    assert bks["small"]["r209C15"] == {"vehicles": 1, "distance": 313.24}
    assert bks["small"]["rc202C15"] == {"vehicles": 2, "distance": 394.39}


def test_baseline_totals_match_the_paper():
    bks = _load()
    large = bks["large"].values()
    small = bks["small"].values()
    assert sum(v["vehicles"] for v in large) == 441
    assert round(sum(v["distance"] for v in large), 2) == 60211.55
    assert sum(v["vehicles"] for v in small) == 73
    assert round(sum(v["distance"] for v in small), 2) == 10233.99
    assert all(v["vehicles"] >= 1 and v["distance"] > 0 for v in large)
    assert all(v["vehicles"] >= 1 and v["distance"] > 0 for v in small)