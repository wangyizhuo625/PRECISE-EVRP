"""Benchmark driver for the Schneider, Stenger & Goeke (2014) E-VRPTW set.

Protocol
--------
* instances: the 92 Schneider instances (56 large with 100 customers,
  36 small with 5/10/15 customers), loaded from ``data/schneider_json``;
* baseline: the best-known solutions published in the paper (Table 4 for the
  large instances, Table 3 for the small ones), stored in
  ``data/bks_schneider.json``;
* model: full recharging, travel time = distance / velocity, energy =
  consumption_rate * distance, charging time = inverse_recharge_rate * (Q - y);
* fleet: by default the fleet is fixed to the paper's BKS vehicle count m.
  ``--relaxed-fleet K`` raises the cap to m + K and minimises distance
  (diagnostic protocol, reported separately from the fixed-fleet results);
* every returned solution is replayed by an independent verifier
  (:func:`verify`) before it is recorded.

Outputs: JSON (rows + aggregated summary), CSV, Markdown table, and optionally
per-seed raw CSV and per-seed routes (``--keep-raw``).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from pathlib import Path

from src.data.loader import load_instance
from src.data.schema import CUSTOMER, STATION
from src.evrptw.solver import solve_instance


def instance_class(name: str) -> str:
    base = name.split("_")[0]
    if base.startswith("rc"):
        prefix, num = "RC", base[2:]
    else:
        prefix, num = base[0].upper(), base[1:]
    family = "1" if num.startswith("1") else "2"
    return f"{prefix}{family}"


def is_small(name: str) -> bool:
    return "C" in name and not name.endswith("_21")


# ------------------------------------------------------------------ verifier
def verify(instance, routes, vehicles: int | None = None) -> tuple[bool, float, list[str]]:
    """Independent full-recharge route simulation.

    The verifier must not be more permissive than the solver: it replays every
    route (including the leg back to the depot), checks capacity, energy
    feasibility, time windows, the depot due date, the fleet cap and that each
    customer is served exactly once.
    """
    errors: list[str] = []
    vehicle = instance.vehicle
    Q = vehicle.battery_capacity
    r = vehicle.consumption_rate
    g = vehicle.inverse_recharge_rate
    v = vehicle.velocity
    depot = instance.node_index(instance.depot.id)
    nodes = instance.nodes
    matrix = getattr(instance, "distance_matrix", None)
    if matrix is not None:
        D = [[float(x) for x in row] for row in matrix]
    else:
        D = [
            [math.hypot(a.x - b.x, a.y - b.y) for b in nodes]
            for a in nodes
        ]

    if vehicles is not None and len(routes) > int(vehicles):
        errors.append(f"fleet {len(routes)} > allowed {int(vehicles)}")

    served: list[str] = []
    total_distance = 0.0
    depot_node = nodes[depot]
    for ridx, route in enumerate(routes):
        load = 0.0
        for node_idx in route:
            nd = nodes[node_idx]
            if nd.type == CUSTOMER:
                served.append(nd.id)
                load += nd.demand
        if load > vehicle.load_capacity + 1e-6:
            errors.append(f"route {ridx}: load {load} > {vehicle.load_capacity}")

        t = depot_node.ready_time
        prev = depot
        energy = Q
        distance = 0.0
        for node_idx in route:
            nd = nodes[node_idx]
            leg = D[prev][node_idx]
            distance += leg
            t += leg / v
            energy -= r * leg
            if energy < -1e-6:
                errors.append(f"route {ridx}: negative energy before {nd.id}")
            if nd.type == CUSTOMER:
                t = max(t, nd.ready_time)
                if t > nd.due_date + 1e-6:
                    errors.append(f"route {ridx}: late at {nd.id} ({t:.2f}>{nd.due_date:.2f})")
                t += nd.service_time
            elif nd.type == STATION:
                if t > nd.due_date + 1e-6:
                    errors.append(f"route {ridx}: late at station {nd.id}")
                current = max(energy, 0.0)
                t += g * (Q - current)
                energy = Q
            prev = node_idx

        leg = D[prev][depot]
        distance += leg
        t += leg / v
        energy -= r * leg
        if energy < -1e-6:
            errors.append(f"route {ridx}: negative energy on return to depot")
        if t > depot_node.due_date + 1e-6:
            errors.append(f"route {ridx}: late at depot ({t:.2f}>{depot_node.due_date:.2f})")
        total_distance += distance

    expected = [nd.id for nd in nodes if nd.type == CUSTOMER]
    if sorted(served) != sorted(expected):
        missing = set(expected) - set(served)
        duplicate = len(served) - len(set(served))
        if missing:
            errors.append(f"missing customers: {sorted(missing)[:5]}")
        if duplicate:
            errors.append(f"duplicated customers: {duplicate}")
    return (not errors), total_distance, errors


def load_bks(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------- runner
def run_one(path: Path, bks: dict, cfg) -> dict:
    instance = load_instance(path)
    name = instance.name
    small = is_small(name)
    seed = int(cfg["seed"])
    relaxed = int(cfg.get("relaxed_fleet", 0))
    bucket = "small" if small else "large"
    entry = bks[bucket][name]
    bks_vehicles = int(entry["vehicles"])
    bks_distance = float(entry["distance"])
    vehicles = bks_vehicles + relaxed
    budget = cfg["small_time_limit"] if small else cfg["time_limit"]

    started = time.perf_counter()
    solution = solve_instance(
        instance,
        vehicles=vehicles,
        seed=seed,
        time_limit=budget,
        charge_mode="full",
        fleet_free=relaxed > 0,
        device=cfg.get("device", "cpu"),
        extra_routes=0,
    )
    wall = time.perf_counter() - started
    if solution is None:
        return {
            "instance": name,
            "class": instance_class(name),
            "size": bucket,
            "vehicles_allowed": vehicles,
            "bks_vehicles": bks_vehicles,
            "vehicles_used": None,
            "customers": sum(1 for nd in instance.nodes if nd.type == CUSTOMER),
            "stations": sum(1 for nd in instance.nodes if nd.type == STATION),
            "bks": bks_distance,
            "distance": None,
            "gap_pct": None,
            "feasible": False,
            "verifier_errors": ["no solution returned by the solver"],
            "routes": None,
            "wall_time": wall,
            "iterations": 0,
            "seed": seed,
        }

    ok, distance, errors = verify(instance, solution.routes, vehicles=vehicles)
    gap = 100.0 * (distance - bks_distance) / bks_distance if ok and bks_distance else None
    return {
        "instance": name,
        "class": instance_class(name),
        "size": bucket,
        "vehicles_allowed": vehicles,
        "bks_vehicles": bks_vehicles,
        "vehicles_used": len(solution.routes),
        "customers": sum(1 for nd in instance.nodes if nd.type == CUSTOMER),
        "stations": sum(1 for nd in instance.nodes if nd.type == STATION),
        "bks": bks_distance,
        "distance": distance,
        "gap_pct": gap,
        "feasible": ok,
        "verifier_errors": errors,
        "routes": solution.routes,
        "wall_time": wall,
        "iterations": solution.details.get("iterations", 0),
        "seed": seed,
    }


def _run_job(job) -> dict:
    path, bks, cfg = job
    return run_one(Path(path), bks, cfg)


def _rank(row: dict):
    distance = row.get("distance")
    return (
        0 if row.get("feasible") else 1,
        float("inf") if distance is None else float(distance),
    )


def aggregate(rows: list[dict]) -> dict:
    """Per-class and overall summaries over the best row per instance."""
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["class"], []).append(row)
    groups["ALL"] = list(rows)
    summary = {}
    for cls, items in sorted(groups.items()):
        feasible = [r for r in items if r["feasible"]]
        gaps = [r["gap_pct"] for r in feasible if r["gap_pct"] is not None]
        diffs = [r["vehicles_used"] - r["bks_vehicles"] for r in feasible]
        summary[cls] = {
            "n": len(items),
            "feasible": len(feasible),
            "feasible_pct": round(100.0 * len(feasible) / len(items), 2) if items else None,
            "avg_gap_pct": round(statistics.mean(gaps), 3) if gaps else None,
            "median_gap_pct": round(statistics.median(gaps), 3) if gaps else None,
            "max_gap_pct": round(max(gaps), 3) if gaps else None,
            "improved_vs_bks": sum(1 for g in gaps if g < -0.01),
            "avg_vehicle_diff": round(statistics.mean(diffs), 2) if diffs else None,
            "avg_time_s": round(statistics.mean(r["wall_time"] for r in feasible), 2)
            if feasible
            else None,
        }
    return summary


# ---------------------------------------------------------------------- output
def write_markdown(
    path: Path, rows: list[dict], summary: dict, config: dict
) -> None:
    fleet_note = "fixed to BKS" if not config.get("relaxed_fleet") else "relaxed cap"
    budget = (
        f"- time budget: {config.get('time_limit')} s (large) / "
        f"{config.get('small_time_limit')} s (small) per seed"
    )
    lines = [
        "# EVRPTW benchmark results",
        "",
        f"- baseline: {config.get('baseline', 'Schneider, Stenger & Goeke (2014) BKS')}",
        "- charge mode: full recharge",
        f"- fleet: BKS m + {config.get('relaxed_fleet', 0)} ({fleet_note})",
        budget,
        f"- seeds: {config.get('seeds', config.get('seed'))}",
        f"- device: {config.get('device', 'cpu')}",
        "",
        "| class | n | feasible | avg gap % | median gap % | max gap % | improved | avg time s |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cls, item in summary.items():
        lines.append(
            f"| {cls} | {item['n']} | {item['feasible']} | {item['avg_gap_pct']} | "
            f"{item['median_gap_pct']} | {item['max_gap_pct']} | "
            f"{item['improved_vs_bks']} | {item['avg_time_s']} |"
        )
    for title, bucket in (("Large instances (100 customers)", "large"),
                          ("Small instances (5/10/15 customers)", "small")):
        lines += [
            "",
            f"## {title}",
            "",
            "| instance | BKS veh | our veh | BKS | ours | gap % | feasible | time s |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in rows:
            if row["size"] != bucket:
                continue
            gap = "" if row["gap_pct"] is None else f"{row['gap_pct']:.2f}"
            bks = "" if row["bks"] is None else f"{row['bks']:.2f}"
            dist = "" if row["distance"] is None else f"{row['distance']:.2f}"
            veh = "" if row["vehicles_used"] is None else row["vehicles_used"]
            lines.append(
                f"| {row['instance']} | {row['bks_vehicles']} | {veh} | "
                f"{bks} | {dist} | {gap} | {'Y' if row['feasible'] else 'N'} | "
                f"{row['wall_time']:.2f} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run the EVRPTW benchmark")
    parser.add_argument("--instances-dir", default="data/schneider_json")
    parser.add_argument("--bks", default="data/bks_schneider.json")
    parser.add_argument("--out", default="results/bench/alns.json")
    parser.add_argument("--pattern", default="*.json")
    parser.add_argument("--time-limit", type=float, default=40.0)
    parser.add_argument("--small-time-limit", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--seeds", default="", help="comma separated seeds; best row per instance kept")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--only", default="", help="comma separated instance names")
    parser.add_argument(
        "--relaxed-fleet",
        type=int,
        default=0,
        help="allow BKS m + K vehicles and minimise distance (0 = paper protocol: fixed fleet m)",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--keep-raw", action="store_true",
                        help="also write per-seed CSV and per-seed routes JSON")
    args = parser.parse_args(argv)

    root = Path(__file__).resolve().parents[2]
    inst_dir = root / args.instances_dir
    bks = load_bks(root / args.bks)
    files = sorted(inst_dir.glob(args.pattern))
    all_files = sorted(inst_dir.glob("*.json"))
    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        files = [f for f in files if f.stem in wanted]
    if args.limit:
        files = files[: args.limit]

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed]
    cfg = {
        "time_limit": args.time_limit,
        "small_time_limit": args.small_time_limit,
        "relaxed_fleet": int(args.relaxed_fleet),
        "device": args.device,
    }
    jobs = [(str(path), bks, {**cfg, "seed": seed}) for seed in seeds for path in files]

    raw: list[dict] = []
    started = time.perf_counter()

    def report(idx: int, row: dict) -> None:
        gap = "" if row.get("gap_pct") is None else f"{row['gap_pct']:+.2f}%"
        dist = row.get("distance")
        print(
            f"[{idx}/{len(jobs)}] {row['instance']:<12} seed={row['seed']} "
            f"dist={None if dist is None else round(dist, 2)} gap={gap} "
            f"feasible={row['feasible']} t={row['wall_time']:.1f}s",
            flush=True,
        )

    if args.workers > 1 and len(jobs) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for idx, row in enumerate(pool.map(_run_job, jobs), 1):
                raw.append(row)
                report(idx, row)
    else:
        for idx, job in enumerate(jobs, 1):
            row = _run_job(job)
            raw.append(row)
            report(idx, row)

    by_name: dict[str, list[dict]] = {}
    for row in raw:
        by_name.setdefault(row["instance"], []).append(row)
    rows = []
    for path in files:
        group = by_name.get(path.stem, [])
        if not group:
            continue
        best = min(group, key=_rank)
        best["seeds_tried"] = len(group)
        rows.append(best)

    full_scope = not args.only and not args.limit and len(files) == len(all_files)
    if full_scope:
        missing = sorted({p.stem for p in files} - {row["instance"] for row in rows})
        if len(rows) != len(files) or missing:
            raise RuntimeError(
                f"incomplete benchmark: {len(rows)}/{len(files)} rows, missing={missing[:5]}"
            )

    summary = aggregate(rows)
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "baseline": "Schneider, Stenger & Goeke (2014) Table 4 / Table 3 BKS",
            "charge": "full",
            "relaxed_fleet": int(args.relaxed_fleet),
            "fleet_rule": "BKS m + relaxed_fleet",
            "seed": args.seed,
            "seeds": seeds,
            "workers": args.workers,
            "device": args.device,
            "time_limit": args.time_limit,
            "small_time_limit": args.small_time_limit,
            "pattern": args.pattern,
            "only": args.only,
            "limit": args.limit,
            "instances": len(files),
            "scope": "full" if full_scope else "subset",
            "total_wall_time": time.perf_counter() - started,
        },
        "summary": summary,
        "rows": rows,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_fields = [
        "instance", "class", "size", "vehicles_allowed", "bks_vehicles", "vehicles_used",
        "customers", "stations", "bks", "distance", "gap_pct", "feasible", "wall_time",
        "iterations", "seed",
    ]
    csv_path = out_path.with_suffix(".csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in csv_fields})

    if args.keep_raw:
        raw_path = out_path.with_name(out_path.stem + "_raw.csv")
        raw_fields = [
            "instance", "class", "size", "seed", "vehicles_allowed", "bks_vehicles",
            "vehicles_used", "bks", "distance", "gap_pct", "feasible", "wall_time",
            "iterations",
        ]
        with open(raw_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=raw_fields)
            writer.writeheader()
            for row in raw:
                writer.writerow({key: row.get(key) for key in raw_fields})

        routes_path = out_path.with_name(out_path.stem + "_routes.json")
        routes_payload: dict[str, list[dict]] = {}
        for row in raw:
            if not row.get("feasible") or row.get("routes") is None:
                continue
            routes_payload.setdefault(row["instance"], []).append(
                {
                    "seed": row["seed"],
                    "distance": row["distance"],
                    "gap_pct": row["gap_pct"],
                    "vehicles_used": row["vehicles_used"],
                    "routes": row["routes"],
                }
            )
        routes_path.write_text(json.dumps(routes_payload, ensure_ascii=False), encoding="utf-8")
        print(f"wrote {raw_path}")

    md_path = out_path.with_suffix(".md")
    write_markdown(md_path, rows, summary, payload["config"])

    print("\nsummary:")
    for cls, item in summary.items():
        print(
            f"  {cls:<6} n={item['n']:<3} feas={item['feasible']:<3} "
            f"gap={item['avg_gap_pct']} time={item['avg_time_s']}"
        )
    print(f"\nwrote {out_path}\nwrote {csv_path}\nwrote {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())