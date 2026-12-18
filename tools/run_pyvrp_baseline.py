"""Standalone PyVRP baseline on the 56 large Schneider instances.

PyVRP solves the VRPTW relaxation (time windows, capacity, optional station
stops with a nominal recharge-time proxy).  The EV energy layer then repairs
the routes and inserts charging stops, exactly as it does when PyVRP is used
as the ALNS seed (``Solver._pyvrp_seed``).  This script reports that seed's
own gap before any ALNS iterations, so the improvement of ALNS over its
initial PyVRP solution is measurable.

Usage:
    .venv\\Scripts\\python.exe tools\\run_pyvrp_baseline.py --time-limit 40 --workers 8
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evrptw.benchmark import load_bks  # noqa: E402
INST_DIR = ROOT / "data" / "schneider_json"
BKS_PATH = ROOT / "data" / "bks_schneider.json"


def _run_one(job: tuple[str, dict, float]) -> dict:
    import sys

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.data.loader import load_instance
    from src.evrptw.benchmark import instance_class, load_bks, verify
    from src.evrptw.solver import ALNS, Problem

    path_str, entry, budget = job
    instance = load_instance(Path(path_str))
    bks_veh = int(entry["vehicles"])
    bks_dist = float(entry["distance"])
    vehicles = bks_veh + 4
    started = time.perf_counter()
    problem = Problem(instance, charge_mode="partial")
    solver = ALNS(
        problem,
        vehicles=vehicles,
        seed=1,
        time_limit=budget,
        extra_routes=0,
        fleet_free=True,
    )
    routes = solver._pyvrp_seed(seconds=budget)
    wall = time.perf_counter() - started
    if routes is None:
        return {
            "instance": instance.name,
            "class": instance_class(instance.name),
            "feasible": False,
            "bks_vehicles": bks_veh,
            "vehicles_allowed": vehicles,
            "bks": bks_dist,
            "wall_time": wall,
        }
    ok, dist, errors = verify(instance, routes, "partial", vehicles=vehicles)
    gap = 100.0 * (dist - bks_dist) / bks_dist
    return {
        "instance": instance.name,
        "class": instance_class(instance.name),
        "feasible": bool(ok),
        "verifier_errors": errors,
        "bks_vehicles": bks_veh,
        "vehicles_allowed": vehicles,
        "vehicles_used": len(routes),
        "bks": bks_dist,
        "distance": dist,
        "gap_pct": gap,
        "wall_time": wall,
        "routes": routes,
    }


def _mean_ci(values: list[float]) -> dict:
    n = len(values)
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    half = 0.0
    if n > 1:
        try:
            from scipy.stats import t as tdist

            half = float(tdist.ppf(0.975, n - 1)) * sd / (n ** 0.5)
        except Exception:  # noqa: BLE001
            half = 1.96 * sd / (n ** 0.5)
    return {
        "n": n,
        "mean": mean,
        "median": statistics.median(values),
        "sd": sd,
        "min": min(values),
        "max": max(values),
        "ci95": [mean - half, mean + half],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--time-limit", type=float, default=40.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out-dir", default="results/pyvrp_baseline")
    args = parser.parse_args(argv)

    bks = load_bks(BKS_PATH)
    files = sorted(INST_DIR.glob("*_21.json"))
    jobs = []
    for path in files:
        entry = bks["large"].get(path.stem)
        if entry is None:
            raise KeyError(f"no BKS entry for {path.stem}")
        jobs.append((str(path), entry, args.time_limit))

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows: list[dict] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_run_one, job): job[0] for job in jobs}
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            rows.append(row)
            if row.get("feasible"):
                print(
                    f"[{i}/{len(jobs)}] {row['instance']:<12} gap={row['gap_pct']:+.3f}% "
                    f"veh={row['vehicles_used']}/{row['bks_vehicles']} wall={row['wall_time']:.1f}s",
                    flush=True,
                )
            else:
                print(f"[{i}/{len(jobs)}] {row['instance']:<12} INFEASIBLE", flush=True)
    rows.sort(key=lambda r: r["instance"])
    ok = [r for r in rows if r.get("feasible")]
    gaps = [r["gap_pct"] for r in ok]
    veh = [r["vehicles_used"] for r in ok]
    bveh = [r["bks_vehicles"] for r in ok]
    summary = {
        "config": {
            "instances": len(rows),
            "time_limit_s": args.time_limit,
            "workers": args.workers,
            "charge": "partial",
            "fleet_rule": "free=BKS+4",
            "method": "PyVRP VRPTW seed (nominal recharge proxy) + EV energy repair; no ALNS iterations",
        },
        "n": len(rows),
        "feasible": len(ok),
        "infeasible": [r["instance"] for r in rows if not r.get("feasible")],
        "gap": _mean_ci(gaps) if gaps else None,
        "vehicles_used": _mean_ci(veh) if veh else None,
        "bks_vehicles": _mean_ci(bveh) if bveh else None,
        "vehicles_extra_total": (sum(veh) - sum(bveh)) if ok else None,
        "better_than_bks": sum(1 for g in gaps if g < 0),
        "worse_than_bks": sum(1 for g in gaps if g > 0),
        "total_wall_time": time.perf_counter() - t0,
    }
    payload = {"config": summary["config"], "summary": summary, "rows": rows}
    (out_dir / "rows.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# PyVRP 单独基线与 ALNS 种子初值（56 个大例，40 s）",
        "",
        f"- 方法：{summary['config']['method']}",
        f"- 可行：{summary['feasible']}/{summary['n']}；不可行：{summary['infeasible']}",
    ]
    if summary["gap"]:
        g = summary["gap"]
        lines += [
            f"- gap：均值 {g['mean']:+.3f}%，中位 {g['median']:+.3f}%，sd {g['sd']:.3f}%，"
            f"95% CI [{g['ci95'][0]:+.3f}, {g['ci95'][1]:+.3f}]%，范围 [{g['min']:+.3f}, {g['max']:+.3f}]%",
            f"- 优于/劣于 BKS：{summary['better_than_bks']}/{summary['worse_than_bks']} 例",
            f"- 用车：均值 {summary['vehicles_used']['mean']:.3f} 辆（BKS {summary['bks_vehicles']['mean']:.3f}，"
            f"合计多 {summary['vehicles_extra_total']} 辆）",
            "",
            "| instance | 可行 | 用车/BKS | gap % | 墙钟 s |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in rows:
            if r.get("feasible"):
                lines.append(
                    f"| {r['instance']} | 是 | {r['vehicles_used']}/{r['bks_vehicles']} | "
                    f"{r['gap_pct']:+.3f} | {r['wall_time']:.1f} |"
                )
            else:
                lines.append(f"| {r['instance']} | 否 | —/{r['bks_vehicles']} | — | {r['wall_time']:.1f} |")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
