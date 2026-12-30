# Benchmark protocol

## 1. Baseline paper

The single baseline of this repository is:

> M. Schneider, A. Stenger, D. Goeke (2014). *The Electric Vehicle-Routing
> Problem with Time Windows and Recharging Stations.* Transportation Science
> 48(4), 500–520.

The solver follows that paper's model (full recharging, Euclidean distances,
speed `v = 1`, lexicographic fleet-then-distance objective) and its benchmark
set. No other instance family or derived variant is part of this repository.

## 2. Instances and best-known solutions

| bucket | count | customers | source file | baseline table |
|---|---|---|---|---|
| large (`*_21`) | 56 | 100 | `data/evrptw_instances/*_21.txt` → `data/schneider_json/` | Table 4: `m`, `Lbest` |
| small (`*C5`, `*C10`, `*C15`) | 36 | 5 / 10 / 15 | `data/evrptw_instances/*C*.txt` → `data/schneider_json/` | Table 3: CPLEX `m`, `Lbest` |

`data/bks_schneider.json` stores the published values:

* `large`: 56 entries, each `{"vehicles": m, "distance": L}`; totals
  `sum m = 441`, `sum L = 60211.55`.
* `small`: 36 entries, each `{"vehicles": m, "distance": L}`; totals
  `sum m = 73`, `sum L = 10233.99`.
* `reference_vns_ts`: the paper's own VNS/TS solution values on the 56 large
  instances, kept only for context; they are **not** used as the gap reference
  (the gap is always computed against the BKS in `large` / `small`).

The JSON instances were converted from the original Schneider text files with

```bash
python -m src.data.convert_schneider --in data/evrptw_instances --out data/schneider_json
```

## 3. Protocols

### 3.1 Paper protocol — fixed fleet (primary)

For each instance the fleet is fixed to the published BKS vehicle count `m`;
the solver minimises total distance and must return a solution with at most `m`
routes that passes the independent verifier.

```bash
python -m src.evrptw.benchmark \
  --out results/bench/fixed_fleet.json \
  --time-limit 40 --small-time-limit 5 \
  --seeds 1,2,3,4 --workers 12 --device cpu --keep-raw
```

### 3.2 Relaxed fleet diagnostic

The same 92 instances are also solved with a fleet cap of `m + 4` and a pure
distance objective. This protocol is a diagnostic only: it shows what the
solver achieves when extra vehicles are allowed, and every row records
`vehicles_used` next to `bks_vehicles` so that distance gaps are never read
without the vehicle count.

```bash
python -m src.evrptw.benchmark \
  --out results/bench/relaxed_fleet.json --relaxed-fleet 4 \
  --time-limit 40 --small-time-limit 5 \
  --seeds 1,2,3,4 --workers 12 --device cpu --keep-raw
```

### 3.3 Per-instance procedure

1. Solve the instance with seeds 1–4; keep the best row per instance
   (feasible preferred, then smallest distance).
2. Replay the returned routes with `benchmark.verify` (full recharge) and
   record `feasible = True` only when the verifier reports no error.
3. Compute `gap_pct = 100 * (distance - BKS) / BKS` only for verified feasible
   solutions of the `m + K` fleet cap.
4. Write `results/bench/<run>.json` (config, summary, rows), `.csv`,
   `.md`, and with `--keep-raw` the per-seed `_raw.csv` and `_routes.json`.

## 4. Environment

* Python 3.11+ (`numpy`, `scipy` for the set-partitioning MILP; `pytest`,
  `ruff` for development).
* Optional: `torch` for `--device cuda` (2-opt candidate screening only).
* Development machine for the recorded results: Windows, 32 logical cores,
  CPU-only `--device cpu`.
* Every recorded run is deterministic given `(instance, seed, time limit,
  device)` up to wall-clock-driven stopping.

## 5. Reproducing the results tables

`docs/RESULTS.md` is generated from the two JSON files in `results/bench/`.
After running the commands above:

```bash
python -m src.evrptw.benchmark --help          # CLI reference
pytest -q                                      # core test-suite
```

The existing JSON/CSV/Markdown files under `results/bench/` are the exact
artefacts produced by the commands in §3 on 2026-12-30 and are what
`docs/RESULTS.md` and `README.md` report.