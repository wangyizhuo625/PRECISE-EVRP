# PRECISE-EVRP

**Energy-aware Adaptive Large Neighbourhood Search (ALNS) for the Electric
Vehicle Routing Problem with Time Windows and Full Recharging (E-VRPTW),
benchmarked on the 92 instances of [Schneider, Stenger & Goeke (2014)](https://doi.org/10.1287/trsc.2013.0490).**

Version 4.0.0 (2026-12-30) is a focused refactor of an earlier exploratory
codebase. The repository now has a single baseline (the paper above), a single
instance family (the 92 Schneider instances), a single model (full recharging),
and one solver + benchmark pipeline. Earlier prototype extensions (partial
recharging, fleet-weight sweeps, queueing, time-dependent speeds, truck-drone
extensions, derived Homberger instances, real-road data, extra literature
reviews) have been removed.

## Headline results (recorded 2026-12-30)

Primary protocol = paper protocol: full recharging, fleet fixed to the published
BKS vehicle count `m`, 4 seeds (large: 40 s, small: 5 s per seed, CPU).

| protocol | instances | feasible | avg gap % (feasible rows) | median gap % | max gap % |
|---|---|---|---|---|---|
| Fixed fleet = BKS `m` (primary) | 92 | **62** (31/56 large, 31/36 small) | **+2.377** | +0.872 | +16.890 |
| Relaxed cap `m + 4` (diagnostic) | 92 | **92** | **−2.148** | −0.002 | +6.900 |

* Fixed fleet: 24 of the 30 infeasible instances need exactly one extra vehicle
  (`m + 1`), 6 need two. On 31 feasible small instances, 24 reproduce the
  paper's BKS distance to two decimals; no fixed-fleet row beats BKS by more
  than 0.01%.
* Relaxed fleet: all 92 instances are solved, but on average with **+1.15
  vehicles** per instance. On the 31 rows that happen to use the BKS fleet,
  the average gap is **+0.743%**, so the negative distance gaps come from the
  extra vehicles and are not a same-fleet comparison.
* These results are honest baseline numbers for the current ALNS; they are
  not a claim of state-of-the-art performance. Full tables, per-class
  breakdowns, infeasible-instance lists and reading notes: [`docs/RESULTS.md`](docs/RESULTS.md).

## Model

Given depot `0`, customers `I`, recharging stations `F`, vehicle load capacity
`C`, battery capacity `Q`, consumption rate `r`, inverse recharging rate `g`
and speed `v`:

* travel time on arc `(i, j)` is `d_ij / v`, energy use is `r * d_ij`;
* visiting a station `f` with remaining energy `y` refills the battery to `Q`
  and takes `g * (Q - y)` time units;
* arrival before `e_i` waits, arrival after `l_i` (or after `l_0` at the depot)
  is infeasible; route load must not exceed `C`;
* the paper's objective is lexicographic (number of vehicles, then distance).
  The fixed-fleet benchmark fixes the fleet to the BKS `m` and minimises
  distance; the relaxed diagnostic caps the fleet at `m + 4`.

## Solver

* **Construction:** Clarke-Wright savings, packing, sequential and parallel
  insertion, parallel seeded insertion, plus compact `m`-route and relaxed
  `m + 3` variants squeezed to the fleet limit in fixed-fleet mode.
* **ALNS:** 10 destroy operators (`random`, `worst`, `related`, `route`,
  `routes`, `station`, `charge`, `sisr`, `spath`, `cluster`), 4 repair
  operators (`greedy`, `regret2`, `regret3`, `eject`), simulated-annealing
  acceptance, adaptive operator weights and stagnation restarts.
* **Energy handling:** insertion attempts that fail only on battery insert
  full-charge stations at the cheapest detours around the failing arc; idle
  stations are pruned.
* **Intensification:** 2-opt, relocate, Or-opt (2–3 customers), final
  inter-route 2-opt*, and set partitioning over the route pool solved with
  HiGHS (`scipy.optimize.milp`).
* **Optional CUDA:** `--device cuda` uses `torch` only to rank 2-opt moves;
  feasibility is always decided by the CPU evaluator.

Details: [`docs/MODEL_AND_SOLVER.md`](docs/MODEL_AND_SOLVER.md).

## Repository layout

```text
src/
  data/
    schema.py             Node / VehicleParams / Instance dataclasses
    loader.py             load_instance + validate_instance
    convert_schneider.py  Schneider .txt -> JSON converter
  evrptw/
    solver.py             evaluator, station insertion, construction, ALNS, LS, SPP
    benchmark.py          CLI, independent verifier, aggregation, JSON/CSV/MD writers
    gpu.py                optional CUDA 2-opt candidate screening
data/
  evrptw_instances/       92 original Schneider .txt files (+ readme.txt)
  schneider_json/         92 converted JSON instances
  bks_schneider.json      paper BKS (Table 4 large, Table 3 small) + VNS/TS reference
docs/
  MODEL_AND_SOLVER.md     model, solver components, verification
  PROTOCOL.md             baseline provenance, protocols, exact commands
  RESULTS.md              full result tables and reading notes
results/bench/
  fixed_fleet.{json,csv,md}, fixed_fleet_raw.csv, fixed_fleet_routes.json
  relaxed_fleet.{json,csv,md}, relaxed_fleet_raw.csv, relaxed_fleet_routes.json
tests/                    core schema, verifier, solver, baseline, repair tests
```

## Quick start

```bash
python -m pip install -r requirements.txt        # numpy, scipy, pytest, ruff
pytest -q                                        # 19 tests
```

Run one instance (smoke test, ~2 s):

```bash
python -m src.evrptw.benchmark --only c101C5 --time-limit 1 --small-time-limit 1 \
  --out results/tmp/smoke.json
```

Run the full fixed-fleet protocol (paper protocol):

```bash
python -m src.evrptw.benchmark --out results/bench/fixed_fleet.json \
  --time-limit 40 --small-time-limit 5 --seeds 1,2,3,4 --workers 12 \
  --device cpu --keep-raw
```

Run the relaxed-fleet diagnostic (`m + 4`):

```bash
python -m src.evrptw.benchmark --out results/bench/relaxed_fleet.json \
  --relaxed-fleet 4 --time-limit 40 --small-time-limit 5 --seeds 1,2,3,4 \
  --workers 12 --device cpu --keep-raw
```

`python -m src.evrptw.benchmark --help` lists all options (`--pattern`,
`--only`, `--limit`, `--relaxed-fleet`, `--device`, `--keep-raw`, ...).

## Data and baseline provenance

* `data/evrptw_instances/` — the 92 Schneider text instances as distributed by
  the paper's authors (56 large `*_21`, 36 small `*C5/*C10/*C15`).
* `data/schneider_json/` — JSON conversion produced by
  `python -m src.data.convert_schneider --in data/evrptw_instances --out data/schneider_json`.
* `data/bks_schneider.json` — best-known solutions published in the paper:
  `large` (56 entries, `sum m = 441`, `sum L = 60211.55`) and `small`
  (36 entries, `sum m = 73`, `sum L = 10233.99`). `reference_vns_ts` stores
  the paper's own VNS/TS values for context only; it is never used as the gap
  reference.

The gap is always `100 * (distance - BKS) / BKS` computed against `large` /
`small`, for verified feasible rows only. Details and the baseline audit
(`tests/test_baseline.py`) are described in [`docs/PROTOCOL.md`](docs/PROTOCOL.md).

## Reproducibility

The two commands in *Quick start* regenerate every file under `results/bench/`
on which `docs/RESULTS.md` and the headline table are based. Recorded runs:
2026-12-30, Windows, 32 logical cores, CPU-only, seeds 1–4, 40 s (large) / 5 s
(small) per seed. Every solution is replayed by the independent verifier in
`benchmark.verify` (fleet, load, energy on every leg, time windows, depot due
date, complete customer coverage). Re-running with a different machine or
background load can slightly change individual rows because stopping is
wall-clock based; the JSON files are the authoritative record.

## Known limitations

* The solver does not match the paper's fleet size on 30/92 instances within
  the recorded budget (all failures are fleet-count failures; routes themselves
  pass the verifier). Fleet minimisation is the main algorithmic bottleneck.
* Fixed-fleet distances are on average 2.377% above BKS on the 62 feasible
  instances; distance quality is therefore also below state of the art.
* The relaxed fleet protocol is diagnostic only: its distance gains are bought
  with extra vehicles and must always be read together with `vehicles_used`.
* Small-instance BKS distances are rounded to two decimals in the paper, so
  gaps within ±0.01% on small instances are rounding noise.

## Citation and license

If you use this repository, please cite the baseline paper and this repository
(see [`CITATION.cff`](CITATION.cff)):

> M. Schneider, A. Stenger, D. Goeke (2014). The Electric Vehicle-Routing
> Problem with Time Windows and Recharging Stations. *Transportation Science*
> 48(4), 500–520.

Code released under the MIT License (see [`LICENSE`](LICENSE)).