# Model and solver

## 1. Problem definition (Schneider, Stenger & Goeke, 2014)

We solve the Electric Vehicle Routing Problem with Time Windows and Full
Recharging (E-VRPTW). The instance is defined on a complete directed graph with

* a depot `0`, a set of customers `I` and a set of recharging stations `F`;
* a homogeneous fleet of battery-electric vehicles with load capacity `C`,
  battery capacity `Q`, energy consumption rate `r` (energy per unit distance),
  inverse recharging rate `g` (time per unit of energy) and travel speed `v`;
* for every vertex `i` a time window `[e_i, l_i]` and a service time `s_i`;
  customer demand is `q_i`.

A solution is a set of routes, each starting at the depot at time `e_0` with a
full battery and ending at the depot no later than `l_0`. Each customer is
visited exactly once by exactly one route, and the total demand assigned to a
route does not exceed `C`.

**Energy and recharging.** Driving an arc `(i, j)` consumes `r * d_ij` units of
battery energy, where `d_ij` is the Euclidean distance. The state of charge may
never become negative. When a vehicle visits a station `f` with remaining
energy `y`, it recharges to the full battery capacity `Q`, which takes
`g * (Q - y)` time units:

```
arrival_time + g * (Q - y)   ->   departure_time,   energy = Q
```

Waiting before `e_i` is allowed; arriving after `l_i` (or at the depot after
`l_0`) is infeasible. Travel time equals distance divided by `v` (`v = 1` in the
Schneider benchmark).

**Objective.** The paper's objective is lexicographic: minimise the number of
vehicles first, then the total travelled distance. In the benchmark we follow
the paper's protocol and fix the fleet size to the published best-known vehicle
count `m`, minimising distance. With `--relaxed-fleet K` we instead cap the
fleet at `m + K` and minimise distance only; that diagnostic protocol is
reported separately and always alongside the vehicles actually used.

## 2. Solver overview

`solver.py` implements an energy-aware Adaptive Large Neighbourhood Search
(ALNS) with a fast deterministic route evaluator (`Problem.evaluate`) and an
independent benchmark verifier (`benchmark.verify`).

### 2.1 Evaluation and station insertion

* `Problem.evaluate(route)` runs a forward simulation and returns
  `(feasible, distance, end_time, energy_fail, time_fail, capacity_fail)`.
* When a customer insertion is time- and capacity-feasible but violates the
  battery constraint, `repair_energy` inserts full-charge stations. In fast
  mode it tries the cheapest detours around the failing arc (up to four
  stations per arc), repeating until the route is energy-feasible or no
  progress is possible. `cleanup_stations` removes stations that are not
  needed.
* Evaluations are memoised on the route tuple; route distances, station
  detours and nearest-customer lists are cached as well.

### 2.2 Construction

Five construction families (nine configurations) are tried and the best feasible candidate is kept:

| scheme | description |
|---|---|
| `cw` | Clarke-Wright savings with station-aware feasibility |
| `pack` | packing-style insertion ordered by demand |
| `seq` | sequential nearest-neighbour insertion with farthest / due / random seed order |
| `par` | parallel insertion with due / farthest seed order |
| `parseed` | parallel seeded insertion (one seed per route, then cheapest insertion) |

In fixed-fleet mode the constructor also tries eight compact "exactly `m`"
variants (including sweep-angle / sweep-due / sweep-demand) and a relaxed
`m + 3` construction followed by a fleet squeeze.

### 2.3 ALNS loop

* **Destroy operators (10):** `random`, `worst`, `related` (Shaw),
  `route` (remove one whole route), `routes` (remove two whole routes),
  `station`, `charge`, `sisr` (string removal), `spath` (shortest-path / detour
  removal) and `cluster` (3D k-means cluster removal).
* **Repair operators (4):** `greedy`, `regret2`, `regret3`, `eject`
  (ejection-chain insertion).
* **Acceptance:** simulated annealing on the penalised objective
  `distance + penalty * max(0, routes - m) + 1e6 * (infeasible route present)`;
  the temperature cools geometrically over the time budget.
* **Adaptive weights:** operator weights are updated every 100 iterations with
  `0.8 * old + 0.2 * average_score`.
* **Restart:** after 250 iterations without a new best the incumbent is kicked
  with a random ruin-and-recreate.

### 2.4 Intensification

* **Local search:** intra-route 2-opt (candidate lists optionally screened with
  CUDA through `gpu.py`), customer relocate and Or-opt (segments of 2–3
  customers between routes). With the default `periodic` policy it runs on
  every new global best.
* **Final polish:** local search, inter-route 2-opt*, and exact set
  partitioning over the collected route pool (`scipy.optimize.milp` / HiGHS,
  at most `m` routes). A final fleet squeeze is attempted when the incumbent
  still exceeds the fleet limit.
* **Optional CUDA path:** `--device cuda` uses `torch` only to rank 2-opt
  candidate moves; feasibility is always decided by the CPU evaluator, so the
  CPU and CUDA runs follow the same model.

## 3. Verification

`benchmark.verify` is an independent re-implementation of the route
simulation: it recomputes Euclidean distances, checks fleet size, load, energy
on every leg (including the return leg), arrival times at customers, stations
and depot, and verifies that each customer is served exactly once. A row is
marked feasible only when the verifier reports no errors. The benchmark
summary's `gap_pct` is computed only for verified feasible solutions:

```
gap_pct = 100 * (distance - BKS_distance) / BKS_distance
```

Negative values mean shorter distance than the paper's best-known solution at
the same fleet size (fixed-fleet protocol only).