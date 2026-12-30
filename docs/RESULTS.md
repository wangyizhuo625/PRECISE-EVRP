# Results

All numbers below are computed from the two benchmark artefacts in
`results/bench/` (JSON + CSV + Markdown, generated 2026-12-30). The gap
reference is always the best-known solution published in Schneider, Stenger &
Goeke (2014), stored in `data/bks_schneider.json`:

```
gap_pct = 100 * (distance - BKS_distance) / BKS_distance
```

Negative values are shorter than the paper's BKS. A row is feasible only if
`benchmark.verify` accepts the solution.

## Run configuration

| item | value |
|---|---|
| instances | 92 (56 large `*_21`, 36 small `*C5/*C10/*C15`) |
| model | full recharging, Euclidean distance, `v = 1` |
| seeds | 1, 2, 3, 4; best row per instance kept |
| large budget | 40 s per seed |
| small budget | 5 s per seed |
| hardware | Windows, 32 logical cores, CPU-only (`--device cpu`) |
| fixed-fleet run | fleet cap = BKS `m` |
| relaxed-fleet run | fleet cap = BKS `m + 4` |

Raw files: `results/bench/fixed_fleet.{json,csv,md}`, `fixed_fleet_raw.csv`,
`fixed_fleet_routes.json` and the corresponding `relaxed_fleet.*` files.

## 1. Fixed fleet — paper protocol (primary)

| class | n | feasible | feasible % | avg gap % | median gap % | max gap % | avg time s |
|---|---|---|---|---|---|---|---|
| C1 | 15 | 11 | 73.33 | 1.800 | 0.811 | 8.896 | 24.58 |
| C2 | 14 | 14 | 100.00 | 0.640 | 0.232 | 3.660 | 25.23 |
| R1 | 18 | 8 | 44.44 | 0.947 | 0.001 | 3.871 | 13.81 |
| R2 | 17 | 11 | 64.71 | 4.157 | 3.619 | 15.053 | 27.47 |
| RC1 | 14 | 7 | 50.00 | 1.237 | 0.000 | 5.051 | 15.07 |
| RC2 | 14 | 11 | 78.57 | 5.148 | 3.422 | 16.890 | 24.26 |
| **large** | **56** | **31** | **55.36** | **3.339** | **3.181** | **13.769** | **40.38** |
| **small** | **36** | **31** | **86.11** | **1.414** | **0.000** | **16.890** | **5.06** |
| **all** | **92** | **62** | **67.39** | **2.377** | **0.872** | **16.890** | **22.72** |

Summary statistics (`avg`/`median`/`max gap`) are over the feasible rows only.
`improved_vs_bks = 0`: no fixed-fleet solution beats the paper's BKS by more
than 0.01% (15 rows are within ±0.01% of BKS because of two-decimal rounding in
the paper table).

### Fixed-fleet infeasible instances (30)

All 30 are fleet-only failures: every returned route is time-, energy- and
load-feasible, but the route count exceeds the BKS fleet. 24 need `m + 1`
vehicles and 6 need `m + 2`.

* **Large (25):** c103_21 (+1), c108_21 (+1), c109_21 (+1), r101_21 (+2),
  r102_21 (+2), r103_21 (+1), r104_21 (+1), r105_21 (+2), r106_21 (+2),
  r107_21 (+1), r109_21 (+2), r110_21 (+2), r112_21 (+1), r201_21 (+1),
  r204_21 (+1), r207_21 (+1), r211_21 (+1), rc101_21 (+1), rc103_21 (+1),
  rc104_21 (+1), rc106_21 (+1), rc107_21 (+1), rc108_21 (+1), rc202_21 (+1),
  rc205_21 (+1).
* **Small (5):** c103C5 (+1), r201C10 (+1), r209C15 (+1), rc108C5 (+1),
  rc201C10 (+1).

Within the 31 feasible small instances, 24 reproduce the CPLEX/BKS distance to
two decimals (`gap % = 0.00`).

## 2. Relaxed fleet — diagnostic only (`m + 4` cap)

| class | n | feasible | avg gap % | median gap % | max gap % | avg vehicles used | avg Δ vehicles vs BKS |
|---|---|---|---|---|---|---|---|
| C1 | 15 | 15 | -1.638 | -1.550 | 2.191 | 8.13 | 0.80 |
| C2 | 14 | 14 | -1.016 | 0.173 | 3.579 | 3.21 | 0.29 |
| R1 | 18 | 18 | 0.144 | 0.000 | 4.703 | 10.67 | 1.11 |
| R2 | 17 | 17 | -3.365 | -2.022 | 6.633 | 3.94 | 1.82 |
| RC1 | 14 | 14 | 1.604 | 1.269 | 6.900 | 9.43 | 0.71 |
| RC2 | 14 | 14 | -9.045 | -8.363 | 5.396 | 4.43 | 2.07 |
| **large** | **56** | **56** | **-1.958** | **-0.476** | **6.900** | **9.46** | **1.59** |
| **small** | **36** | **36** | **-2.443** | **0.000** | **6.633** | **2.50** | **0.47** |
| **all** | **92** | **92** | **-2.148** | **-0.002** | **6.900** | **6.74** | **1.15** |

Vehicle delta distribution over the 92 instances: `0` (31 instances), `+1` (33),
`+2` (14), `+3` (11), `+4` (3).

### How to read the relaxed distance gaps

The average distance gap of −2.148% is **not** achieved at the paper's fleet
size. On the 31 instances where the relaxed run happens to use exactly the BKS
fleet, the average gap is **+0.743%** (large 9 instances: +1.175%; small 22
instances: +0.567%), and none of those rows beats BKS by more than 0.01%.
No same-fleet row improves on BKS beyond rounding noise, so the relaxed
distance gains are attributable to the additional vehicles.

On the 62 instances that are feasible under the fixed-fleet protocol, the
relaxed run reaches an average gap of −1.336% versus +2.377% for the fixed run,
i.e. most of the difference is bought with one to two extra routes.

## 3. Overall reading

* Under the paper's protocol, the solver produces verifier-clean solutions for
  **62/92** instances (31/56 large, 31/36 small) within 4 seeds × 40 s
  (5 s small), and reaches BKS distance exactly (≤0.01%) on all 24 small
  instances noted above. It does **not** reach the paper's fleet size on the
  other 30 instances, so fixed-fleet quality is incomplete; no claim of
  state-of-the-art performance is made.
* The gap to BKS on fixed-fleet feasible rows is 2.377% on average; class R2
  and RC2 have the largest gaps (4.16% and 5.15%), while R1/RC1 medians are
  essentially 0%.
* When extra vehicles are allowed (diagnostic cap `m + 4`), all 92 instances
  are solved and distances drop below BKS on average, but with +1.15 vehicles
  per instance on average; this protocol is therefore not a same-fleet
  comparison and is never reported without its vehicle column.

## 4. Notes and limitations

* The baseline values are transcribed from the paper's Table 4 (large) and
  Table 3 (small). Small-instance BKS distances are rounded to two decimals,
  so gaps of ±0.01% on small instances are rounding noise.
* `gap_pct` is intentionally `null` for infeasible rows; raw solver distances
  remain in the JSON rows but are not comparable to BKS because the fleet
  constraint is violated.
* The recorded runs used seeds 1–4 with wall-clock stopping; re-running on a
  different machine or load may slightly change individual rows. The JSON/CSV
  files are the authoritative record of the reported run.