# PRECISE-EVRP

Energy-aware adaptive large neighbourhood search (ALNS) for the electric vehicle routing problem with time windows and partial recharging (EVRPTW-PR).

- Version: 3.0.0 (2026-12-18), MIT licence
- Author: Yizhuo Wang (王一倬), Henan Agricultural University
- Paper draft: 《带时间窗与部分充电的电动车路径问题：可复现 ALNS 评测与扩展》v1.1

This repository is the public project page. It currently ships citation metadata and the standalone PyVRP seed baseline added in v1.11 (`tools/run_pyvrp_baseline.py`, `results/pyvrp_baseline/summary.md`). The full solver source, results ledger and Word/PDF manuscripts are being prepared for the archival snapshot; a Zenodo DOI is pending and has not been minted, so no placeholder DOI is given.

## Headline results (56 large Schneider instances)

- Free fleet: best-of-4 gap −1.651%, per-seed mean −0.61%, +1.29 vehicles on average (vehicle-count Wilcoxon p=1.2×10⁻⁸; gap-vs-0 p=0.085); same-fleet subset +0.929%.
- Fixed fleet: 47/56 feasible, +2.972% on feasible cases.
- 2⁴ factorial design (56-instance aggregation): only LS (−0.623 pp) and station removal (−0.444 pp) survive Holm correction; LS×SISR −0.974 pp has Holm p=0.063 (suggestive).
- PyVRP standalone seed: 19/56 energy-repairable; on those 19, gap −4.832% with 107 vehicles versus 64 for BKS; ALNS best-of-4 improves it to −6.672% (−1.839 pp, 95% CI [−2.587, −1.091]) with 108 vehicles.

Citation metadata: see `CITATION.cff`.
