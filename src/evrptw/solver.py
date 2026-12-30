"""Energy-aware ALNS for the EVRPTW with full recharging.

Model conventions follow Schneider, Stenger & Goeke (2014):
* travel time  = euclidean distance / v   (v = 1 in the benchmark)
* energy use   = r * distance
* full charge  = g * (Q - y)   [time units]   <- y is the energy on arrival
* objective    = total distance, fleet fixed to the published BKS vehicle count
* time windows are hard, waiting is allowed, depot due date is hard

Search design:
* the fleet limit is fixed to the reference m; a solution with m + 1 routes is
  tracked with a large penalty so the search can move towards the target fleet;
* every route is kept time- and energy-feasible at all times; stations are
  inserted by GSI (first failing arc, nearest detour) and pruned when idle;
* destroys: random / worst / Shaw-related / whole-route / station / charge /
  SISR strings / path windows / clusters; repairs: greedy and regret-2/3/eject;
* acceptance: simulated annealing on the penalised objective.
"""

from __future__ import annotations

import math
import random
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

DEPOT_KIND = 0
STATION_KIND = 1
CUSTOMER_KIND = 2

EPS = 1e-7


@dataclass
class Solution:
    routes: list[list[int]]
    distance: float
    feasible: bool
    score: float = 0.0
    fleet_excess: int = 0
    details: dict = field(default_factory=dict)

    def copy(self) -> Solution:
        return Solution(
            [list(r) for r in self.routes],
            self.distance,
            self.feasible,
            self.score,
            self.fleet_excess,
            dict(self.details),
        )


class Problem:
    """Fast EVRPTW evaluator built from a parsed Instance."""

    def __init__(
        self,
        instance,
        charge_mode: str = "full",
        partial_margin: float = 0.0,
        device: str = "cpu",
        charge_ratio: float = 0.0,
        load_factor: float = 0.0,
        queue: bool = False,
        station_capacity: int = 2,
        td_speed: tuple[float, float, float] | None = None,
        td_breaks: tuple[float, float] = (0.30, 0.65),
        queue_waits: dict[int, float] | None = None,
    ):
        self.instance = instance
        self.charge_ratio = float(charge_ratio)
        self.load_factor = float(load_factor)
        self.queue = bool(queue)
        self.station_capacity = int(station_capacity)
        nodes = instance.nodes
        self.n = len(nodes)
        self.kind = [
            0 if nd.type == "d" else (1 if nd.type == "f" else 2) for nd in nodes
        ]
        self.demand = [float(nd.demand) for nd in nodes]
        self.ready = [float(nd.ready_time) for nd in nodes]
        self.due = [float(nd.due_date) for nd in nodes]
        self.service = [float(nd.service_time) for nd in nodes]

        xs = [float(nd.x) for nd in nodes]
        ys = [float(nd.y) for nd in nodes]
        # A real-road-network instance carries an explicit all-pairs distance /
        # travel-time matrix (``instance.distance_matrix``); geometric
        # instances keep the Euclidean metric of the Schroeder benchmark.
        matrix = getattr(instance, "distance_matrix", None)
        if matrix is not None:
            if len(matrix) != self.n or any(len(r) != self.n for r in matrix):
                raise ValueError("distance_matrix does not match the node count")
            dist = [[float(v) for v in row] for row in matrix]
        else:
            dist = [[0.0] * self.n for _ in range(self.n)]
            for i in range(self.n):
                xi, yi = xs[i], ys[i]
                row = dist[i]
                for j in range(i + 1, self.n):
                    value = math.hypot(xi - xs[j], yi - ys[j])
                    row[j] = value
                    dist[j][i] = value
        self.D = dist
        self.xs = xs
        self.ys = ys

        self.depot = instance.node_index(instance.depot.id)
        self.stations = [i for i in range(self.n) if self.kind[i] == STATION_KIND]
        self.customers = [i for i in range(self.n) if self.kind[i] == CUSTOMER_KIND]
        vehicle = instance.vehicle
        self.Q = float(vehicle.battery_capacity)
        self.C = float(vehicle.load_capacity)
        self.r = float(vehicle.consumption_rate)
        self.g = float(vehicle.inverse_recharge_rate)
        self.v = float(vehicle.velocity)
        self.depot_due = self.due[self.depot]
        self.depot_ready = self.ready[self.depot]
        self.charge_mode = charge_mode
        self.partial_margin = float(partial_margin)
        # Time-dependent speeds: piecewise-constant speed regimes over the
        # horizon, switched at ``td_breaks`` (fractions of the depot due date).
        # Any number >= 1 of regimes is supported (3 by default: off-peak /
        # peak / off-peak).  ``None`` keeps the classic travel time =
        # distance / v, so every established result reproduces bit for bit.
        self.td_speed = None if td_speed is None else tuple(float(x) for x in td_speed)
        self.td_breaks = tuple(float(x) for x in td_breaks)
        self.td_h1 = self.depot_due * self.td_breaks[0]
        self.td_h2 = self.depot_due * self.td_breaks[1]
        self.queue_wait = {}
        if queue_waits is not None:
            # externally supplied per-station expected waits (optional diagnostic
            # extension; implies queueing is active)
            self.queue = True
            self.queue_wait = {int(k): float(v) for k, v in queue_waits.items() if v}
        elif self.queue:
            from src.evrptw.queue_model import station_waits

            self.queue_wait = station_waits(
                self.D,
                self.customers,
                self.stations,
                self.g,
                self.Q,
                self.depot_due,
                capacity=self.station_capacity,
            )
        self.gpu = None
        if device == "cuda":
            try:
                from src.evrptw.gpu import GPUKernel, cuda_available

                if cuda_available():
                    self.gpu = GPUKernel(dist, self.depot)
            except Exception:  # noqa: BLE001 - optional CUDA path must fail soft
                self.gpu = None
        # --- evaluation-cost layer (pure memoisation, semantics unchanged) ----
        # Every candidate route is evaluated many times (greedy insertion tries
        # the same arcs in consecutive iterations, regret rebuilds the same
        # route rows, the acceptance test re-scores an unchanged candidate).
        # Caching the pure function route -> (feasible, distance, ...) removes
        # that duplicated work without touching the search trajectory.
        self._eval_cache: dict[tuple, tuple] = {}
        self._dist_cache: dict[tuple, float] = {}
        self.eval_calls = 0
        self.eval_cache_hits = 0
        # spatial index (lazy numpy views + neighbour lists, see _build_index)
        self._D_np = None
        self._station_idx_np = None
        self._customer_idx_np = None
        self._detour_cache: dict[tuple[int, int, int], list[int]] = {}
        self._neighbors: dict[int, list[int]] = {}
        self._index_ready = False

    # ------------------------------------------------------------------ basics
    def advance_td(self, t: float, leg: float) -> float:
        """Arrival clock time after covering ``leg`` distance from time ``t``.

        Piecewise-constant speed regimes only; used exclusively when
        ``td_speed`` is set (otherwise the caller adds ``leg`` directly).
        Supports any number of regimes: regime ``k`` covers the horizon
        interval between ``td_breaks[k-1]`` and ``td_breaks[k]`` (both as
        fractions of the depot due date), the first and last regimes extending
        to -inf / +inf.
        """
        sp = self.td_speed
        n_reg = len(sp)
        if n_reg == 3 and len(self.td_breaks) == 2:
            h1 = self.td_h1
            h2 = self.td_h2
            end = t
            remaining = leg
            for _ in range(4):
                if remaining <= 1e-12:
                    return end
                if end < h1:
                    speed = sp[0]
                    span = h1 - end
                elif end < h2:
                    speed = sp[1]
                    span = h2 - end
                else:
                    return end + remaining / sp[2]
                covered = span * speed
                if covered >= remaining:
                    return end + remaining / speed
                remaining -= covered
                end += span
            return end + remaining / self.v
        end = t
        remaining = leg
        for k in range(n_reg):
            if k < n_reg - 1:
                hi = self.depot_due * self.td_breaks[k]
            else:
                hi = math.inf
            if end >= hi:
                continue
            speed = sp[k]
            if hi == math.inf:
                return end + remaining / speed
            span = hi - end
            covered = span * speed
            if covered >= remaining:
                return end + remaining / speed
            remaining -= covered
            end = hi
            if remaining <= 1e-12:
                return end
        return end

    def route_distance(self, route) -> float:
        key = tuple(route)
        hit = self._dist_cache.get(key)
        if hit is not None:
            return hit
        dist = self.D
        total = 0.0
        prev = self.depot
        for node in key:
            total += dist[prev][node]
            prev = node
        value = total + dist[prev][self.depot]
        if len(self._dist_cache) >= 250000:
            self._dist_cache.clear()
        self._dist_cache[key] = value
        return value

    def _rate(self, load: float) -> float:
        """Instantaneous energy rate r(load) = r0 * (1 + beta * load / C)."""
        if self.load_factor <= 0.0:
            return self.r
        return self.r * (1.0 + self.load_factor * load / max(self.C, 1e-9))

    def evaluate(self, route):
        """Memoised wrapper around ``_evaluate`` (see there for the kernel).

        Routes are tuples of node indices and every problem knob is fixed after
        construction, so the tuple -> result mapping is a pure function.  The
        cache turns the many *repeated* looks at the same candidate route
        (greedy insertion retries, regret rows rebuilt on the next iteration,
        the acceptance re-score, the final polish) into a dict hit.
        """
        key = tuple(route)
        hit = self._eval_cache.get(key)
        if hit is not None:
            self.eval_cache_hits += 1
            return hit
        self.eval_calls += 1
        result = self._evaluate(key)
        if len(self._eval_cache) >= 300000:
            self._eval_cache.clear()
        self._eval_cache[key] = result
        return result

    def _evaluate(self, route):
        """One forward pass.

        Returns (feasible, distance, end_time, efail, tfail, cfail): the three
        *fail indices* point at the first violated stop (-1 when feasible).

        The energy needed between a stop and the next station (or the depot)
        is precomputed once in a backward pass, so a route with k station
        visits costs O(len(route)) instead of O(k * len(route)); the values are
        identical to ``_energy_to_next_stop``.
        """
        dist = self.D
        kind = self.kind
        ready = self.ready
        due = self.due
        service = self.service
        demand = self.demand
        r = self.r
        Q = self.Q
        g = self.g
        depot = self.depot
        length = len(route)

        load = 0.0
        for node in route:
            if kind[node] == CUSTOMER_KIND:
                load += demand[node]
        cfail = 0 if load > self.C + EPS else -1
        remaining = load
        lf = self.load_factor
        cap = max(self.C, 1e-9)
        full = self.charge_mode == "full"
        need = None
        if not full and length:
            # remaining load carried on the leg leaving position i
            rem_after = [0.0] * length
            rem = load
            for i in range(length):
                node = route[i]
                if kind[node] == CUSTOMER_KIND:
                    rem -= demand[node]
                rem_after[i] = rem
            need = [0.0] * length
            acc = 0.0
            for i in range(length - 1, -1, -1):
                nxt = route[i + 1] if i + 1 < length else depot
                rate_i = r if lf <= 0.0 else r * (1.0 + lf * rem_after[i] / cap)
                leg_i = dist[route[i]][nxt]
                if i + 1 < length and kind[route[i + 1]] == STATION_KIND:
                    acc = rate_i * leg_i
                else:
                    acc = rate_i * leg_i + acc
                need[i] = acc
            margin = 1.0 + self.partial_margin
            charge_floor = self.charge_ratio * Q

        t = 0.0
        energy = Q
        total = 0.0
        prev = depot
        efail = -1
        tfail = -1
        td = self.td_speed
        for i in range(length):
            node = route[i]
            leg = dist[prev][node]
            total += leg
            if td is None:
                t += leg
            else:
                t = self.advance_td(t, leg)
            energy -= (r if lf <= 0.0 else r * (1.0 + lf * remaining / cap)) * leg
            if energy < -EPS:
                if efail < 0:
                    efail = i
                energy = 0.0
            k = kind[node]
            if k == CUSTOMER_KIND:
                t = max(t, ready[node])
                if t > due[node] + EPS and tfail < 0:
                    tfail = i
                t += service[node]
                remaining -= demand[node]
            elif k == STATION_KIND:
                t += self.queue_wait.get(node, 0.0)
                if t > due[node] + EPS and tfail < 0:
                    tfail = i
                if full:
                    t += g * (Q - energy)
                    energy = Q
                else:
                    target = energy + need[i] * margin
                    if charge_floor > 0.0 and target < charge_floor:
                        target = charge_floor
                    target = min(target, Q)
                    t += g * (target - energy)
                    energy = target
            prev = node
        leg = dist[prev][depot]
        total += leg
        if td is None:
            t += leg
        else:
            t = self.advance_td(t, leg)
        energy -= (r if lf <= 0.0 else r * (1.0 + lf * remaining / cap)) * leg
        if energy < -EPS and efail < 0:
            efail = length
        if t > self.depot_due + EPS and tfail < 0:
            tfail = length
        feasible = efail < 0 and tfail < 0 and cfail < 0
        return (feasible, total, t, efail, tfail, cfail)

    def _charge_target(self, route, station_pos: int, energy: float) -> float:
        """Single source of truth for the post-charge state of charge.

        Both the feasibility evaluator, the repair penalty score and the
        station-level diagnostics call this helper, so a partial charge can
        never be modelled with three different targets.
        """
        if self.charge_mode == "full":
            return self.Q
        need = self._energy_to_next_stop(route, station_pos)
        target = energy + need * (1.0 + self.partial_margin)
        if self.charge_ratio > 0.0:
            target = max(target, self.charge_ratio * self.Q)
        return min(self.Q, target)

    def _energy_to_next_stop(self, route, index: int) -> float:
        dist = self.D
        demand = self.demand
        kind = self.kind
        remaining = 0.0
        for node in route[index + 1:]:
            if kind[node] == CUSTOMER_KIND:
                remaining += demand[node]
        prev = route[index]
        need = 0.0
        for node in route[index + 1:]:
            need += self._rate(remaining) * dist[prev][node]
            if kind[node] == STATION_KIND:
                return need
            if kind[node] == CUSTOMER_KIND:
                remaining -= demand[node]
            prev = node
        return need + self._rate(remaining) * dist[prev][self.depot]

    def station_levels(self, route):
        dist = self.D
        kind = self.kind
        demand = self.demand
        Q = self.Q
        energy = Q
        remaining = sum(demand[n] for n in route if kind[n] == CUSTOMER_KIND)
        prev = self.depot
        levels = []
        for pos, node in enumerate(route):
            energy -= self._rate(remaining) * dist[prev][node]
            energy = max(energy, 0.0)
            if kind[node] == STATION_KIND:
                levels.append((pos, node, energy / Q))
                energy = self._charge_target(route, pos, energy)
            elif kind[node] == CUSTOMER_KIND:
                remaining -= demand[node]
            prev = node
        return levels

    # ------------------------------------------------------------- feasibility
    def _violation(self, route) -> float:
        """Combined energy-deficit + lateness measure (lower is better)."""
        dist = self.D
        kind = self.kind
        t = 0.0
        energy = self.Q
        deficit = 0.0
        late = 0.0
        remaining = sum(self.demand[n] for n in route if kind[n] == CUSTOMER_KIND)
        prev = self.depot
        td = self.td_speed
        for index, node in enumerate(route):
            leg = dist[prev][node]
            if td is None:
                t += leg
            else:
                t = self.advance_td(t, leg)
            energy -= self._rate(remaining) * leg
            if energy < -EPS:
                deficit += -energy
                energy = 0.0
            k = kind[node]
            if k == CUSTOMER_KIND:
                t = max(t, self.ready[node])
                if t > self.due[node]:
                    late += t - self.due[node]
                t += self.service[node]
                remaining -= self.demand[node]
            elif k == STATION_KIND:
                t += self.queue_wait.get(node, 0.0)
                if t > self.due[node]:
                    late += t - self.due[node]
                if self.charge_mode == "full":
                    t += self.g * (self.Q - energy)
                    energy = self.Q
                else:
                    target = self._charge_target(route, index, energy)
                    t += self.g * (target - energy)
                    energy = target
            prev = node
        leg = dist[prev][self.depot]
        if td is None:
            t += leg
        else:
            t = self.advance_td(t, leg)
        energy -= self._rate(remaining) * leg
        if energy < -EPS:
            deficit += -energy
        if t > self.depot_due:
            late += t - self.depot_due
        return deficit + self.r * late

    def repair_energy(self, route, thorough: bool = False):
        """Insert stations until the route is energy feasible.

        Fast mode (default) probes the cheapest detours near the failing stop —
        it is called inside every insertion evaluation, so it must stay cheap.
        Thorough mode scans all stations and all positions, guided by a
        combined energy/lateness penalty (used for seed repair).
        """
        if not thorough:
            return self._repair_energy_fast(route)
        for _ in range(10):
            _, _, _, efail, _, _ = self.evaluate(route)
            if efail < 0:
                return route
            base = self._violation(route)
            best_trial = None
            best_score = base - 1e-6
            length = len(route)
            for pos in range(length + 1):
                for station in self.stations:
                    if station in route:
                        continue
                    trial = route[:pos] + [station] + route[pos:]
                    ok, _, _, _, _, cfail2 = self.evaluate(trial)
                    if ok:
                        return trial
                    if cfail2 >= 0:
                        continue
                    score = self._violation(trial)
                    if score < best_score:
                        best_score = score
                        best_trial = trial
            if best_trial is None:
                return None
            route = best_trial
        return route if self.evaluate(route)[0] else None

    def _repair_energy_fast(self, route):
        for _ in range(8):
            _, _, _, efail, _, _ = self.evaluate(route)
            if efail < 0:
                return route
            k = efail
            best_trial = None
            best_progress = k
            for pos in range(min(k, len(route)), -1, -1):
                prev = route[pos - 1] if pos > 0 else self.depot
                nxt = route[pos] if pos < len(route) else self.depot
                shift = 1 if pos <= k else 0
                for station in self._stations_by_detour(prev, nxt, limit=4):
                    if station in route:
                        continue
                    trial = route[:pos] + [station] + route[pos:]
                    ok, _, _, efail2, tfail2, cfail2 = self.evaluate(trial)
                    if ok:
                        return trial
                    if cfail2 >= 0:
                        continue
                    if tfail2 < 0 and efail2 >= 0 and efail2 - shift > best_progress:
                        best_progress = efail2 - shift
                        best_trial = trial
            if best_trial is None:
                return None
            route = best_trial
        return route if self.evaluate(route)[0] else None

    def _stations_by_detour(self, prev: int, nxt: int, limit: int = 6):
        """Cheapest station detours for the arc (prev -> nxt).

        Backed by the spatial index: every station is scored in one vectorised
        row operation (numpy argpartition) and the result is cached per arc,
        because the same arcs recur across insertion attempts.  Ties break on
        the station index exactly as the previous ``list.sort()`` did.
        """
        key = (prev, nxt, limit)
        hit = self._detour_cache.get(key)
        if hit is not None:
            return hit
        st = self.stations
        if not st:
            return []
        base = self.D[prev][nxt]
        if len(st) <= limit:
            scored = sorted((self.D[prev][s] + self.D[s][nxt] - base, s) for s in st)
            out = [s for _, s in scored]
        else:
            if self._D_np is None:
                self._build_index()
            Dn = self._D_np
            arr = Dn[prev, self._station_idx_np] + Dn[self._station_idx_np, nxt] - base
            # stable sort on the station-ordered array == the old tuple sort
            # (detour, station), so ties break on the station index as before
            order = np.argsort(arr, kind="stable")[:limit]
            out = [st[int(j)] for j in order]
        if len(self._detour_cache) >= 80000:
            self._detour_cache.clear()
        self._detour_cache[key] = out
        return out

    # ------------------------------------------------------------ spatial index
    def _build_index(self):
        if self._index_ready:
            return
        self._D_np = np.asarray(self.D, dtype=np.float64)
        self._station_idx_np = np.asarray(self.stations, dtype=np.int64)
        self._customer_idx_np = np.asarray(self.customers, dtype=np.int64)
        self._index_ready = True

    def neighbors(self, node: int, k: int = 24) -> list[int]:
        """The ``k`` nearest customers to ``node`` (lazy, cached per node).

        Used by the destroy operators that need a spatial neighbourhood
        (related / cluster / SISR strings): one argsort of a distance row
        replaces scanning every routed customer in Python.
        """
        lst = self._neighbors.get(node)
        if lst is None:
            if self._D_np is None:
                self._build_index()
            d = self._D_np[node, self._customer_idx_np]
            kk = min(k, len(self.customers))
            part = np.argpartition(d, kk - 1)[:kk] if kk < len(self.customers) else np.arange(len(self.customers))
            part = part[np.argsort(d[part])]
            lst = [int(self._customer_idx_np[j]) for j in part]
            self._neighbors[node] = lst
        return lst

    def cleanup_stations(self, route):
        changed = True
        while changed:
            changed = False
            for pos, node in enumerate(route):
                if self.kind[node] != STATION_KIND:
                    continue
                trial = route[:pos] + route[pos + 1:]
                if self.evaluate(trial)[0]:
                    route = trial
                    changed = True
                    break
        return route

    # ---------------------------------------------------------------- insertion
    def insertion_gains(self, route, customer: int, topk: int = 8):
        """Cheapest insertion positions.

        Deliberately CPU-only: it is called millions of times on tiny routes,
        where a host<->device round-trip costs far more than the Python loop.
        CUDA is reserved for the batched 2-opt screening below.
        """
        dist = self.D
        length = len(route)
        out = []
        prev = self.depot
        for pos in range(length + 1):
            nxt = route[pos] if pos < length else self.depot
            out.append((dist[prev][customer] + dist[customer][nxt] - dist[prev][nxt], pos))
            prev = nxt
        out.sort()
        return out[:topk]

    def two_opt_gains(self, route, topk: int = 8):
        """Reversal gains (positive = improvement), screened on GPU when available."""
        if self.gpu is not None and len(route) >= 12:
            return self.gpu.two_opt_gains(route, topk)
        return self._two_opt_gains_cpu(route, topk)

    def _two_opt_gains_cpu(self, route, topk: int = 8):
        dist = self.D
        length = len(route)
        seq = [self.depot] + list(route) + [self.depot]
        gains = []
        for i in range(1, length):
            for j in range(i + 1, length + 1):
                a, b, c, d = seq[i - 1], seq[i], seq[j], seq[j + 1]
                gains.append((dist[a][b] + dist[c][d] - dist[a][c] - dist[b][d], i, j))
        gains.sort(key=lambda item: item[0], reverse=True)
        return gains[:topk]

    def two_opt_gains_multi(self, routes, topk: int = 4):
        """Batched 2-opt screening for every route (GPU) or a CPU fallback."""
        if self.gpu is not None and len(routes) >= 1:
            return self.gpu.two_opt_gains_multi(routes, topk)
        return [self._two_opt_gains_cpu(route, topk) for route in routes]

    def best_insertion(self, route, customer: int, max_positions: int = 8):
        """Cheapest feasible insertion; only the cheapest arcs are evaluated."""
        for _, pos in self.insertion_gains(route, customer, max_positions):
            trial = route[:pos] + [customer] + route[pos:]
            ok, cost, _, efail, tfail, cfail = self.evaluate(trial)
            if ok:
                return trial, cost
            if cfail >= 0 or tfail >= 0:
                continue
            if efail >= 0:
                repaired = self.repair_energy(trial)
                if repaired is not None:
                    return repaired, self.route_distance(repaired)
        return None


class ALNS:
    """Adaptive large neighbourhood search with a soft fleet constraint."""

    DESTROYS = (
        "random",
        "worst",
        "related",
        "route",
        "routes",
        "station",
        "charge",
        "sisr",
        "spath",
        "cluster",
    )
    REPAIRS = ("greedy", "regret2", "regret3", "eject")

    def __init__(
        self,
        problem: Problem,
        vehicles: int,
        seed: int = 0,
        time_limit: float = 20.0,
        max_iters: int | None = None,
        verbose: bool = False,
        extra_routes: int = 3,
        penalty: float = 1000.0,
        fleet_free: bool = True,
        vehicle_weight: float = 0.0,
        trace: list | None = None,
        restart_patience: int = 250,
        repair_noise: float = 0.0,
        use_cw: bool = True,
        use_sisr: bool = True,
        use_station_ops: bool = True,
        use_pool: bool = True,
        use_spp: bool = True,
        use_ls: bool = True,
        use_reward: bool = True,
        use_spath: bool = True,
        use_cluster: bool = True,
        ls_policy: str = "periodic",
        ls_stagnation: int = 120,
        ls_cooldown: float = 0.5,
        batch_destroy: int = 1,
    ):
        self.p = problem
        self.trace = trace
        self.m = int(vehicles)
        self.soft_cap = self.m + int(extra_routes)
        self.penalty = 0.0 if fleet_free else float(penalty)
        self.fleet_free = fleet_free
        self.vehicle_weight = float(vehicle_weight)
        self.rng = random.Random(seed)
        self.time_limit = float(time_limit)
        self.max_iters = max_iters
        self.verbose = verbose
        self.pool: dict[frozenset[int], list[int]] = {}
        # --- paper-grade switches (also used by the component ablation) ---
        self.restart_patience = max(0, int(restart_patience))
        self.repair_noise = max(0.0, float(repair_noise))
        self.use_cw = bool(use_cw)
        self.use_pool = bool(use_pool)
        self.use_spp = bool(use_spp)
        self.use_ls = bool(use_ls)
        self.use_reward = bool(use_reward)
        # --- local-search policy (method 1: stagnation-triggered LS) --------
        #   periodic   : LS on every new global best (legacy behaviour)
        #   stagnation : LS only after ``ls_stagnation`` proposals without a
        #                new global best (the "adaptive" arm)
        #   none       : no local search at all (``use_ls=False``)
        policy = str(ls_policy or "periodic").strip().lower()
        if policy in ("adaptive", "stagnation", "stag", "stagnation_ls"):
            policy = "stagnation"
        elif policy in ("off", "none", "false"):
            policy = "none"
        else:
            policy = "periodic"
        if not self.use_ls:
            policy = "none"
        self.ls_policy = policy
        self.ls_stagnation = max(1, int(ls_stagnation))
        self.ls_cooldown = max(0.0, float(ls_cooldown))
        self.batch_destroy = max(1, int(batch_destroy))
        self.ls_calls = 0
        self.ls_time = 0.0
        self.ls_triggers = 0
        self.ls_trigger_gain = 0.0
        self.ls_final_gain = 0.0
        destroys = list(self.DESTROYS)
        if not use_sisr and "sisr" in destroys:
            destroys.remove("sisr")
        if not use_spath and "spath" in destroys:
            destroys.remove("spath")
        if not use_cluster and "cluster" in destroys:
            destroys.remove("cluster")
        if not use_station_ops:
            destroys = [name for name in destroys if name not in ("station", "charge")]
        self.destroys = tuple(destroys)

    # ------------------------------------------------------------------ driver
    def solve(self) -> Solution | None:
        start = time.perf_counter()
        routes = self.construct()
        if routes is None:
            return None
        self._remember(routes)
        if not self.fleet_free:
            routes = self._squeeze_fleet(routes, deadline=start + 0.35 * self.time_limit)
        large = len(self.p.customers) >= 150
        if self.ls_policy != "none":
            self._ls(
                routes,
                rounds=1 if large else 2,
                max_moves=60 if large else 400,
                deadline=start + 0.25 * self.time_limit,
            )
        current = self._make_solution(routes)
        best_feasible = current.copy() if current.feasible else None
        best_any = current.copy()

        weights = {name: 1.0 for name in self.destroys + self.REPAIRS}
        scores = {name: 0.0 for name in weights}
        uses = {name: 0 for name in weights}
        segment = 0
        restarts = 0
        last_improve_it = 0
        last_ls = time.perf_counter()
        last_ls_it = 0
        t0 = max(1e-6, 0.010 * max(current.distance, 1.0))
        t_end = max(1e-6, 0.0002 * max(current.distance, 1.0))
        iterations = self.max_iters or 100000
        it = 0
        n_customers = len(self.p.customers)
        q_max = max(6, min(40, int(0.40 * n_customers)))
        # "parallel destroy": on large instances every tick evaluates a batch of
        # independent ruin-and-recreate proposals from the same incumbent and
        # only accepts the best one.  Each proposal still counts as one
        # iteration, so iteration counters stay comparable with batch=1.
        batch = self.batch_destroy if n_customers >= 300 else 1
        ls_window = 0.90 * self.time_limit

        while it < iterations:
            elapsed = time.perf_counter() - start
            if elapsed > self.time_limit:
                break
            progress = min(1.0, elapsed / max(self.time_limit, 1e-9))
            temperature = t0 * ((t_end / t0) ** progress)

            chosen = None
            n_try = batch if it + batch <= iterations else 1
            for _ in range(n_try):
                it += 1
                destroy = self._pick(weights, self.destroys)
                repair = self._pick(weights, self.REPAIRS)
                q = self.rng.randint(4, q_max)
                outcome = self._destroy(current.routes, q, destroy)
                if outcome is None:
                    uses[destroy] += 1
                    continue
                partial, removed = outcome
                new_routes = self._repair(partial, removed, repair)
                if new_routes is None:
                    uses[destroy] += 1
                    uses[repair] += 1
                    continue
                new_routes = self._tidy(new_routes)
                candidate = self._make_solution(new_routes)
                uses[destroy] += 1
                uses[repair] += 1
                if chosen is None or candidate.score < chosen[0].score - 1e-9:
                    chosen = (candidate, destroy, repair)
            if chosen is None:
                continue
            candidate, destroy, repair = chosen

            delta = candidate.score - current.score
            improved = delta < -1e-9
            accepted = improved or (
                delta > 0 and self.rng.random() < math.exp(-delta / max(temperature, 1e-9))
            )
            if accepted:
                current = candidate
            if candidate.score < best_any.score - 1e-9:
                best_any = candidate.copy()
            is_new_best = candidate.feasible and (
                best_feasible is None or candidate.score < best_feasible.score - 1e-9
            )
            if is_new_best:
                best_feasible = candidate.copy()
                last_improve_it = it
                self._remember(candidate.routes)

            # ---- local-search policy -------------------------------------
            # periodic   : legacy — polish on every new global best
            # stagnation : only when the search has stalled for
            #              ``ls_stagnation`` proposals (and not more often)
            want_ls = False
            if self.ls_policy == "periodic":
                want_ls = is_new_best and (0.12 * self.time_limit < elapsed < 0.85 * self.time_limit)
            elif self.ls_policy == "stagnation":
                stalled = it - last_improve_it
                want_ls = (
                    best_feasible is not None
                    and stalled >= self.ls_stagnation
                    and it - last_ls_it >= self.ls_stagnation
                    and elapsed < ls_window
                )
            if want_ls:
                now = time.perf_counter()
                cooldown = 1.0 if self.ls_policy == "periodic" else self.ls_cooldown
                if now - last_ls >= cooldown:
                    last_ls = now
                    last_ls_it = it
                    before = best_feasible.score
                    polished_routes = [list(r) for r in best_feasible.routes]
                    self._ls(
                        polished_routes,
                        rounds=1,
                        max_moves=20 if n_customers >= 150 else 120,
                        deadline=start + 1.02 * self.time_limit,
                    )
                    self.ls_triggers += 1
                    polished = self._make_solution(self._tidy(polished_routes))
                    if polished.feasible and polished.score < best_feasible.score - 1e-9:
                        best_feasible = polished
                        current = polished.copy()
                        self._remember(polished.routes)
                        last_improve_it = it
                        self.ls_trigger_gain += before - polished.score
            if self.use_reward and is_new_best:
                scores[destroy] += 3.0
                scores[repair] += 3.0
            elif improved:
                scores[destroy] += 1.0
                scores[repair] += 1.0

            # Stagnation restart: return to the incumbent and kick it with a
            # random ruin-recreate so the acceptance temperature is not the only
            # diversification mechanism.
            if self.restart_patience and it - last_improve_it >= self.restart_patience:
                restarts += 1
                last_improve_it = it
                if best_feasible is not None:
                    current = best_feasible.copy()
                    kick_q = max(4, min(20, int(0.12 * n_customers)))
                    outcome = self._destroy(current.routes, kick_q, "random")
                    if outcome is not None:
                        partial, removed = outcome
                        kicked = self._repair(partial, removed, "regret2")
                        if kicked is not None:
                            trial = self._make_solution(self._tidy(kicked))
                            if trial.feasible:
                                current = trial
            if self.trace is not None and it % 50 == 0:
                self.trace.append(
                    (
                        round(elapsed, 3),
                        None if best_feasible is None else round(best_feasible.distance, 3),
                        round(current.distance, 3),
                    )
                )

            segment += 1
            if segment >= 100:
                for name, weight in weights.items():
                    if uses[name]:
                        weights[name] = max(
                            0.1, 0.8 * weight + 0.2 * (scores[name] / uses[name])
                        )
                    scores[name] = 0.0
                    uses[name] = 0
                segment = 0

        final = best_feasible if best_feasible is not None else best_any
        # intensification: inter-route 2-opt*, migration, then fleet squeeze.
        # Every step is deadline-bounded by ``hard_deadline``: on 1000-customer
        # instances the old un-bounded polish used to run 2-3x past the budget.
        hard_deadline = start + self.time_limit * 1.15
        routes = [list(r) for r in final.routes]
        large = n_customers >= 150
        if self.ls_policy != "none":
            before_final = final.score
            self._ls(
                routes, rounds=1 if large else 2, max_moves=80 if large else 400,
                deadline=hard_deadline,
            )
            if len(routes) > 1 and time.perf_counter() < hard_deadline:
                self.two_opt_star(routes, moves=3 if large else 8, deadline=hard_deadline)
                self._ls(
                    routes, rounds=1, max_moves=40 if large else 200,
                    deadline=hard_deadline,
                )
            polished = self._make_solution(self._tidy(routes))
            if polished.score < final.score - 1e-9:
                final = polished
                self.ls_final_gain += before_final - polished.score
        pooled = None
        if self.use_spp:
            # Exact set-partitioning over the route pool. The greedy cover is a
            # useful heuristic but misses m-route covers whenever the cheapest
            # per-customer ratio ordering is wrong; HiGHS solves the 0/1 cover
            # exactly (or returns its best incumbent on timeout).
            partitioned = self._pool_partition(
                final.routes,
                deadline=min(hard_deadline, time.perf_counter() + 0.15 * self.time_limit),
            )
            if (
                partitioned is not None
                and partitioned.feasible
                and partitioned.score < final.score - 1e-9
            ):
                final = partitioned
        if self.use_pool and time.perf_counter() < hard_deadline:
            pooled = self._pool_cover(
                final.routes,
                deadline=min(hard_deadline, time.perf_counter() + 0.12 * self.time_limit),
            )
        if pooled is not None and pooled.score < final.score - 1e-9:
            final = pooled
            routes = [list(r) for r in final.routes]
            if self.ls_policy != "none" and time.perf_counter() < hard_deadline:
                self._ls(routes, rounds=1, max_moves=200, deadline=hard_deadline)
                polished = self._make_solution(self._tidy(routes))
                if polished.score < final.score - 1e-9:
                    final = polished
        # last chance: squeeze the fleet on the final solution
        if (not self.fleet_free) and final.fleet_excess > 0:
            squeezed = self._squeeze_fleet(
                [list(r) for r in final.routes],
                deadline=time.perf_counter() + 0.2 * self.time_limit,
            )
            if squeezed is not None and len(squeezed) <= self.m:
                final = self._make_solution(squeezed)
        final.details = {
            "iterations": it,
            "fleet_excess": final.fleet_excess,
            "wall_time": time.perf_counter() - start,
            "restarts": restarts,
            "ls_policy": self.ls_policy,
            "ls_calls": self.ls_calls,
            "ls_time": round(self.ls_time, 4),
            "ls_triggers": self.ls_triggers,
            "ls_trigger_gain": round(self.ls_trigger_gain, 4),
            "ls_final_gain": round(self.ls_final_gain, 4),
            "batch_destroy": batch,
            "eval_calls": self.p.eval_calls,
            "eval_cache_hits": self.p.eval_cache_hits,
        }
        if self.trace is not None:
            self.trace.append(
                (
                    round(time.perf_counter() - start, 3),
                    round(final.distance, 3),
                    round(final.distance, 3),
                )
            )
        if self.verbose:
            print(
                f"  it={it} dist={final.distance:.2f} excess={final.fleet_excess} "
                f"t={time.perf_counter() - start:.1f}s"
            )
        return final

    def _ls(self, routes, rounds: int = 1, max_moves: int = 120, deadline: float | None = None):
        """Timed, deadline-aware wrapper around :meth:`local_search`."""
        t0 = time.perf_counter()
        self.local_search(routes, rounds=rounds, max_moves=max_moves, deadline=deadline)
        self.ls_time += time.perf_counter() - t0
        self.ls_calls += 1

    def _pick(self, weights, names):
        total = sum(weights[name] for name in names)
        value = self.rng.random() * total
        acc = 0.0
        for name in names:
            acc += weights[name]
            if value <= acc:
                return name
        return names[-1]

    # -------------------------------------------------------------- construction
    def construct(self):
        p = self.p
        best = None
        construct_deadline = time.perf_counter() + 0.28 * self.time_limit
        self._construct_deadline = construct_deadline

        def value_of(routes):
            """Feasibility-first construction score.

            A late-but-short partition must never outrank a feasible one: for
            tight R2/RC2 instances that single wrong pick left the ALNS starting
            from an infeasible basin it could not escape.
            """
            cost = sum(p.route_distance(r) for r in routes)
            excess = max(0, len(routes) - self.m)
            ok = all(p.evaluate(r)[0] for r in routes)
            return cost + self.penalty * excess + (0.0 if ok else 1e6)

        # Large-instance mode: the ejection-chain constructors are cubic in the
        # customer count and dominate the budget at n >= 150. Keep the linear
        # sweep constructor only.
        large_mode = len(p.customers) >= 150
        schemes = [
            ("cw", "dummy"),
            ("pack", "dummy"),
            ("seq", "farthest"),
            ("parseed", "due"),
            ("seq", "due"),
            ("par", "due"),
            ("parseed", "farthest"),
            ("par", "farthest"),
            ("seq", "random"),
        ]
        if large_mode:
            schemes = [("sweep", "angle")]
        if not self.use_cw:
            schemes = [item for item in schemes if item[0] != "cw"]
        for kind, rule in schemes:
            if kind == "cw":
                routes, pending = self._cw_seed(deadline=construct_deadline)
            elif kind == "pack":
                routes, pending = self._packed()
            elif kind == "seq":
                routes, pending = self._sequential(rule)
            elif kind == "parseed":
                routes, pending = self._parallel_seeded(rule)
            else:
                routes, pending = self._parallel(rule)
            if routes is None:
                continue
            if pending:
                # feasibility first: leftovers may open extra (penalised) routes
                while pending:
                    customer = pending.pop(0)
                    if self._eject_insert(
                        routes, customer, depth=0 if large_mode else 1
                    ):
                        continue
                    single = p.best_insertion([], customer, max_positions=10 ** 9)
                    if single is None:
                        if self._pair_rescue(routes, customer):
                            continue
                        routes = None
                        break
                    routes.append(single[0])
                if routes is None:
                    continue
            if len(routes) > self.soft_cap:
                routes = self._reduce_routes(routes, self.soft_cap)
            if routes is None:
                continue
            value = value_of(routes)
            if best is None or value < best[0]:
                best = (value, routes)
        if not self.fleet_free:
            saved = self.soft_cap
            try:
                # (a) constructions capped at exactly m (incl. fleet-aware sweep)
                self.soft_cap = self.m
                tight = [
                    ("cw", "dummy", 1.0),
                    ("sweep", "angle", 0.99),
                    ("sweep", "due", 0.99),
                    ("sweep", "angle", 0.75),
                    ("sweep", "demand", 0.99),
                    ("par", "due", 1.0),
                    ("seq", "due", 1.0),
                    ("par", "farthest", 1.0),
                ]
                if not self.use_cw:
                    tight = [item for item in tight if item[0] != "cw"]
                if large_mode:
                    tight = [
                        item
                        for item in tight
                        if item[0] == "sweep" and item[1] == "angle"
                    ]
                for kind, rule, slack in tight:
                    routes, pending = self._build(kind, rule, slack)
                    if routes is None:
                        continue
                    if pending and not self._place_leftovers(routes, pending):
                        continue
                    if len(routes) > self.m:
                        routes = self._squeeze_fleet(
                            routes,
                            deadline=min(construct_deadline, time.perf_counter() + 0.8),
                        )
                    if routes is None or len(routes) > self.m:
                        continue
                    value = value_of(routes)
                    if best is None or value < best[0]:
                        best = (value, routes)
                # (b) relaxed construction (m+3) then squeeze — the round5 recipe,
                # kept as a candidate so the new constructors cannot regress it.
                self.soft_cap = self.m + 3
                relaxed = [
                    ("cw", "dummy"),
                    ("par", "due"),
                    ("seq", "due"),
                    ("parseed", "due"),
                    ("par", "farthest"),
                ]
                if not self.use_cw:
                    relaxed = [item for item in relaxed if item[0] != "cw"]
                if large_mode:
                    relaxed = []
                for kind, rule in relaxed:
                    routes, pending = self._build(kind, rule)
                    if routes is None:
                        continue
                    if pending and not self._place_leftovers(routes, pending):
                        continue
                    if len(routes) > self.m:
                        routes = self._squeeze_fleet(
                            routes,
                            deadline=min(construct_deadline, time.perf_counter() + 1.2),
                        )
                    if routes is None or len(routes) > self.m:
                        continue
                    value = value_of(routes)
                    if best is None or value < best[0]:
                        best = (value, routes)
            finally:
                self.soft_cap = saved
        if best is None:
            return None
        return best[1]

    def _place_leftovers(self, routes, pending) -> bool:
        deep = len(pending) <= 6
        for customer in pending:
            if not self._eject_insert(routes, customer, depth=2 if deep else 1):
                return False
        return True

    def _pair_rescue(self, routes, customer) -> bool:
        """Last resort: build a two-customer route, taking a partner out of its route."""
        p = self.p
        candidates = sorted(
            p.customers, key=lambda n: p.D[customer][n]
        )
        for partner in candidates[:12]:
            if partner == customer:
                continue
            where = None
            for ri, route in enumerate(routes):
                for pos, node in enumerate(route):
                    if node == partner:
                        where = (ri, pos)
                        break
                if where is not None:
                    break
            if where is None:
                continue
            ri, pos = where
            donor = routes[ri]
            reduced = donor[:pos] + donor[pos + 1:]
            if reduced and not p.evaluate(reduced)[0]:
                continue
            for order in ([customer, partner], [partner, customer]):
                trial = p.repair_energy(list(order), thorough=True)
                if trial is not None and p.evaluate(trial)[0]:
                    routes[ri] = reduced
                    if not reduced:
                        routes.pop(ri)
                    routes.append(trial)
                    return True
        return False

    def _eject_insert(self, routes, customer, depth: int = 2, exclude=(), allow_new: bool = True) -> bool:
        """Insert `customer`, possibly swapping out one served customer (chain)."""
        p = self.p
        best = None
        for idx, route in enumerate(routes):
            if idx in exclude:
                continue
            result = p.best_insertion(route, customer, max_positions=10 ** 9)
            if result is None:
                continue
            delta = result[1] - p.route_distance(route)
            if best is None or delta < best[0]:
                best = (delta, idx, result[0])
        if best is not None:
            routes[best[1]] = best[2]
            return True
        if allow_new and len(routes) < self.soft_cap:
            single = p.best_insertion([], customer, max_positions=10 ** 9)
            if single is not None:
                routes.append(single[0])
                return True
        if depth <= 0:
            return False
        for ri, route in enumerate(routes):
            if ri in exclude:
                continue
            for pos, node in enumerate(route):
                if p.kind[node] != CUSTOMER_KIND:
                    continue
                reduced = route[:pos] + route[pos + 1:]
                result = p.best_insertion(reduced, customer, max_positions=10 ** 9)
                if result is None:
                    continue
                candidate = result[0]
                for rj, other in enumerate(routes):
                    if rj == ri or rj in exclude:
                        continue
                    result2 = p.best_insertion(other, node, max_positions=10 ** 9)
                    if result2 is not None:
                        routes[rj] = result2[0]
                        routes[ri] = candidate
                        return True
                if depth > 1:
                    saved = routes[ri]
                    routes[ri] = candidate
                    if self._eject_insert(routes, node, depth - 1, tuple(exclude) + (ri,)):
                        return True
                    routes[ri] = saved
        return False

    def _eliminate_route(self, routes, index: int, deadline: float | None = None):
        p = self.p
        if len(routes) <= self.m:
            return None
        victims = [n for n in routes[index] if p.kind[n] == CUSTOMER_KIND]
        if len(victims) > 24:
            return None
        orders = [
            list(victims),
            sorted(victims, key=lambda n: (p.due[n] - p.ready[n])),
            sorted(victims, key=lambda n: -p.demand[n]),
        ]
        for order in orders:
            trial = [list(r) for i, r in enumerate(routes) if i != index]
            if any(p.kind[n] == CUSTOMER_KIND and p.demand[n] > p.C for n in order):
                continue
            for customer in order:
                if deadline is not None and time.perf_counter() > deadline:
                    return None
                if not self._eject_insert(trial, customer, depth=1, allow_new=False):
                    trial = None
                    break
            if trial is not None:
                return trial
        return None

    def _merge_two_routes(self, first, second):
        """Try to serve the union of two routes with a single feasible route.

        Route elimination (moving every customer into *other* routes) fails when
        the instance is already tight; merging a pair only needs the union to fit
        one vehicle, which is the common case for the last one or two excess
        routes on r1/rc1 instances.
        """
        p = self.p
        customers = [
            node
            for node in [*first, *second]
            if p.kind[node] == CUSTOMER_KIND
        ]
        if sum(p.demand[node] for node in customers) > p.C + EPS:
            return None
        depot = p.depot
        orders = [
            customers,
            list(reversed(customers)),
            sorted(customers, key=lambda n: p.due[n]),
            sorted(
                customers,
                key=lambda n: math.atan2(
                    p.instance.nodes[n].y - p.instance.nodes[depot].y,
                    p.instance.nodes[n].x - p.instance.nodes[depot].x,
                ),
            ),
        ]
        best = None
        for order in orders:
            route: list[int] = []
            feasible = True
            for customer in order:
                result = p.best_insertion(route, customer, max_positions=10 ** 9)
                if result is None:
                    feasible = False
                    break
                route = result[0]
            if not feasible:
                continue
            route = p.cleanup_stations(route)
            if not p.evaluate(route)[0]:
                continue
            distance = p.route_distance(route)
            if best is None or distance < best[0]:
                best = (distance, route)
        return None if best is None else best[1]

    def _merge_pass(self, routes, deadline=None):
        """Greedily merge route pairs until no merge is feasible or time is up."""
        routes = [list(r) for r in routes]
        improved = True
        while improved and len(routes) > 1:
            if deadline is not None and time.perf_counter() > deadline:
                break
            improved = False
            order = sorted(
                range(len(routes)),
                key=lambda i: sum(
                    1 for n in routes[i] if self.p.kind[n] == CUSTOMER_KIND
                ),
            )
            for pos, i in enumerate(order):
                if deadline is not None and time.perf_counter() > deadline:
                    break
                if i >= len(routes):
                    continue
                for j in order[pos + 1:]:
                    if j >= len(routes) or i == j:
                        continue
                    merged = self._merge_two_routes(routes[i], routes[j])
                    if merged is None:
                        continue
                    routes[i] = merged
                    del routes[j]
                    improved = True
                    break
                if improved:
                    break
        return routes

    def _squeeze_fleet(self, routes, deadline: float | None = None, attempts: int = 6):
        routes = self._merge_pass(routes, deadline=deadline)
        routes = [list(r) for r in routes]
        tries = 0
        while len(routes) > self.m and tries < attempts:
            if deadline is not None and time.perf_counter() > deadline:
                break
            tries += 1
            order = sorted(range(len(routes)), key=lambda i: len(routes[i]))
            trial = None
            for index in order[:3]:
                trial = self._eliminate_route(routes, index, deadline)
                if trial is not None:
                    break
            if trial is None:
                break
            routes = trial
        return routes

    def _packed(self):
        """Best-fit bin packing guided construction (capacity-tight instances)."""
        p = self.p
        order = sorted(p.customers, key=lambda c: (-p.demand[c], p.due[c]))
        routes: list[list[int]] = []
        pending: list[int] = []
        for customer in order:
            best = None
            for idx, route in enumerate(routes):
                result = p.best_insertion(route, customer, max_positions=10 ** 9)
                if result is None:
                    continue
                candidate, cost = result
                load = sum(p.demand[n] for n in candidate if p.kind[n] == CUSTOMER_KIND)
                key = (p.C - load, cost - p.route_distance(route))
                if best is None or key < best[0]:
                    best = (key, idx, candidate)
            if best is not None:
                routes[best[1]] = best[2]
                continue
            if len(routes) < self.m:
                single = p.best_insertion([], customer, max_positions=10 ** 9)
                if single is not None:
                    routes.append(single[0])
                    continue
            pending.append(customer)
        return routes, pending

    def _cw_seed(self, deadline: float | None = None):
        """Clarke-Wright savings construction (parallel version).

        Classic VRP seed: start from single-customer routes and merge along the
        largest savings while capacity/TW stay feasible. Cheap (O(n^2)) and gives
        the ALNS a geometrically sensible starting point that pure angle sweeps
        miss on clustered C-instances.
        """
        p = self.p
        customers = p.customers
        n = len(customers)
        if n < 6:
            return None, []
        routes: dict[int, list[int]] = {i: [c] for i, c in enumerate(customers)}
        owner: dict[int, int] = {c: i for i, c in enumerate(customers)}
        savings = []
        for a in range(n):
            i = customers[a]
            for b in range(a + 1, n):
                j = customers[b]
                savings.append((p.D[p.depot][i] + p.D[p.depot][j] - p.D[i][j], i, j))
        savings.sort(reverse=True)
        for _, i, j in savings:
            if deadline is not None and time.perf_counter() > deadline:
                break
            ri = owner.get(i)
            rj = owner.get(j)
            if ri is None or rj is None or ri == rj:
                continue
            if ri not in routes or rj not in routes:
                continue
            A = routes[ri]
            B = routes[rj]
            if A[-1] != i:
                if A[0] == i:
                    A = A[::-1]
                else:
                    continue
            if B[0] != j:
                if B[-1] == j:
                    B = B[::-1]
                else:
                    continue
            merged = A + B
            ok, _, _, _, _, cfail = p.evaluate(merged)
            if cfail >= 0:
                continue
            if not ok:
                repaired = p.repair_energy(merged)
                if repaired is None:
                    continue
                merged = repaired
                if not p.evaluate(merged)[0]:
                    continue
            routes[ri] = merged
            del routes[rj]
            for c in merged:
                owner[c] = ri
        result = [list(r) for r in routes.values() if r]
        if not result:
            return None, []
        total = sum(1 for r in result for node in r if p.kind[node] == CUSTOMER_KIND)
        if total != n:
            return None, []
        if len(result) > self.soft_cap:
            reduced = self._reduce_routes(result, self.soft_cap)
            if reduced is None or len(reduced) > self.soft_cap:
                return None, []
            result = reduced
        return result, []

    def _build(self, kind: str, rule: str, slack: float = 0.99):
        if kind == "cw":
            return self._cw_seed(deadline=getattr(self, "_construct_deadline", None))
        if kind == "sweep":
            return self._sweep_partition(rule, slack=slack)
        if kind == "seq":
            return self._sequential(rule)
        if kind == "parseed":
            return self._parallel_seeded(rule)
        return self._parallel(rule)

    def _sweep_partition(self, rule: str = "angle", slack: float = 0.99):
        """Fleet-aware construction: split customers into <= m capacity-bounded
        clusters (angle/due sweep), then build one route per cluster.

        This gives the fixed-fleet run a *legal* m-route starting point instead of
        relying on post-hoc route elimination (the old bottleneck on r1/rc1).
        """
        p = self.p
        depot = p.depot
        polar = {}
        for c in p.customers:
            polar[c] = math.atan2(
                p.instance.nodes[c].y - p.instance.nodes[depot].y,
                p.instance.nodes[c].x - p.instance.nodes[depot].x,
            )
        if rule == "due":
            order = sorted(p.customers, key=lambda c: (p.due[c], polar[c]))
        elif rule == "demand":
            order = sorted(p.customers, key=lambda c: (-p.demand[c], p.due[c]))
        else:
            order = sorted(p.customers, key=lambda c: (polar[c], p.due[c]))

        cap = p.C * slack
        groups: list[list[int]] = []
        cur: list[int] = []
        load = 0.0
        for c in order:
            if cur and load + p.demand[c] > cap:
                groups.append(cur)
                cur, load = [], 0.0
            cur.append(c)
            load += p.demand[c]
        if cur:
            groups.append(cur)

        while len(groups) > self.m:
            best = None
            for i in range(len(groups) - 1):
                merged = sum(p.demand[c] for c in groups[i]) + sum(
                    p.demand[c] for c in groups[i + 1]
                )
                if best is None or merged < best[0]:
                    best = (merged, i)
            i = best[1]
            groups[i] = groups[i] + groups[i + 1]
            del groups[i + 1]

        routes: list[list[int]] = []
        pending: list[int] = []
        for group in groups:
            route: list[int] = []
            for c in sorted(group, key=lambda x: (p.due[x], p.D[depot][x])):
                result = p.best_insertion(route, c, max_positions=10 ** 9)
                if result is None:
                    pending.append(c)
                else:
                    route = result[0]
            if route:
                routes.append(route)
        return routes, pending

    def _parallel_seeded(self, rule: str):
        p = self.p
        if rule == "due":
            order = sorted(p.customers, key=lambda c: (p.due[c], p.ready[c]))
        elif rule == "farthest":
            order = sorted(p.customers, key=lambda c: -p.D[p.depot][c])
        else:
            order = list(p.customers)
            self.rng.shuffle(order)
        routes: list[list[int]] = []
        pending: list[int] = []
        seeds = order[: self.soft_cap] if len(order) > self.soft_cap else order
        rest = order[self.soft_cap:] if len(order) > self.soft_cap else []
        for customer in seeds:
            single = p.best_insertion([], customer, max_positions=10 ** 9)
            if single is None:
                pending.append(customer)
                continue
            routes.append(single[0])
        for customer in rest:
            best = None
            for idx, route in enumerate(routes):
                result = p.best_insertion(route, customer, max_positions=10 ** 9)
                if result is None:
                    continue
                candidate, cost = result
                delta = cost - p.route_distance(route)
                if best is None or delta < best[0]:
                    best = (delta, idx, candidate)
            if best is not None:
                routes[best[1]] = best[2]
            else:
                pending.append(customer)
        return routes, pending

    def _parallel(self, rule: str):
        p = self.p
        if rule == "due":
            order = sorted(p.customers, key=lambda c: (p.due[c], p.ready[c]))
        elif rule == "farthest":
            order = sorted(p.customers, key=lambda c: -p.D[p.depot][c])
        else:
            order = list(p.customers)
            self.rng.shuffle(order)
        routes: list[list[int]] = []
        pending: list[int] = []
        for customer in order:
            best = None
            for idx, route in enumerate(routes):
                result = p.best_insertion(route, customer, max_positions=10 ** 9)
                if result is None:
                    continue
                candidate, cost = result
                delta = cost - p.route_distance(route)
                if best is None or delta < best[0]:
                    best = (delta, idx, candidate)
            if best is not None:
                routes[best[1]] = best[2]
                continue
            if len(routes) >= self.soft_cap:
                pending.append(customer)
                continue
            single = p.best_insertion([], customer, max_positions=10 ** 9)
            if single is None:
                pending.append(customer)
                continue
            routes.append(single[0])
        return routes, pending

    def _sequential(self, rule: str):
        p = self.p
        unassigned = list(p.customers)
        routes: list[list[int]] = []
        hard: list[int] = []
        while unassigned and len(routes) < self.soft_cap:
            if rule == "farthest":
                seed = max(unassigned, key=lambda c: p.D[p.depot][c])
            elif rule == "due":
                seed = min(unassigned, key=lambda c: p.due[c])
            else:
                seed = self.rng.choice(unassigned)
            single = p.best_insertion([], seed, max_positions=10 ** 9)
            unassigned.remove(seed)
            if single is None:
                hard.append(seed)
                continue
            current = single[0]
            while unassigned:
                best = None
                current_cost = p.route_distance(current)
                for customer in unassigned:
                    result = p.best_insertion(current, customer, max_positions=10 ** 9)
                    if result is None:
                        continue
                    delta = result[1] - current_cost
                    urgency = p.D[p.depot][customer] - delta
                    if best is None or urgency > best[0]:
                        best = (urgency, customer, result[0])
                if best is None:
                    break
                current = best[2]
                unassigned.remove(best[1])
            routes.append(current)
        return routes, unassigned + hard

    def _reduce_routes(self, routes, target: int):
        p = self.p
        while len(routes) > target:
            index = min(range(len(routes)), key=lambda i: len(routes[i]))
            victims = [n for n in routes[index] if p.kind[n] == CUSTOMER_KIND]
            trial = [list(r) for i, r in enumerate(routes) if i != index]
            success = True
            for customer in victims:
                placement = None
                for rj, route in enumerate(trial):
                    result = p.best_insertion(route, customer, max_positions=10 ** 9)
                    if result is None:
                        continue
                    candidate, cost = result
                    delta = cost - p.route_distance(route)
                    if placement is None or delta < placement[0]:
                        placement = (delta, rj, candidate)
                if placement is None:
                    success = False
                    break
                trial[placement[1]] = placement[2]
            if not success:
                return routes
            routes = trial
        return routes

    # ------------------------------------------------------------------ destroy
    def _destroy(self, routes, q, name):
        p = self.p
        routes = [list(r) for r in routes]
        if name == "sisr":
            return self._destroy_sisr(routes, q)
        if name == "spath":
            return self._destroy_spath(routes, q)
        if name == "cluster":
            return self._destroy_cluster(routes, q)

        if name == "route":
            if len(routes) <= 1:
                return None
            count = 1 if len(routes) <= 5 else self.rng.randint(1, 2)
            victims = sorted(range(len(routes)), key=lambda i: len(routes[i]))[:count]
            removed = []
            for idx in sorted(victims, reverse=True):
                removed.extend(n for n in routes.pop(idx) if p.kind[n] == CUSTOMER_KIND)
            return routes, removed

        if name == "routes":
            # Multi-route ruin: remove two whole routes (one of the smallest
            # plus a random partner).  This lets the repair rebuild the pair
            # into fewer routes, which is the move single-route ruin misses
            # when the fleet is one vehicle above the target.
            if len(routes) <= 2:
                return None
            smallest = min(range(len(routes)), key=lambda i: len(routes[i]))
            others = [i for i in range(len(routes)) if i != smallest]
            partner = self.rng.choice(others)
            victims = sorted([smallest, partner], reverse=True)
            removed = []
            for idx in victims:
                removed.extend(n for n in routes.pop(idx) if p.kind[n] == CUSTOMER_KIND)
            return routes, removed

        if name in ("station", "charge"):
            return self._destroy_stations(routes, name)

        customers = [
            (ri, pos)
            for ri, r in enumerate(routes)
            for pos, n in enumerate(r)
            if p.kind[n] == CUSTOMER_KIND
        ]
        if not customers:
            return None
        q = min(q, len(customers))

        if name == "random":
            chosen = self.rng.sample(customers, q)
        elif name == "worst":
            scored = []
            for ri, pos in customers:
                route = routes[ri]
                prev = route[pos - 1] if pos > 0 else p.depot
                nxt = route[pos + 1] if pos + 1 < len(route) else p.depot
                gain = p.D[prev][route[pos]] + p.D[route[pos]][nxt] - p.D[prev][nxt]
                scored.append((gain * (0.9 + 0.2 * self.rng.random()), ri, pos))
            scored.sort(reverse=True)
            chosen = [(ri, pos) for _, ri, pos in scored[:q]]
        else:
            seed_ri, seed_pos = self.rng.choice(customers)
            seed = routes[seed_ri][seed_pos]
            scored = []
            for ri, pos in customers:
                node = routes[ri][pos]
                score = (
                    p.D[seed][node]
                    + 0.4 * abs(p.due[seed] - p.due[node])
                    + 0.2 * abs(p.demand[seed] - p.demand[node])
                )
                score *= 0.85 + 0.3 * self.rng.random()
                scored.append((score, ri, pos))
            scored.sort()
            chosen = [(ri, pos) for _, ri, pos in scored[:q]]

        removed = []
        index_map: dict[int, set[int]] = {}
        for ri, pos in chosen:
            index_map.setdefault(ri, set()).add(pos)
        for ri in sorted(index_map, reverse=True):
            positions = index_map[ri]
            removed.extend(routes[ri][pos] for pos in sorted(positions, reverse=True))
            routes[ri] = [n for pos, n in enumerate(routes[ri]) if pos not in positions]
        self._drop_empty(routes)
        return routes, removed

    def _destroy_sisr(self, routes, q):
        """String removal (SISR): pull 2-4 consecutive customers per seed route.

        Removing neighbours keeps the residual route geometry intact, which makes
        the follow-up repair much cheaper than scattered removal on tight TW
        instances (r1/rc1).
        """
        p = self.p
        customers = [
            (ri, pos)
            for ri, r in enumerate(routes)
            for pos, n in enumerate(r)
            if p.kind[n] == CUSTOMER_KIND
        ]
        if not customers:
            return None
        q = max(2, min(q, len(customers)))
        seeds = self.rng.sample(customers, min(3, len(customers)))
        removed_pos: dict[int, set[int]] = {}
        total = 0
        for ri, pos in seeds:
            if total >= q:
                break
            length = self.rng.randint(2, 4)
            start = max(0, pos - length // 2)
            for k in range(start, min(len(routes[ri]), start + length)):
                if total >= q:
                    break
                if p.kind[routes[ri][k]] != CUSTOMER_KIND:
                    continue
                if k in removed_pos.get(ri, ()):
                    continue
                removed_pos.setdefault(ri, set()).add(k)
                total += 1
        if total < q:
            seed_node = routes[seeds[0][0]][seeds[0][1]]
            ranked = sorted(
                customers,
                key=lambda x: p.D[seed_node][routes[x[0]][x[1]]]
                * (0.9 + 0.2 * self.rng.random()),
            )
            for ri, pos in ranked:
                if total >= q:
                    break
                if pos in removed_pos.get(ri, ()):
                    continue
                removed_pos.setdefault(ri, set()).add(pos)
                total += 1
        removed = []
        for ri in sorted(removed_pos, reverse=True):
            positions = removed_pos[ri]
            removed.extend(routes[ri][pos] for pos in sorted(positions, reverse=True))
            routes[ri] = [n for pos, n in enumerate(routes[ri]) if pos not in positions]
        self._drop_empty(routes)
        return routes, removed

    # ------------------------------------------------------- new domain destroys
    def _destroy_spath(self, routes, q):
        """Shortest-path (detour) removal.

        For a sampled pair of positions (a, b) in one route, the detour ratio is
        ``path_len(a..b) / D[node_a][node_b]``.  The worst-ratio window marks the
        part of the tour that deviates most from the direct shortest path, so
        removing its interior customers forces the repair to reconnect the two
        endpoints more directly.  This is the "shortest-path removal" idea of
        Zhang et al. (2025) and is deliberately different from ``worst`` (single
        expensive nodes) and ``sisr`` (random seed strings).
        """
        p = self.p
        best = None  # (ratio, ri, a, b)
        for ri, route in enumerate(routes):
            n = len(route)
            if n < 3:
                continue
            for _ in range(6):
                a = self.rng.randrange(0, n - 2)
                b = self.rng.randrange(a + 2, n)
                direct = p.D[route[a]][route[b]]
                if direct < 1e-9:
                    continue
                seg = 0.0
                for k in range(a, b):
                    seg += p.D[route[k]][route[k + 1]]
                ratio = seg / direct
                if best is None or ratio > best[0]:
                    best = (ratio, ri, a, b)

        removed_pos: dict[int, set[int]] = {}
        total = 0
        if best is not None:
            _, ri, a, b = best
            route = routes[ri]
            inside = [
                pos
                for pos in range(a + 1, b)
                if p.kind[route[pos]] == CUSTOMER_KIND
            ]
            inside.sort(
                key=lambda pos: -(
                    p.D[route[pos - 1]][route[pos]]
                    + p.D[route[pos]][route[pos + 1]]
                    - p.D[route[pos - 1]][route[pos + 1]]
                )
            )
            for pos in inside[:q]:
                removed_pos.setdefault(ri, set()).add(pos)
                total += 1

        if total < q:
            # top up with the largest relative detour over the whole solution
            scored = []
            for ri, route in enumerate(routes):
                for pos, node in enumerate(route):
                    if p.kind[node] != CUSTOMER_KIND:
                        continue
                    if pos in removed_pos.get(ri, ()):
                        continue
                    prev = route[pos - 1] if pos > 0 else p.depot
                    nxt = route[pos + 1] if pos + 1 < len(route) else p.depot
                    base = max(p.D[prev][nxt], 1.0)
                    gain = p.D[prev][node] + p.D[node][nxt] - p.D[prev][nxt]
                    scored.append((gain / base, ri, pos))
            scored.sort(reverse=True)
            for _, ri, pos in scored:
                if total >= q:
                    break
                removed_pos.setdefault(ri, set()).add(pos)
                total += 1

        if total == 0:
            return None
        removed = []
        for ri in sorted(removed_pos, reverse=True):
            positions = removed_pos[ri]
            removed.extend(routes[ri][pos] for pos in sorted(positions, reverse=True))
            routes[ri] = [n for pos, n in enumerate(routes[ri]) if pos not in positions]
        self._drop_empty(routes)
        return routes, removed

    def _destroy_cluster(self, routes, q):
        """Spatio-temporal cluster removal (3D-K-means style).

        Customers are embedded as ``(x, y, w * due)`` and split into 2-3 k-means
        clusters; one cluster is removed whole (capped at ``q``).  The operator
        follows the 3D-K-means idea used by Wang et al. (2023) for multi-depot
        instances, and differs from ``related`` (one seed + Shaw distance) by
        cutting a *district* rather than a neighbourhood of one customer.
        """
        p = self.p
        owners = [
            (ri, pos, node)
            for ri, route in enumerate(routes)
            for pos, node in enumerate(route)
            if p.kind[node] == CUSTOMER_KIND
        ]
        if len(owners) < 6:
            return None
        due = [p.due[node] for _, _, node in owners]
        span = max(max(due) - min(due), 1.0)
        pts = [
            (p.xs[node], p.ys[node], 0.5 * (p.due[node] - min(due)) / span * 100.0)
            for _, _, node in owners
        ]
        k = 2 if len(owners) < 20 else self.rng.choice([2, 3])
        labels = self._kmeans(pts, k)
        sizes: dict[int, int] = {}
        for lab in labels:
            sizes[lab] = sizes.get(lab, 0) + 1
        pick = self.rng.choices(
            list(sizes), weights=[sizes[c] for c in sizes], k=1
        )[0]
        members = [owners[i] for i, lab in enumerate(labels) if lab == pick]
        self.rng.shuffle(members)
        chosen = members[:q]

        removed_pos: dict[int, set[int]] = {}
        for ri, pos, _ in chosen:
            removed_pos.setdefault(ri, set()).add(pos)
        total = len(chosen)
        if total < q:
            # top up with the nearest customers to the cluster centroid
            cx = sum(pts[i][0] for i, lab in enumerate(labels) if lab == pick) / max(
                len(members), 1
            )
            cy = sum(pts[i][1] for i, lab in enumerate(labels) if lab == pick) / max(
                len(members), 1
            )
            rest = [
                (math.hypot(p.xs[node] - cx, p.ys[node] - cy), ri, pos)
                for ri, pos, node in owners
                if pos not in removed_pos.get(ri, ())
            ]
            rest.sort()
            for _, ri, pos in rest:
                if total >= q:
                    break
                removed_pos.setdefault(ri, set()).add(pos)
                total += 1

        removed = []
        for ri in sorted(removed_pos, reverse=True):
            positions = removed_pos[ri]
            removed.extend(routes[ri][pos] for pos in sorted(positions, reverse=True))
            routes[ri] = [n for pos, n in enumerate(routes[ri]) if pos not in positions]
        self._drop_empty(routes)
        return routes, removed

    def _kmeans(self, pts, k, iters: int = 8):
        """Tiny deterministic k-means (k-means++ seeding) for cluster removal."""
        n = len(pts)
        k = max(1, min(k, n))
        centers = [pts[self.rng.randrange(n)]]
        while len(centers) < k:
            d2 = []
            for x, y, z in pts:
                best = min(
                    (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
                    for cx, cy, cz in centers
                )
                d2.append(best)
            total = sum(d2)
            if total <= 0:
                centers.append(pts[self.rng.randrange(n)])
                continue
            r = self.rng.random() * total
            acc = 0.0
            for i, val in enumerate(d2):
                acc += val
                if acc >= r:
                    centers.append(pts[i])
                    break
        labels = [0] * n
        for _ in range(iters):
            for i, (x, y, z) in enumerate(pts):
                best_i, best_d = 0, float("inf")
                for ci, (cx, cy, cz) in enumerate(centers):
                    d = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
                    if d < best_d:
                        best_i, best_d = ci, d
                labels[i] = best_i
            for ci in range(k):
                members = [pts[i] for i in range(n) if labels[i] == ci]
                if not members:
                    centers[ci] = pts[self.rng.randrange(n)]
                    continue
                centers[ci] = (
                    sum(m[0] for m in members) / len(members),
                    sum(m[1] for m in members) / len(members),
                    sum(m[2] for m in members) / len(members),
                )
        return labels

    def _destroy_stations(self, routes, name):
        p = self.p
        visits = []
        for ri, route in enumerate(routes):
            levels = {pos: soc for pos, _, soc in p.station_levels(route)}
            for pos, node in enumerate(route):
                if p.kind[node] == STATION_KIND:
                    visits.append((levels.get(pos, 0.0), ri, pos))
        if not visits:
            return None
        if name == "charge":
            visits.sort(reverse=True)
            chosen = visits[: self.rng.randint(1, 2)]
        else:
            chosen = self.rng.sample(visits, min(len(visits), self.rng.randint(1, 2)))
        for _, ri, pos in sorted(chosen, key=lambda x: (x[1], -x[2])):
            if ri >= len(routes):
                continue
            route = routes[ri]
            if pos < len(route) and p.kind[route[pos]] == STATION_KIND:
                route.pop(pos)
        for ri in range(len(routes)):
            repaired = p.repair_energy(routes[ri])
            if repaired is None:
                return None
            routes[ri] = repaired
        return routes, []

    @staticmethod
    def _drop_empty(routes):
        routes[:] = [r for r in routes if r]

    # ------------------------------------------------------------------- repair
    def _repair(self, routes, removed, name):
        p = self.p
        routes = [list(r) for r in routes]
        if not removed:
            return routes
        # A destroy operator may hand the same customer over twice (overlapping
        # windows, duplicated ids in a cluster).  Keep the first occurrence only:
        # the regret loop deletes each customer from ``costs`` after inserting it,
        # so a duplicate would later be looked up again and raise KeyError.
        pending = list(dict.fromkeys(removed))
        if name == "eject":
            for customer in pending:
                if not self._eject_insert(
                    routes, customer, depth=1, allow_new=len(routes) < self.m
                ):
                    return None
            return routes
        if name == "greedy":
            self.rng.shuffle(pending)
            for customer in pending:
                best = (
                    self._noisy_over_routes(routes, customer)
                    if self.repair_noise > 0.0
                    else self._best_over_routes(routes, customer)
                )
                if best is None:
                    return None
                idx, candidate = best
                if idx < 0:
                    routes.append(candidate)
                else:
                    routes[idx] = candidate
            return routes

        k = 2 if name == "regret2" else 3
        costs = {c: self._route_insertion_costs(routes, c) for c in pending}
        while pending:
            choice = None
            for customer in pending:
                row = costs.get(customer)
                if row is None:  # defensive: rebuild a missing row
                    row = costs[customer] = self._route_insertion_costs(routes, customer)
                feasible = [(cost, idx) for idx, cost in enumerate(row) if cost is not None]
                if not feasible:
                    return None
                feasible.sort()
                regret = 0.0
                for j in range(1, min(k, len(feasible))):
                    regret += feasible[j][0] - feasible[0][0]
                if len(feasible) < k:
                    regret += 1e5
                if choice is None or regret > choice[0]:
                    choice = (regret, customer, feasible[0][1])
            _, customer, idx = choice
            if idx >= len(routes):
                result = p.best_insertion([], customer)
                if result is None:
                    return None
                routes.append(result[0])
                pending.remove(customer)
                del costs[customer]
                # a new route invalidates every cached row (they were built for
                # the old route list), so rebuild once instead of patching
                costs = {
                    other: self._route_insertion_costs(routes, other) for other in pending
                }
                continue
            else:
                result = p.best_insertion(routes[idx], customer)
                if result is None:
                    return None
                routes[idx] = result[0]
            pending.remove(customer)
            del costs[customer]
            for other in pending:
                result = p.best_insertion(routes[idx], other)
                row = costs[other]
                value = None if result is None else result[1] - p.route_distance(routes[idx])
                if idx < len(row):
                    row[idx] = value
                else:
                    row.append(value)
        return routes

    def _best_over_routes(self, routes, customer):
        p = self.p
        best = None
        for idx, route in enumerate(routes):
            result = p.best_insertion(route, customer)
            if result is None:
                continue
            candidate, cost = result
            delta = cost - p.route_distance(route)
            if best is None or delta < best[0]:
                best = (delta, idx, candidate)
        if best is not None:
            return best[1], best[2]
        if len(routes) < self.m:
            single = p.best_insertion([], customer)
            if single is None:
                return None
            return -1, single[0]
        return None

    def _noisy_over_routes(self, routes, customer):
        """Greedy insertion with a controlled randomisation.

        With probability ``repair_noise`` one of the three cheapest feasible
        routes is chosen instead of the cheapest one. This is the standard
        diversification used in ALNS repairs; ``repair_noise=0`` reproduces the
        deterministic greedy repair exactly.
        """
        p = self.p
        options = []
        for idx, route in enumerate(routes):
            result = p.best_insertion(route, customer)
            if result is None:
                continue
            candidate, cost = result
            options.append((cost - p.route_distance(route), idx, candidate))
        if len(routes) < self.m:
            single = p.best_insertion([], customer)
            if single is not None:
                options.append((single[1], -1, single[0]))
        if not options:
            return None
        options.sort(key=lambda item: item[0])
        pick = options[0]
        if len(options) > 1 and self.rng.random() < self.repair_noise:
            pick = options[self.rng.randrange(min(3, len(options)))]
        return pick[1], pick[2]

    def _route_insertion_costs(self, routes, customer):
        p = self.p
        row = []
        for route in routes:
            result = p.best_insertion(route, customer)
            row.append(None if result is None else result[1] - p.route_distance(route))
        if len(routes) < self.m:
            single = p.best_insertion([], customer)
            row.append(None if single is None else single[1])
        return row

    # -------------------------------------------------------------------- tidy
    def _tidy(self, routes):
        p = self.p
        return [p.cleanup_stations(list(r)) for r in routes if r]

    def _remember(self, routes):
        """Record feasible routes as set-partitioning columns."""
        p = self.p
        for route in routes:
            key = frozenset(n for n in route if p.kind[n] == CUSTOMER_KIND)
            if len(key) < 2:
                continue
            old = self.pool.get(key)
            if old is None or p.route_distance(route) < p.route_distance(old):
                self.pool[key] = list(route)

    def _pool_cover(self, routes, deadline=None, attempts: int = 8):
        """Set-cover recombination over the route pool (greedy, randomized).

        Targets the tail cases where ALNS ends with m+1 routes: the pool often
        already contains a combination of <= m existing columns covering all
        customers at a lower cost.
        """
        p = self.p
        if len(self.pool) < 4:
            return None
        need = set(p.customers)
        cap_routes = self.m if not self.fleet_free else max(len(routes), 1)
        best = None
        for _ in range(attempts):
            if deadline is not None and time.perf_counter() > deadline:
                break
            scored = []
            for route in self.pool.values():
                dist = p.route_distance(route)
                size = sum(1 for n in route if p.kind[n] == CUSTOMER_KIND)
                scored.append((dist / max(size, 1) * (0.85 + 0.3 * self.rng.random()), route))
            scored.sort(key=lambda x: x[0])
            chosen: list[list[int]] = []
            covered: set[int] = set()
            for _, route in scored:
                if len(chosen) >= cap_routes:
                    break
                members = {n for n in route if p.kind[n] == CUSTOMER_KIND}
                if not members or members & covered:
                    continue
                chosen.append(list(route))
                covered |= members
            missing = need - covered
            ok = True
            for c in sorted(missing, key=lambda x: -p.demand[x]):
                placed = False
                for idx, route in enumerate(chosen):
                    result = p.best_insertion(route, c, max_positions=10 ** 9)
                    if result is not None:
                        chosen[idx] = result[0]
                        placed = True
                        break
                if not placed:
                    ok = False
                    break
            if not ok:
                continue
            chosen = self._tidy(chosen)
            sol = self._make_solution(chosen)
            if not sol.feasible:
                continue
            if best is None or sol.score < best.score - 1e-9:
                best = sol
        return best

    def _pool_partition(self, routes, deadline=None, max_columns: int = 20000):
        """Exact set-partitioning over the route pool (HiGHS).

        Each pool column serves a fixed customer set and is individually
        feasible, so any exact cover of the customers is a feasible solution.
        The greedy cover only explores ratio-ordered subsets; the 0/1 program
        finds the best combination, including the ``<= m`` covers that the
        greedy pass misses on tight-fleet instances.
        """
        p = self.p
        if len(self.pool) < 4:
            return None
        columns = list(self.pool.values())
        columns = [route for route in columns if p.evaluate(route)[0]]
        if len(columns) < 4:
            return None
        if len(columns) > max_columns:
            columns.sort(
                key=lambda route: p.route_distance(route)
                / max(1, sum(1 for n in route if p.kind[n] == CUSTOMER_KIND))
            )
            columns = columns[:max_columns]
        try:
            import numpy as np
            from scipy.optimize import Bounds, LinearConstraint, milp
            from scipy.sparse import csc_matrix
        except Exception:  # noqa: BLE001 - optional SPP path must fail soft
            return None

        customers = p.customers
        index = {customer: i for i, customer in enumerate(customers)}
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        usable = []
        for j, route in enumerate(columns):
            members = [n for n in route if p.kind[n] == CUSTOMER_KIND]
            if not members:
                continue
            usable.append(j)
            for node in members:
                rows.append(index[node])
                cols.append(len(usable) - 1)
                values.append(1.0)
        if not usable:
            return None
        columns = [columns[j] for j in usable]
        matrix = csc_matrix(
            (values, (rows, cols)), shape=(len(customers), len(columns))
        )
        cost = np.array([p.route_distance(route) for route in columns], dtype=float)
        if self.vehicle_weight:
            cost = cost + float(self.vehicle_weight)
        constraints = [LinearConstraint(matrix, 1.0, 1.0)]
        cap = self.m if not self.fleet_free else max(len(routes), 1)
        constraints.append(
            LinearConstraint(np.ones((1, len(columns))), 0.0, float(cap))
        )
        remaining = (
            5.0 if deadline is None else max(0.5, deadline - time.perf_counter())
        )
        try:
            with warnings.catch_warnings():
                # scipy forwards unknown keys to HiGHS verbatim and warns about
                # it; ``threads`` is a valid HiGHS option and we want it.
                warnings.filterwarnings(
                    "ignore", message="Unrecognized options detected"
                )
                result = milp(
                    c=cost,
                    constraints=constraints,
                    integrality=np.ones(len(columns)),
                    bounds=Bounds(0, 1),
                    options={
                        "time_limit": float(remaining),
                        "presolve": True,
                        "threads": 1,
                    },
                )
        except Exception:  # noqa: BLE001 - solver failure is not fatal
            return None
        if result.x is None:
            return None
        chosen = [columns[j] for j, value in enumerate(result.x) if value > 0.5]
        covered = {
            node for route in chosen for node in route if p.kind[node] == CUSTOMER_KIND
        }
        if len(covered) != len(customers):
            return None
        solution = self._make_solution(self._tidy([list(r) for r in chosen]))
        return solution if solution.feasible else None

    def _make_solution(self, routes) -> Solution:
        p = self.p
        routes = [list(r) for r in routes if r]
        distance = 0.0
        feasible = True
        for route in routes:
            ok, cost, _, _, _, _ = p.evaluate(route)
            distance += cost
            if not ok:
                feasible = False
        excess = max(0, len(routes) - self.m)
        # Hard-guard: an infeasible route can look "short" (windows ignored), so a
        # pure distance score would let the search drift into infeasible space.
        infeasible_penalty = 0.0 if feasible else 1e6
        return Solution(
            routes,
            distance,
            feasible and (excess == 0 or self.fleet_free),
            distance
            + self.penalty * excess
            + self.vehicle_weight * len(routes)
            + infeasible_penalty,
            excess,
        )

    # ------------------------------------------------------------ local search
    def two_opt_star(self, routes, moves: int = 8, deadline: float | None = None):
        """Inter-route tail exchange (2-opt*) — enables route merging."""
        p = self.p
        for _ in range(moves):
            if deadline is not None and time.perf_counter() > deadline:
                break
            best = None
            count = len(routes)
            for i in range(count):
                if deadline is not None and time.perf_counter() > deadline:
                    return
                r1 = routes[i]
                for j in range(i + 1, count):
                    if deadline is not None and time.perf_counter() > deadline:
                        return
                    r2 = routes[j]
                    if not r1 or not r2:
                        continue
                    base = p.route_distance(r1) + p.route_distance(r2)
                    for a in range(len(r1) + 1):
                        for b in range(len(r2) + 1):
                            if (a == 0 and b == 0) or (a == len(r1) and b == len(r2)):
                                continue
                            t1 = r1[:a] + r2[b:]
                            t2 = r2[:b] + r1[a:]
                            if not t1 or not t2:
                                continue
                            if not p.evaluate(t1)[0] or not p.evaluate(t2)[0]:
                                continue
                            gain = base - p.route_distance(t1) - p.route_distance(t2)
                            if gain > 1e-9 and (best is None or gain > best[0]):
                                best = (gain, i, j, t1, t2)
            if best is None:
                break
            _, i, j, t1, t2 = best
            routes[i] = t1
            routes[j] = t2
        routes[:] = [r for r in routes if r]

    def local_search(self, routes, rounds: int = 2, max_moves: int = 400, deadline: float | None = None):
        p = self.p
        moves = 0

        def over():
            return deadline is not None and time.perf_counter() > deadline

        for _ in range(rounds):
            improved = False
            for _sweep in range(12):
                if moves > max_moves or over():
                    break
                gains = p.two_opt_gains_multi(routes, topk=4)
                applied = False
                for idx, route in enumerate(routes):
                    if over():
                        break
                    for gain, i, j in gains[idx]:
                        if gain <= 1e-9:
                            break
                        # (i, j) index the depot-anchored sequence; the reversed
                        # segment is route[i-1:j]
                        trial = route[: i - 1] + list(reversed(route[i - 1 : j])) + route[j:]
                        if not p.evaluate(trial)[0]:
                            continue
                        if p.route_distance(trial) - p.route_distance(route) < -1e-9:
                            route[:] = trial
                            improved = True
                            applied = True
                            moves += 1
                            break
                if not applied:
                    break
            if over():
                break
            if self._relocate(routes, deadline=deadline):
                improved = True
            if over():
                break
            if self._or_opt(routes, deadline=deadline):
                improved = True
            if not improved:
                break

    def _or_opt(self, routes, limit: int = 24, max_len: int = 3, deadline: float | None = None) -> bool:
        """Move 2-3 consecutive customers to another route (segment relocate)."""
        p = self.p
        applied = False
        for _ in range(limit):
            if deadline is not None and time.perf_counter() > deadline:
                break
            moved = False
            for ri in range(len(routes)):
                if deadline is not None and time.perf_counter() > deadline:
                    break
                route = routes[ri]
                for pos in range(len(route)):
                    if p.kind[route[pos]] != CUSTOMER_KIND:
                        continue
                    for length in range(2, max_len + 1):
                        if pos + length > len(route):
                            break
                        seg = route[pos : pos + length]
                        if any(p.kind[n] != CUSTOMER_KIND for n in seg):
                            break
                        origin = route[:pos] + route[pos + length :]
                        if not origin:
                            continue
                        if not p.evaluate(origin)[0]:
                            continue
                        base = p.route_distance(route)
                        best = None
                        for rj, target in enumerate(routes):
                            if rj == ri:
                                continue
                            first = p.best_insertion(target, seg[0], max_positions=6)
                            if first is None:
                                continue
                            candidate = first[0]
                            at = candidate.index(seg[0])
                            trial = candidate[: at + 1] + seg[1:] + candidate[at + 1 :]
                            if not p.evaluate(trial)[0]:
                                continue
                            gain = (
                                base
                                + p.route_distance(target)
                                - p.route_distance(origin)
                                - p.route_distance(trial)
                            )
                            if gain > 1e-9 and (best is None or gain > best[0]):
                                best = (gain, rj, trial)
                        if best is not None:
                            _, rj, trial = best
                            routes[rj] = trial
                            routes[ri] = origin
                            if not routes[ri]:
                                routes.pop(ri)
                            applied = True
                            moved = True
                            break
                    if moved:
                        break
                if moved:
                    break
            if not moved:
                break
        return applied

    def _relocate(self, routes, limit: int = 60, deadline: float | None = None) -> bool:
        p = self.p
        applied = False
        for _ in range(limit):
            if deadline is not None and time.perf_counter() > deadline:
                break
            moved = False
            for ri in range(len(routes)):
                if deadline is not None and time.perf_counter() > deadline:
                    break
                if not routes[ri]:
                    continue
                for pos in range(len(routes[ri]) - 1, -1, -1):
                    node = routes[ri][pos]
                    if p.kind[node] != CUSTOMER_KIND:
                        continue
                    origin = routes[ri][:pos] + routes[ri][pos + 1:]
                    if not p.evaluate(origin)[0]:
                        continue
                    old_total = p.route_distance(routes[ri]) + 0
                    origin_cost = p.route_distance(origin)
                    best = None
                    for rj, route in enumerate(routes):
                        if rj == ri:
                            continue
                        result = p.best_insertion(route, node)
                        if result is None:
                            continue
                        candidate, cost = result
                        gain = old_total + p.route_distance(route) - origin_cost - cost
                        if gain > 1e-9 and (best is None or gain > best[0]):
                            best = (gain, rj, candidate)
                    if best is not None:
                        _, rj, candidate = best
                        routes[rj] = candidate
                        routes[ri] = origin
                        if not routes[ri]:
                            routes.pop(ri)
                        moved = True
                        applied = True
                        break
                if moved:
                    break
            if not moved:
                break
        return applied


def solve_instance(
    instance,
    vehicles: int,
    seed: int = 0,
    time_limit: float = 20.0,
    charge_mode: str = "full",
    verbose: bool = False,
    extra_routes: int = 3,
    restarts: int = 1,
    fleet_free: bool = True,
    device: str = "cpu",
    charge_ratio: float = 0.0,
    load_factor: float = 0.0,
    vehicle_weight: float = 0.0,
    queue: bool = False,
    station_capacity: int = 2,
    trace: list | None = None,
    restart_patience: int = 250,
    repair_noise: float = 0.0,
    ablate: frozenset[str] | set[str] | tuple[str, ...] = frozenset(),
    td_speed: tuple[float, float, float] | None = None,
    td_breaks: tuple[float, float] = (0.30, 0.65),
    ls_policy: str = "periodic",
    ls_stagnation: int = 120,
    ls_cooldown: float = 0.5,
    batch_destroy: int = 1,
    queue_waits: dict[int, float] | None = None,
) -> Solution | None:
    problem = Problem(
        instance,
        charge_mode=charge_mode,
        device=device,
        charge_ratio=charge_ratio,
        load_factor=load_factor,
        queue=queue,
        station_capacity=station_capacity,
        td_speed=td_speed,
        td_breaks=td_breaks,
        queue_waits=queue_waits,
    )
    if not problem.customers:
        return Solution([], 0.0, True, 0.0, 0)
    if fleet_free:
        vehicles = max(int(vehicles), 1)
    disabled = {str(name).strip().lower() for name in ablate if str(name).strip()}
    switches = {
        "restart_patience": restart_patience,
        "repair_noise": repair_noise,
        "use_cw": "cw" not in disabled,
        "use_sisr": "sisr" not in disabled,
        "use_station_ops": "station" not in disabled,
        "use_pool": "pool" not in disabled,
        "use_spp": "spp" not in disabled,
        "use_ls": "ls" not in disabled,
        "ls_policy": "none" if "ls" in disabled else ls_policy,
        "ls_stagnation": int(ls_stagnation),
        "ls_cooldown": float(ls_cooldown),
        "batch_destroy": int(batch_destroy),
        "use_reward": "reward" not in disabled,
        "use_spath": "spath" not in disabled,
        "use_cluster": "cluster" not in disabled,
    }
    if restarts <= 1:
        solver = ALNS(
            problem,
            vehicles=vehicles,
            seed=seed,
            time_limit=time_limit,
            verbose=verbose,
            extra_routes=extra_routes,
            fleet_free=fleet_free,
            vehicle_weight=vehicle_weight,
            trace=trace,
            **switches,
        )
        result = solver.solve()
        if result is not None and problem.gpu is not None:
            result.details["gpu_ops"] = int(problem.gpu.ops)
        return result

    best = None
    slice_time = max(2.0, time_limit / restarts)
    deadline = time.perf_counter() + time_limit * 1.25
    for k in range(restarts):
        remaining = deadline - time.perf_counter()
        if remaining <= 1.0:
            break
        solver = ALNS(
            problem,
            vehicles=vehicles,
            seed=seed + 1000 * k,
            time_limit=min(slice_time, remaining),
            verbose=verbose,
            extra_routes=extra_routes,
            fleet_free=fleet_free,
            vehicle_weight=vehicle_weight,
            **switches,
        )
        candidate = solver.solve()
        if candidate is None:
            continue
        if best is None:
            best = candidate
            continue
        key_new = (candidate.fleet_excess, candidate.distance)
        key_old = (best.fleet_excess, best.distance)
        if key_new < key_old:
            best = candidate
    if best is not None and problem.gpu is not None:
        best.details["gpu_ops"] = int(problem.gpu.ops)
    return best
