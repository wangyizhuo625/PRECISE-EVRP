"""Station queueing (M/M/c) approximation for the EVRPTW kernel.

The Schneider benchmark assumes stations are uncapacitated: a vehicle charges
immediately on arrival. In reality a station has a finite number of bays, so
vehicles may wait. This module turns the instance geometry into a *static*
expected waiting time per station, so that the hot `evaluate` loop only pays
one dict lookup per station visit.

Model
-----
For station s with c bays:
    visits k_s      = number of customers whose nearest station is s
    service time τ_s= g * Q * service_fraction      (time to deliver a partial charge)
    arrival rate λ_s= k_s / horizon
    service rate μ_s= 1 / τ_s
    offered load a_s= λ_s / μ_s = λ_s * τ_s
    utilisation ρ_s = a_s / c
    Wq_s            = Erlang-C(c, a_s) / (c μ_s - λ_s)     if ρ_s < 0.95
                    = 3 τ_s                                otherwise
    Wq_s is capped at cap_frac * horizon to keep pathological instances finite.

With `queue=False` the caller simply uses zeros, so the default kernel is
bit-for-bit the uncapacitated Schneider model.
"""

from __future__ import annotations


def erlang_c(c: int, offered: float) -> float:
    """Erlang-C probability that an arrival has to wait (M/M/c)."""
    if c <= 0:
        return 1.0
    if offered <= 0.0:
        return 0.0
    if offered >= c:
        return 1.0
    b = 1.0
    for i in range(1, c + 1):
        b = offered * b / (i + offered * b)
    return (c * b) / (c - offered * (1.0 - b))


def station_waits(
    D,
    customers: list[int],
    stations: list[int],
    g: float,
    Q: float,
    horizon: float,
    capacity: int = 2,
    service_fraction: float = 0.5,
    cap_frac: float = 0.15,
) -> dict[int, float]:
    """Expected queue delay (time units) for every station node."""
    if not stations:
        return {}
    counts = {s: 0 for s in stations}
    for c in customers:
        nearest = min(stations, key=lambda s: D[c][s])
        counts[nearest] += 1
    tau = max(1e-6, float(g) * float(Q) * float(service_fraction))
    mu = 1.0 / tau
    horizon = max(1e-6, float(horizon))
    waits: dict[int, float] = {}
    for s in stations:
        lam = counts[s] / horizon
        offered = lam * tau
        rho = offered / max(capacity, 1)
        if rho >= 0.95:
            wq = 3.0 * tau
        else:
            wq = erlang_c(capacity, offered) / max(capacity * mu - lam, 1e-9)
        waits[s] = min(wq, cap_frac * horizon)
    return waits
