"""Optional CUDA acceleration for the EVRPTW kernel.

The ALNS is sequential by nature: every accepted move changes the state of the
whole route, so a GPU cannot run the search itself. What *is* embarrassingly
parallel is the **move screening** phase -- for a route of length L there are
O(L^2) 2-opt reversals, and for every customer there are O(#routes x L) insertion
positions. Those gain tables are built on the GPU with a handful of tensor ops,
then only the best ``k`` candidates are handed back to the CPU evaluator, which
remains the single source of truth for feasibility.

This keeps the results verifiable: the GPU never decides feasibility, it only
ranks candidates.
"""

from __future__ import annotations

from contextlib import suppress

import torch

# Benchmark runs fan out over many processes; let each one own a single CPU
# thread instead of spawning a full thread pool per worker.
with suppress(Exception):
    torch.set_num_threads(1)


def cuda_available() -> bool:
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - CUDA probe is optional
        return False


def device_summary() -> str:
    if not cuda_available():
        return "cpu"
    index = torch.cuda.current_device()
    name = torch.cuda.get_device_name(index)
    props = torch.cuda.get_device_properties(index)
    return f"cuda:{index} ({name}, {props.total_memory / 1024 ** 3:.1f} GiB)"


class GPUKernel:
    """Distance-matrix tensor plus batched move-gain screening."""

    def __init__(self, distance_matrix, depot: int):
        self.device = torch.device("cuda")
        self.D = torch.as_tensor(distance_matrix, dtype=torch.float32, device=self.device)
        self.depot = int(depot)
        self.ops = 0

    # ------------------------------------------------------------- 2-opt gains
    def two_opt_gains(self, route, topk: int = 6):
        """Gain of reversing route[i:j] for every i<j (depot-anchored)."""
        length = len(route)
        if length < 3:
            return []
        seq = torch.as_tensor([self.depot, *route, self.depot], device=self.device)
        i = torch.arange(1, length, device=self.device)
        j = torch.arange(2, length + 1, device=self.device)
        i_grid, j_grid = torch.meshgrid(i, j, indexing="ij")
        mask = j_grid > i_grid
        if not bool(mask.any()):
            return []
        a = seq[i_grid - 1]
        b = seq[i_grid]
        c = seq[j_grid]
        d = seq[j_grid + 1]
        gain = self.D[a, b] + self.D[c, d] - self.D[a, c] - self.D[b, d]
        gain = torch.where(mask, gain, torch.full_like(gain, -1e9))
        flat = gain.flatten()
        k = min(topk, int(mask.sum()))
        values, indices = torch.topk(flat, k, largest=True)
        self.ops += 1
        rows = (indices // gain.shape[1]).tolist()
        cols = (indices % gain.shape[1]).tolist()
        return [
            (float(v), int(i_grid[r, c]), int(j_grid[r, c]))
            for v, r, c in zip(values.tolist(), rows, cols)
        ]

    # --------------------------------------------------- insertion position gains
    def insertion_gains(self, route, customer: int, topk: int = 8):
        """Delta of inserting ``customer`` at every position of ``route``."""
        length = len(route)
        prev = torch.as_tensor([self.depot, *route], device=self.device)
        nxt = torch.as_tensor([*route, self.depot], device=self.device)
        delta = self.D[prev, customer] + self.D[customer, nxt] - self.D[prev, nxt]
        k = min(topk, length + 1)
        values, indices = torch.topk(delta, k, largest=False)
        self.ops += 1
        return [(float(v), int(p)) for v, p in zip(values.tolist(), indices.tolist())]

    # ------------------------------------------------ batched multi-route 2-opt
    def two_opt_gains_multi(self, routes, topk: int = 4):
        """2-opt gains for *all* routes in one padded tensor operation.

        Returns one list per route: ``[(gain, i, j), ...]`` with i<j.
        """
        if not routes:
            return []
        max_len = max(len(r) for r in routes)
        if max_len < 3:
            return [[] for _ in routes]
        pad = max_len + 2
        seq = torch.full((len(routes), pad), self.depot, dtype=torch.long, device=self.device)
        lengths = []
        for idx, route in enumerate(routes):
            seq[idx, 1 : 1 + len(route)] = torch.as_tensor(route, device=self.device)
            lengths.append(len(route))
        idx = torch.arange(pad, device=self.device)
        i_idx = idx.view(-1, 1).expand(pad, pad)
        j_idx = idx.view(1, -1).expand(pad, pad)
        lengths_t = torch.as_tensor(lengths, device=self.device).view(-1, 1, 1)
        valid = (j_idx > i_idx) & (i_idx >= 1) & (j_idx <= lengths_t)

        def take(index):
            flat = index.reshape(pad * pad).unsqueeze(0).expand(len(routes), pad * pad)
            return torch.gather(seq, 1, flat).reshape(len(routes), pad, pad)

        a = take(torch.clamp(i_idx - 1, min=0))
        b = take(i_idx)
        c = take(j_idx)
        d = take(torch.clamp(j_idx + 1, max=pad - 1))
        gain = self.D[a, b] + self.D[c, d] - self.D[a, c] - self.D[b, d]
        gain = torch.where(valid, gain, torch.full_like(gain, -1e9))
        k = min(topk, pad)
        values, indices = torch.topk(gain.reshape(len(routes), -1), k, dim=1, largest=True)
        self.ops += 1
        out = []
        for row in range(len(routes)):
            pairs = []
            for value, flat in zip(values[row].tolist(), indices[row].tolist()):
                if value <= -1e8:
                    continue
                ii, jj = divmod(flat, pad)
                if jj <= ii:
                    continue
                pairs.append((float(value), int(ii), int(jj)))
            out.append(pairs)
        return out
