"""Fit three sets of binary switches from weighted, possibly noisy observations."""
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class Fit:
    cost: int
    switches: tuple[tuple[int, ...], ...]
    patterns: int

    def predict(self, i: int, j: int, k: int) -> int:
        out = 0
        for axis, index in enumerate((i, j, k)):
            bank = self.switches[axis]
            if type(index) is not int or not 0 <= index < len(bank):
                raise ValueError("invalid switch index")
            out ^= bank[index]
        return out


def fit(
    sizes: tuple[int, int, int],
    observations: Iterable[tuple[int, int, int, int, int]],
    *,
    max_patterns: int = 1 << 20,
) -> Fit:
    """Minimize weighted mismatch; each record is (i, j, k, output, weight)."""
    if len(sizes) != 3 or any(type(d) is not int or d < 1 for d in sizes):
        raise ValueError("provide three positive integer sizes")
    if type(max_patterns) is not int or max_patterns < 1:
        raise ValueError("max_patterns must be a positive integer")
    free, u, v = sorted(range(3), key=sizes.__getitem__, reverse=True)
    bits = sizes[u] + sizes[v] - 2
    if bits >= max_patterns.bit_length():
        raise ValueError("search exceeds max_patterns")
    count = 1 << bits

    # Merge repeated records as signed votes; contradictions still cost weight.
    votes = {}
    weight_sum = 0
    for i, j, k, target, weight in observations:
        idx = (i, j, k)
        if any(type(a) is not int or not 0 <= a < d for a, d in zip(idx, sizes)):
            raise ValueError("invalid observation index")
        if type(target) is not int or target not in (0, 1):
            raise ValueError("output must be integer 0 or 1")
        if type(weight) is not int or weight < 0:
            raise ValueError("weight must be a nonnegative integer")
        weight_sum += weight
        votes[idx] = votes.get(idx, 0) + (1 - 2 * target) * weight

    # Flip exactly one enumerated switch per step. Only its incident votes change.
    margins = [0] * sizes[free]
    incident = [[] for _ in range(bits)]
    records = []
    for idx, vote in votes.items():
        if not vote:
            continue
        lane = idx[free]
        margins[lane] += vote
        row = len(records)
        records.append((lane, vote))
        if idx[u]:
            incident[idx[u] - 1].append(row)
        if idx[v]:
            incident[sizes[u] - 2 + idx[v]].append(row)

    merit = sum(map(abs, margins))
    top, first = merit, 0
    for step in range(1, count):
        flipped = (step & -step).bit_length() - 1
        for row in incident[flipped]:
            lane, vote = records[row]
            old = margins[lane]
            margins[lane] -= 2 * vote
            merit += abs(margins[lane]) - abs(old)
            records[row] = lane, -vote
        if merit > top:
            top, first = merit, step

    # Reconstruct once, so a frequently improving score never copies large banks.
    mask = first ^ (first >> 1)
    banks = [[0] * d for d in sizes]
    for axis in (u, v):
        for i in range(1, sizes[axis]):
            banks[axis][i] = mask & 1
            mask >>= 1
    final = [0] * sizes[free]
    for idx, vote in votes.items():
        flip = banks[u][idx[u]] ^ banks[v][idx[v]]
        final[idx[free]] += -vote if flip else vote
    banks[free] = [int(value < 0) for value in final]
    return Fit((weight_sum - top) // 2, tuple(map(tuple, banks)), count)
