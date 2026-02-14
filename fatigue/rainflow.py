"""
Rainflow cycle counting algorithm (ASTM E1049-85 standard).
"""

import numpy as np
from dataclasses import dataclass
from typing import List


@dataclass
class Cycle:
    range: float
    mean: float
    count: float  # 0.5 for half-cycle, 1.0 for full cycle


def _extract_peaks(signal: np.ndarray) -> np.ndarray:
    """Remove non-turning points, keeping only peaks and valleys."""
    if len(signal) < 2:
        return signal
    diff = np.diff(signal)
    # Keep endpoints and turning points
    keep = np.concatenate(([True], (diff[:-1] * diff[1:]) < 0, [True]))
    return signal[keep]


def count_cycles(signal: np.ndarray) -> List[Cycle]:
    """
    Rainflow cycle counting per ASTM E1049-85.

    Args:
        signal: 1-D array of load/stress values (time series).

    Returns:
        List of Cycle objects with range, mean, and count (0.5 or 1.0).
    """
    points = _extract_peaks(np.asarray(signal, dtype=float))
    stack = []
    cycles: List[Cycle] = []

    for pt in points:
        stack.append(pt)
        while len(stack) >= 3:
            X = abs(stack[-1] - stack[-2])
            Y = abs(stack[-2] - stack[-3])
            if X >= Y:
                mean = (stack[-2] + stack[-3]) / 2.0
                if len(stack) == 3:
                    # half cycle — consume front two points
                    cycles.append(Cycle(range=Y, mean=mean, count=0.5))
                    stack.pop(-3)
                else:
                    cycles.append(Cycle(range=Y, mean=mean, count=1.0))
                    stack.pop(-2)
                    stack.pop(-2)
            else:
                break

    # Remaining stack produces half-cycles
    for i in range(len(stack) - 1):
        r = abs(stack[i + 1] - stack[i])
        m = (stack[i + 1] + stack[i]) / 2.0
        cycles.append(Cycle(range=r, mean=m, count=0.5))

    return cycles


def cycles_to_histogram(cycles: List[Cycle], bins: int = 64) -> tuple:
    """
    Bin cycles into a range histogram weighted by count.

    Returns:
        ranges: bin centres
        counts: total cycle counts per bin
    """
    ranges = np.array([c.range for c in cycles])
    weights = np.array([c.count for c in cycles])
    counts, edges = np.histogram(ranges, bins=bins, weights=weights)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return centres, counts
