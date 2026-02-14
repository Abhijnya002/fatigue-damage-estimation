"""
Miner's Rule linear damage accumulation.
"""

import numpy as np
from typing import List
from .rainflow import Cycle


def sn_curve_cycles_to_failure(stress_range: float,
                                sigma_f: float,
                                b: float) -> float:
    """
    Basquin S-N relation:  N_f = (sigma_f / (S/2))^(1/b)

    Args:
        stress_range: full cycle stress range S (MPa or same units as sigma_f)
        sigma_f: fatigue strength coefficient (MPa)
        b: fatigue strength exponent (negative, typically -0.05 to -0.12)

    Returns:
        Number of cycles to failure N_f.  Returns inf if range is 0.
    """
    if stress_range <= 0:
        return np.inf
    amplitude = stress_range / 2.0
    # Basquin: σ_a = σ_f * (2*N_f)^b  →  N_f = 0.5 * (σ_a/σ_f)^(1/b)
    return 0.5 * (amplitude / sigma_f) ** (1.0 / b)


def miners_rule(cycles: List[Cycle],
                sigma_f: float,
                b: float) -> dict:
    """
    Compute cumulative fatigue damage via Miner's Rule:
        D = sum(n_i / N_fi)

    Failure is predicted when D >= 1.

    Args:
        cycles: list of Cycle objects from rainflow counting
        sigma_f: fatigue strength coefficient
        b: fatigue strength exponent

    Returns:
        dict with keys:
            damage       – total Miner damage index
            life_fraction – remaining life (1 - D), clamped to [0, 1]
            failed       – bool, True if D >= 1
            per_cycle    – list of (range, n, N_f, d) tuples
    """
    total_damage = 0.0
    per_cycle = []

    for c in cycles:
        N_f = sn_curve_cycles_to_failure(c.range, sigma_f, b)
        d = c.count / N_f
        total_damage += d
        per_cycle.append((c.range, c.count, N_f, d))

    return {
        "damage": total_damage,
        "life_fraction": max(0.0, 1.0 - total_damage),
        "failed": total_damage >= 1.0,
        "per_cycle": per_cycle,
    }


def damage_from_histogram(ranges: np.ndarray,
                           counts: np.ndarray,
                           sigma_f: float,
                           b: float) -> dict:
    """Same as miners_rule but accepts pre-binned histogram data."""
    from .rainflow import Cycle
    cycles = [Cycle(range=float(r), mean=0.0, count=float(n))
              for r, n in zip(ranges, counts) if n > 0]
    return miners_rule(cycles, sigma_f, b)
