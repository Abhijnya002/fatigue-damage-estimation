"""
Two-parameter Weibull analysis for fatigue life / cycle data.
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class WeibullFit:
    shape: float        # beta  (shape / Weibull slope)
    scale: float        # eta   (characteristic life, 63.2 % failure point)
    r_squared: float    # linear regression quality on Weibull probability paper
    b10_life: float     # life at 10 % probability of failure
    b50_life: float     # median life (50 % probability of failure)
    mttf: float         # mean time to failure


def fit(data: np.ndarray) -> WeibullFit:
    """
    Fit a two-parameter Weibull distribution to failure / cycle data using
    linear least squares on Weibull probability paper (median rank regression).

    Args:
        data: 1-D array of cycle counts or lifetimes at failure (all > 0).

    Returns:
        WeibullFit dataclass.
    """
    data = np.sort(np.asarray(data, dtype=float))
    n = len(data)
    if n < 2:
        raise ValueError("Need at least 2 data points for Weibull fitting.")

    # Median rank (Benard's approximation): F(i) = (i - 0.3) / (n + 0.4)
    ranks = (np.arange(1, n + 1) - 0.3) / (n + 0.4)

    # Linearise: ln(ln(1/(1-F))) = beta * ln(x) - beta * ln(eta)
    y = np.log(np.log(1.0 / (1.0 - ranks)))
    x = np.log(data)

    coeffs = np.polyfit(x, y, 1)
    beta = coeffs[0]
    eta = np.exp(-coeffs[1] / beta)

    # R² on linearised scale
    y_pred = np.polyval(coeffs, x)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    # Characteristic lives
    def _inv_cdf(p: float) -> float:
        return eta * (-np.log(1.0 - p)) ** (1.0 / beta)

    from scipy.special import gamma as _gamma
    mttf = eta * _gamma(1.0 + 1.0 / beta)

    return WeibullFit(
        shape=beta,
        scale=eta,
        r_squared=r2,
        b10_life=_inv_cdf(0.10),
        b50_life=_inv_cdf(0.50),
        mttf=mttf,
    )


def reliability(t: float, shape: float, scale: float) -> float:
    """R(t) = exp(-(t/eta)^beta)"""
    return np.exp(-(t / scale) ** shape)


def cdf(t: float, shape: float, scale: float) -> float:
    """F(t) = 1 - R(t)"""
    return 1.0 - reliability(t, shape, scale)


def acceleration_factor(shape: float,
                        life_normal: float,
                        life_accelerated: float) -> float:
    """
    Acceleration factor AF = (L_normal / L_accelerated)^beta.
    Used in accelerated duty-cycle development.
    """
    return (life_normal / life_accelerated) ** shape
