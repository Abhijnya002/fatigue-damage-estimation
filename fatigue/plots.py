"""
Visualization helpers for fatigue analysis results.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Optional
from .rainflow import Cycle
from .weibull import WeibullFit, cdf


def plot_signal(signal: np.ndarray,
                title: str = "Load / Stress Signal",
                ax: Optional[plt.Axes] = None) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 3))
    ax.plot(signal, color="#2196F3", linewidth=0.8)
    ax.set_xlabel("Sample")
    ax.set_ylabel("Amplitude")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax


def plot_cycle_histogram(cycles: List[Cycle],
                         bins: int = 32,
                         ax: Optional[plt.Axes] = None) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    ranges = [c.range for c in cycles]
    weights = [c.count for c in cycles]
    ax.hist(ranges, bins=bins, weights=weights,
            color="#4CAF50", edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Cycle Range")
    ax.set_ylabel("Cycle Count")
    ax.set_title("Rainflow Cycle Range Histogram")
    ax.grid(True, alpha=0.3)
    return ax


def plot_sn_curve(sigma_f: float, b: float,
                  ax: Optional[plt.Axes] = None) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    N = np.logspace(3, 9, 300)
    S = 2.0 * sigma_f * N ** b
    ax.loglog(N, S, color="#F44336", linewidth=2)
    ax.set_xlabel("Cycles to Failure N_f")
    ax.set_ylabel("Stress Range S (MPa)")
    ax.set_title("S-N Curve (Basquin)")
    ax.grid(True, which="both", alpha=0.3)
    return ax


def plot_weibull_probability(data: np.ndarray,
                              fit: WeibullFit,
                              ax: Optional[plt.Axes] = None) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    data = np.sort(data)
    n = len(data)
    ranks = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
    y = np.log(np.log(1.0 / (1.0 - ranks)))
    x = np.log(data)

    ax.scatter(x, y, color="#9C27B0", zorder=5, label="Data (median ranks)")

    x_fit = np.linspace(x.min(), x.max(), 200)
    y_fit = fit.shape * x_fit - fit.shape * np.log(fit.scale)
    ax.plot(x_fit, y_fit, "k--", linewidth=1.5, label=f"Fit  β={fit.shape:.2f}  η={fit.scale:.1f}")

    # Annotate B10
    y_10 = np.log(np.log(1.0 / 0.9))
    ax.axhline(y_10, color="orange", linestyle=":", linewidth=1)
    ax.axvline(np.log(fit.b10_life), color="orange", linestyle=":", linewidth=1,
               label=f"B10 = {fit.b10_life:.1f}")

    ax.set_xlabel("ln(Cycles)")
    ax.set_ylabel("ln(ln(1/(1-F)))")
    ax.set_title("Weibull Probability Plot")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def plot_weibull_cdf(fit: WeibullFit,
                     data: Optional[np.ndarray] = None,
                     ax: Optional[plt.Axes] = None) -> plt.Axes:
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    x_max = fit.b50_life * 4
    x = np.linspace(0, x_max, 500)
    F = np.array([cdf(xi, fit.shape, fit.scale) for xi in x])
    ax.plot(x, F * 100, color="#FF9800", linewidth=2, label="CDF F(t)")
    ax.axvline(fit.b10_life, color="red", linestyle="--", linewidth=1,
               label=f"B10 = {fit.b10_life:.1f}")
    ax.axvline(fit.b50_life, color="green", linestyle="--", linewidth=1,
               label=f"B50 = {fit.b50_life:.1f}")

    if data is not None:
        n = len(data)
        emp_x = np.sort(data)
        emp_F = (np.arange(1, n + 1) - 0.3) / (n + 0.4)
        ax.scatter(emp_x, emp_F * 100, color="gray", zorder=5,
                   label="Empirical", s=20)

    ax.set_xlabel("Cycles")
    ax.set_ylabel("Cumulative Failure Probability (%)")
    ax.set_title("Weibull CDF — Lifetime Distribution")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax


def full_report_figure(signal: np.ndarray,
                        cycles: List[Cycle],
                        sigma_f: float,
                        b: float,
                        weibull_fit: WeibullFit,
                        weibull_data: np.ndarray,
                        damage: float) -> plt.Figure:
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle("Fatigue Damage Estimation — Full Report", fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    plot_signal(signal, ax=fig.add_subplot(gs[0, :]))
    plot_cycle_histogram(cycles, ax=fig.add_subplot(gs[1, 0]))
    plot_sn_curve(sigma_f, b, ax=fig.add_subplot(gs[1, 1]))
    plot_weibull_probability(weibull_data, weibull_fit, ax=fig.add_subplot(gs[1, 2]))

    status = "FAILED" if damage >= 1.0 else f"{damage * 100:.2f}% consumed"
    fig.text(0.5, 0.01,
             f"Miner Damage Index D = {damage:.4f}  |  Life: {status}  |  "
             f"Weibull β={weibull_fit.shape:.2f}  η={weibull_fit.scale:.1f}  "
             f"B10={weibull_fit.b10_life:.0f}  B50={weibull_fit.b50_life:.0f}",
             ha="center", fontsize=9, color="#333")
    return fig
