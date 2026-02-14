"""
Main entry point — run a complete fatigue damage estimation analysis.

Usage:
    python run_analysis.py                         # synthetic suspension signal
    python run_analysis.py --csv data/signal.csv   # load a CSV file (single column)
    python run_analysis.py --save report.png       # save figure instead of displaying
"""

import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt

from fatigue import (
    count_cycles, miners_rule, weibull_fit,
    acceleration_factor,
)
from fatigue.plots import full_report_figure


# ---------------------------------------------------------------------------
# Material / component constants (SAE 1045 steel, suspension arm defaults)
# ---------------------------------------------------------------------------
SIGMA_F = 948.0   # fatigue strength coefficient (MPa)
B       = -0.092  # fatigue strength exponent

# ---------------------------------------------------------------------------
# Synthetic signal generator (simulates a suspension load history)
# ---------------------------------------------------------------------------

def synthetic_suspension_signal(n_samples: int = 4096,
                                 seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 60, n_samples)

    # Road profile: superposition of several harmonics + random roughness
    low_freq  = 120 * np.sin(2 * np.pi * 1.2 * t)
    mid_freq  =  60 * np.sin(2 * np.pi * 4.5 * t + 0.8)
    high_freq =  25 * np.sin(2 * np.pi * 11.0 * t + 1.3)
    pot_holes = np.zeros(n_samples)
    for _ in range(8):
        idx = rng.integers(0, n_samples)
        pot_holes[idx] = rng.choice([-1, 1]) * rng.uniform(80, 180)

    noise = rng.normal(0, 15, n_samples)
    signal = low_freq + mid_freq + high_freq + pot_holes + noise

    # Smooth pot-hole spikes with a short window
    from numpy.lib.stride_tricks import sliding_window_view
    kernel = np.ones(5) / 5
    signal = np.convolve(signal, kernel, mode="same")
    return signal


# ---------------------------------------------------------------------------
# Synthetic failure dataset for Weibull (30 components tested to failure)
# ---------------------------------------------------------------------------

def synthetic_failure_data(n: int = 30, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Weibull with shape=2.8, scale=1_200_000 cycles
    beta, eta = 2.8, 1_200_000
    u = rng.uniform(0, 1, n)
    return eta * (-np.log(1 - u)) ** (1 / beta)


# ---------------------------------------------------------------------------
# Analysis pipeline
# ---------------------------------------------------------------------------

def run(signal: np.ndarray, failure_data: np.ndarray, save_path) -> None:
    print("=" * 60)
    print("  FATIGUE DAMAGE ESTIMATION TOOL")
    print("=" * 60)

    # 1. Rainflow counting
    cycles = count_cycles(signal)
    print(f"\n[1] Rainflow Counting")
    print(f"    Signal length   : {len(signal)} samples")
    print(f"    Cycles detected : {len(cycles)}")
    total_half = sum(c.count for c in cycles)
    print(f"    Total cycles    : {total_half:.1f}  (half + full combined)")

    top5 = sorted(cycles, key=lambda c: c.range, reverse=True)[:5]
    print(f"    Top-5 ranges    : {[round(c.range, 1) for c in top5]}")

    # 2. Miner's Rule
    result = miners_rule(cycles, SIGMA_F, B)
    print(f"\n[2] Miner's Rule Damage (σ_f={SIGMA_F} MPa, b={B})")
    print(f"    Damage index D       = {result['damage']:.6f}")
    print(f"    Life consumed        = {result['damage'] * 100:.4f} %")
    print(f"    Remaining life       = {result['life_fraction'] * 100:.4f} %")
    print(f"    Component status     : {'*** FAILED ***' if result['failed'] else 'OK'}")

    # 3. Weibull
    wfit = weibull_fit(failure_data)
    print(f"\n[3] Weibull Analysis (n={len(failure_data)} failure specimens)")
    print(f"    Shape β              = {wfit.shape:.3f}")
    print(f"    Scale η (63.2% life) = {wfit.scale:,.0f} cycles")
    print(f"    B10 life             = {wfit.b10_life:,.0f} cycles")
    print(f"    B50 life (median)    = {wfit.b50_life:,.0f} cycles")
    print(f"    MTTF                 = {wfit.mttf:,.0f} cycles")
    print(f"    R² (probability fit) = {wfit.r_squared:.4f}")

    # 4. Acceleration factor (example: 3× accelerated test)
    af = acceleration_factor(wfit.shape,
                             life_normal=wfit.b50_life,
                             life_accelerated=wfit.b50_life / 3)
    print(f"\n[4] Accelerated Duty Cycle")
    print(f"    Acceleration factor  = {af:.2f}×  (3× compressed test)")
    print(f"    Normal life B50      = {wfit.b50_life:,.0f} cycles")
    print(f"    Equivalent test life = {wfit.b50_life / af:,.0f} cycles")

    print("\n" + "=" * 60)

    # 5. Plot
    fig = full_report_figure(signal, cycles, SIGMA_F, B, wfit, failure_data,
                             result["damage"])
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[+] Report saved to: {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Fatigue Damage Estimation Tool")
    parser.add_argument("--csv",  metavar="FILE", help="Path to single-column CSV signal file")
    parser.add_argument("--save", metavar="FILE", help="Save report figure to file (PNG/PDF)")
    args = parser.parse_args()

    if args.csv:
        try:
            signal = np.loadtxt(args.csv, delimiter=",").flatten()
            print(f"Loaded signal from {args.csv}  ({len(signal)} samples)")
        except Exception as e:
            print(f"Error loading CSV: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        signal = synthetic_suspension_signal()
        print("Using synthetic suspension load signal (no --csv provided).")

    failure_data = synthetic_failure_data()
    run(signal, failure_data, args.save)


if __name__ == "__main__":
    main()
