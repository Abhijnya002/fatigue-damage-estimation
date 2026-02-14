# Fatigue Damage Estimation Tool

A Python implementation of the full fatigue-life analysis pipeline used in
suspension-component durability engineering:

1. **Rainflow cycle counting** (ASTM E1049-85)
2. **Miner's Rule** linear damage accumulation
3. **Weibull analysis** for lifetime distributions
4. **Accelerated duty-cycle** acceleration factor

---

## Background

When a mechanical component (e.g. a suspension arm) is loaded by a random
time-varying signal, it accumulates damage that eventually causes fatigue
failure.  Three classical methods are combined here:

| Step | Method | What it answers |
|------|--------|-----------------|
| Extract cycles | Rainflow counting | How many cycles of each amplitude? |
| Sum damage | Miner's Rule | What fraction of life is consumed? |
| Model life scatter | Weibull analysis | What is the lifetime distribution? |

---

## Project Structure

```
.
├── fatigue/
│   ├── __init__.py      # public API re-exports
│   ├── rainflow.py      # ASTM E1049-85 rainflow counter
│   ├── damage.py        # Miner's Rule + Basquin S-N curve
│   ├── weibull.py       # two-parameter Weibull fit + reliability functions
│   └── plots.py         # matplotlib visualisations
├── run_analysis.py      # main entry point / demo
├── requirements.txt
└── README.md
```

---

## Quick Start

### Install dependencies

```bash
pip install -r requirements.txt
```

Requires Python ≥ 3.9.

### Run the built-in demo

```bash
python run_analysis.py
```

This generates a synthetic 4 096-sample suspension load signal, runs the
full pipeline, and opens an interactive matplotlib figure.

### Save the report to a file

```bash
python run_analysis.py --save report.png
```

### Use your own signal (single-column CSV)

```bash
python run_analysis.py --csv data/my_signal.csv --save output.png
```

---

## Sample Output

```
============================================================
  FATIGUE DAMAGE ESTIMATION TOOL
============================================================

[1] Rainflow Counting
    Signal length   : 4096 samples
    Cycles detected : 331
    Total cycles    : 324.5  (half + full combined)
    Top-5 ranges    : [401.9, 397.0, 368.2, 357.9, 354.9]

[2] Miner's Rule Damage (σ_f=948.0 MPa, b=-0.092)
    Damage index D       = 0.000001
    Life consumed        = 0.0001 %
    Remaining life       = 99.9999 %
    Component status     : OK

[3] Weibull Analysis (n=30 failure specimens)
    Shape β              = 2.269
    Scale η (63.2% life) = 1,267,983 cycles
    B10 life             = 470,374 cycles
    B50 life (median)    = 1,078,874 cycles
    MTTF                 = 1,123,170 cycles
    R² (probability fit) = 0.9589

[4] Accelerated Duty Cycle
    Acceleration factor  = 12.10×  (3× compressed test)
    Normal life B50      = 1,078,874 cycles
    Equivalent test life = 89,174 cycles
```

The report figure contains five panels:

- **Top row** — full load/stress time history
- **Bottom left** — rainflow range histogram (cycle count per range bin)
- **Bottom centre** — Basquin S-N curve on log-log axes
- **Bottom right** — Weibull probability plot with median-rank regression

---

## Theory

### 1  Rainflow Cycle Counting

Rainflow counting reduces a random load history into a set of closed
hysteresis loops, each described by a **range** and a **mean**.  The
implementation follows ASTM E1049-85:

1. Reduce the signal to its turning-point (peaks/valleys) sequence.
2. Use a stack-based algorithm: when the current range X ≥ previous
   range Y, extract a cycle of amplitude Y and pop it from the stack.
3. Any unmatched points at the end contribute half-cycles.

Output is a list of `Cycle(range, mean, count)` objects where `count`
is 0.5 for a half-cycle and 1.0 for a full cycle.

### 2  S-N Curve (Basquin Relation)

The number of cycles to failure N_f at a given stress amplitude σ_a is
modelled by the Basquin equation:

```
σ_a  =  σ_f  ×  (2 N_f)^b
```

Rearranged for N_f:

```
N_f  =  0.5 × (σ_a / σ_f)^(1/b)
```

| Parameter | Symbol | Default | Meaning |
|-----------|--------|---------|---------|
| Fatigue strength coefficient | σ_f | 948 MPa | Intercept of S-N curve |
| Fatigue strength exponent | b | −0.092 | Slope of S-N curve (negative) |

Default values correspond to **SAE 1045 steel**, a common suspension alloy.
Change them in `run_analysis.py`:

```python
SIGMA_F = 948.0   # MPa
B       = -0.092
```

### 3  Miner's Rule

Linear damage accumulation sums the fractional damage from each cycle:

```
D  =  Σ  (n_i / N_f,i)
```

- n_i  = number of cycles at range i (from rainflow counting)
- N_f,i = cycles to failure at range i (from S-N curve)

**Failure is predicted when D ≥ 1.**  Miner's Rule is conservative (it
ignores load sequence effects) but is the industry-standard first
approximation.

### 4  Two-Parameter Weibull Analysis

The Weibull distribution models the scatter in fatigue life across
multiple identical components:

```
F(t)  =  1 − exp(−(t/η)^β)
```

| Parameter | Symbol | Meaning |
|-----------|--------|---------|
| Shape (Weibull slope) | β | Failure mode: β<1 infant mortality, β≈1 random, β>1 wear-out |
| Scale (characteristic life) | η | Life at which 63.2 % of components have failed |

Parameters are estimated by **median rank regression** on Weibull
probability paper (Benard's approximation for median ranks).

Key outputs:

| Metric | Description |
|--------|-------------|
| B10 life | Life by which 10 % of components fail (design target) |
| B50 life | Median life (50 % failure) |
| MTTF | Mean time to failure = η × Γ(1 + 1/β) |
| R² | Goodness-of-fit on linearised Weibull plot |

### 5  Acceleration Factor

For accelerated durability testing the acceleration factor relates
normal-duty life L_n to accelerated-test life L_a:

```
AF  =  (L_n / L_a)^β
```

A higher Weibull shape β amplifies the acceleration — components with
steep wear-out failure modes benefit most from compressed testing.

---

## Using the Python API Directly

```python
import numpy as np
from fatigue import count_cycles, miners_rule, weibull_fit

# 1. Rainflow counting
signal = np.loadtxt("my_signal.csv")
cycles = count_cycles(signal)

# 2. Miner's Rule
result = miners_rule(cycles, sigma_f=948, b=-0.092)
print(f"Damage index: {result['damage']:.4f}")
print(f"Failed: {result['failed']}")

# 3. Weibull fit on failure data
failure_cycles = np.array([800_000, 950_000, 1_100_000, 1_300_000, 1_600_000])
wfit = weibull_fit(failure_cycles)
print(f"β={wfit.shape:.2f}  η={wfit.scale:.0f}  B10={wfit.b10_life:.0f}")

# 4. Reliability at a given life
from fatigue import reliability
r = reliability(1_000_000, wfit.shape, wfit.scale)
print(f"Survival probability at 1 M cycles: {r*100:.1f}%")
```

---

## Limitations & Assumptions

- **Miner's Rule** ignores sequence effects (high-then-low ≠ low-then-high in
  reality).  For more accuracy, consider the Corten–Dolan or
  non-linear damage models.
- **Basquin S-N** does not model a fatigue limit (infinite-life below a
  threshold).  Add an endurance limit check if required for your material.
- **Weibull fit** uses MRR (least squares); maximum-likelihood estimation
  is more statistically efficient for small samples.
- The synthetic signal is for demonstration only.  Replace it with measured
  strain-gauge or accelerometer data from physical testing.

---

## References

1. ASTM E1049-85 — *Standard Practices for Cycle Counting in Fatigue Analysis*
2. Miner, M.A. (1945) — *Cumulative Damage in Fatigue*, J. Applied Mechanics
3. Basquin, O.H. (1910) — *The exponential law of endurance tests*
4. Weibull, W. (1951) — *A Statistical Distribution Function of Wide Applicability*
5. Shigley's Mechanical Engineering Design, 10th ed., Chapter 6
