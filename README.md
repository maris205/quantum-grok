# Unitarity Enables Grokking

**Entanglement Phase Transitions in Quantum Circuits on Modular Arithmetic**

Parameterized quantum circuits with CZ entangling gates grok modular arithmetic (mod-23 addition) at 1/31 the parameter count of classical transformers — but only when weight decay is removed. Unitarity provides implicit regularization that substitutes for weight decay, and entanglement entropy acts as an order parameter for the grokking transition.

## Key Findings

| Model | Params | WD | Grok Rate | Mean Test Acc |
|-------|--------|-----|-----------|---------------|
| Quantum 9L | 463 | 0.0 | **5/20 (25%)** | 68.7% |
| Quantum 9L | 463 | 0.1 | 0/10 (0%) | 42.3% |
| Classical TF | 14,304 | 1.0 | **5/5 (100%)** | 99.7% |
| Classical TF | 14,304 | 0.0 | 0/3 (0%) | 44.6% |

- **Unitarity as implicit regularization**: Removing weight decay helps quantum circuits (Mann-Whitney *p* = 0.003) but kills classical grokking — a clear asymmetry.
- **Entanglement entropy sweet spot**: Grokking occurs when EE is in range 3.1–4.1. Overshooting (EE > 4.2) causes catastrophic forgetting ("grok then ungrok").
- **Entanglement is necessary**: Removing CZ gates (product state) drops test accuracy from 19% to 0.2%.
- **Parameter efficiency**: A 463-param quantum circuit groks where a 444-param classical transformer cannot even learn.

## Repository Structure

```
quantum-grokking/
├── src/
│   ├── experiment.py            # Main experiment code (all models + training)
│   ├── statistical_analysis.py  # Bootstrap CIs, Mann-Whitney, Fisher's exact
│   └── braket_validate.py       # Amazon Braket hardware validation script
├── scripts/
│   ├── parallel_runner.py       # Parallel execution (multi-seed, multi-core)
│   ├── run_grok_confirmation.py # 9L×20 + 12L×10 confirmation runs
│   └── ee_tracking_parallel.py  # Parallel entanglement entropy tracking
├── results/                     # All experiment results (JSON)
├── figures/                     # Publication figures (PDF + generation scripts)
├── paper/                       # LaTeX source + compiled PDF
│   ├── main.tex
│   ├── main.pdf
│   ├── references.bib
│   └── sections/
└── README.md
```

## Quick Start

### Requirements

```bash
pip install torch pennylane pennylane-lightning numpy scipy matplotlib seaborn
```

### Run a single experiment

```bash
# Pilot: quick sanity check (~5 min)
python src/experiment.py --experiment pilot --output_dir results

# Main comparison: quantum CZ vs classical transformer
python src/experiment.py --experiment main --output_dir results --n_steps 20000

# Deep quantum without weight decay (the key experiment)
python src/experiment.py --experiment deep_quantum_no_wd --output_dir results
```

### Parallel execution (recommended)

Quantum simulation is CPU-bound and each seed is independent. Use the parallel runner to maximize throughput:

```bash
# 9-layer, no weight decay, 10 seeds, 30k steps, 10 parallel jobs
python scripts/parallel_runner.py --layers 9 --seeds 10 --n_steps 30000 \
    --wd 0.0 --max_parallel 10 --output_dir results
```

### Reproduce the full grokking confirmation

```bash
# Phase 1: 9L × 20 seeds × 50k steps (no WD) → ~50h on 12 cores
# Phase 2: 12L × 10 seeds × 50k steps (no WD) → ~65h on 12 cores
python scripts/run_grok_confirmation.py
```

### Generate figures

```bash
cd figures
python fig1_learning_curves.py
python fig2_wd_ablation.py
python fig3_entanglement_entropy.py
python fig4_ungrok.py
python fig5_expressivity.py
```

### Statistical analysis

```bash
python src/statistical_analysis.py
```

### Hardware validation (Amazon Braket)

```bash
pip install amazon-braket-sdk

# Cost estimate only
python src/braket_validate.py --backend rigetti --seeds 0,3,12,16,10 \
    --shots 1000 --estimate-only

# Local dry run (free)
python src/braket_validate.py --backend local --seeds 0,3,12

# Rigetti QPU (~$280)
python src/braket_validate.py --backend rigetti --seeds 0,3,12,16,10 \
    --shots 1000 --s3-bucket your-bucket
```

## Experiments

| # | Experiment | Key Result |
|---|-----------|------------|
| 1 | Quantum 3L vs Classical TF | 3L too shallow (0% grok, 19% test) |
| 2 | Product state ablation | CZ gates necessary (19% vs 0.2%) |
| 3 | Unitary classical baseline | Unitarity alone too constraining (9% test) |
| 4 | Weight decay ablation | WD hurts quantum, helps classical |
| 5 | Entanglement entropy (3L) | EE saturates without grokking |
| 6 | Classical scaling (mod-97) | Classical grokking at larger scale |
| 7 | Deep quantum + WD | 9L/12L still don't grok with WD |
| 8 | Expressivity analysis | Quantum more parameter-efficient than classical |
| 9 | **Grokking confirmation** | **9L no-WD: 5/20 grok; 12L: 3/10 grok** |
| 10 | **EE tracking** | **EE sweet spot 3.1–4.1; overshoot → forgetting** |
| 11 | 9L with-WD (10 seeds) | 0/10 grok, confirms WD prevents quantum grokking |

## Architecture

```
Input: a, b ∈ {0, ..., 22}
  ↓ binary encoding (5 bits each)
[q0 q1 q2 q3 q4 | q5 q6 q7 q8 q9]
  ↓ learned input scaling (×π)
  ↓ 9 layers of:
    RY/RZ rotations (per qubit)
    CZ entangling gates:
      - intra-token ring: (0-1-2-3-4-0), (5-6-7-8-9-5)
      - cross-token: (0,5)(1,6)(2,7)(3,8)(4,9) + shifted
  ↓ final RY/RZ rotations
  ↓ PauliZ expectations (10 values)
  ↓ Linear(10, 23) classifier
Output: (a + b) mod 23
```

**Total parameters**: 463 (200 rotation + 10 input scale + 253 readout)

## Citation

```bibtex
@article{quantum-grokking-2026,
  title={Unitarity Enables Grokking: Entanglement Phase Transitions
         in Quantum Circuits on Modular Arithmetic},
  year={2026}
}
```

## License

MIT
