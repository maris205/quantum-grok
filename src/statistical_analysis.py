#!/usr/bin/env python3
"""Statistical analysis of grokking results + grok detection fix."""

import json
import numpy as np
from pathlib import Path


def load_results(path):
    with open(path) as f:
        return json.load(f)


def bootstrap_ci(data, n_boot=10000, ci=0.95):
    """Bootstrap confidence interval for the mean."""
    data = np.array(data)
    means = [np.mean(np.random.choice(data, len(data), replace=True)) for _ in range(n_boot)]
    lo = np.percentile(means, (1 - ci) / 2 * 100)
    hi = np.percentile(means, (1 + ci) / 2 * 100)
    return np.mean(data), lo, hi


def bootstrap_rate_ci(successes, total, n_boot=10000, ci=0.95):
    """Bootstrap CI for a rate (proportion)."""
    data = [1] * successes + [0] * (total - successes)
    data = np.array(data)
    rates = [np.mean(np.random.choice(data, len(data), replace=True)) for _ in range(n_boot)]
    lo = np.percentile(rates, (1 - ci) / 2 * 100)
    hi = np.percentile(rates, (1 + ci) / 2 * 100)
    return successes / total, lo, hi


def mann_whitney(x, y):
    """Mann-Whitney U test."""
    from scipy.stats import mannwhitneyu
    stat, p = mannwhitneyu(x, y, alternative='two-sided')
    return stat, p


def fisher_exact(a, b, c, d):
    """Fisher's exact test for 2x2 table."""
    from scipy.stats import fisher_exact
    table = [[a, b], [c, d]]
    odds, p = fisher_exact(table)
    return odds, p


def main():
    np.random.seed(42)

    # Load 9L results
    r9 = load_results("results/9L_no_wd_20seeds.json")
    runs_9L = r9["quantum_cz_9L_no_wd"]

    # Load 12L results
    r12 = load_results("results/12L_no_wd_10seeds.json")
    runs_12L = r12["quantum_cz_12L_no_wd"]

    # Load deep_quantum (with WD) for comparison
    rdq = load_results("results/deep_quantum.json")

    # Load original main results
    # rmain = load_results("results/main.json")

    print("=" * 70)
    print("STATISTICAL ANALYSIS OF QUANTUM GROKKING RESULTS")
    print("=" * 70)

    # 1. Fix grok detection: require test_acc > 50% at grok step
    print("\n1. GROK DETECTION FIX")
    print("-" * 40)

    def is_real_grok(run, threshold=0.5):
        """Grok is real only if test acc > threshold at grok step."""
        if run["grok_step"] is None:
            return False
        # Find test acc at grok step
        grok_idx = None
        for i, s in enumerate(run["step"]):
            if s >= run["grok_step"]:
                grok_idx = i
                break
        if grok_idx is None:
            return False
        return run["test_acc"][grok_idx] > threshold

    # 9L analysis
    real_groks_9L = [r for r in runs_9L if is_real_grok(r)]
    false_groks_9L = [r for r in runs_9L if r["grok_step"] is not None and not is_real_grok(r)]

    print(f"\n9L (20 seeds):")
    print(f"  Original grok count: {sum(1 for r in runs_9L if r['grok_step'] is not None)}")
    print(f"  Real groks (test>50%): {len(real_groks_9L)}")
    print(f"  False positives: {len(false_groks_9L)}")
    for r in false_groks_9L:
        print(f"    seed {r['seed']}: grok_step={r['grok_step']}, test={r['test_acc'][-1]:.3f}, train={r['train_acc'][-1]:.3f}")
    for r in real_groks_9L:
        print(f"    REAL grok seed {r['seed']}: step={r['grok_step']}, test={r['test_acc'][-1]:.3f}")

    # 12L analysis
    real_groks_12L = [r for r in runs_12L if is_real_grok(r)]
    false_groks_12L = [r for r in runs_12L if r["grok_step"] is not None and not is_real_grok(r)]

    print(f"\n12L (10 seeds):")
    print(f"  Original grok count: {sum(1 for r in runs_12L if r['grok_step'] is not None)}")
    print(f"  Real groks (test>50%): {len(real_groks_12L)}")
    print(f"  False positives: {len(false_groks_12L)}")
    for r in real_groks_12L:
        print(f"    REAL grok seed {r['seed']}: step={r['grok_step']}, test={r['test_acc'][-1]:.3f}")

    # 2. Bootstrap CIs
    print("\n\n2. BOOTSTRAP CONFIDENCE INTERVALS (95%)")
    print("-" * 40)

    # Grok rate CIs
    rate_9L, lo_9L, hi_9L = bootstrap_rate_ci(len(real_groks_9L), 20)
    rate_12L, lo_12L, hi_12L = bootstrap_rate_ci(len(real_groks_12L), 10)
    print(f"\n9L grok rate:  {rate_9L:.1%} [{lo_9L:.1%}, {hi_9L:.1%}]")
    print(f"12L grok rate: {rate_12L:.1%} [{lo_12L:.1%}, {hi_12L:.1%}]")

    # Test accuracy CIs
    test_9L = [r["test_acc"][-1] for r in runs_9L]
    test_12L = [r["test_acc"][-1] for r in runs_12L]
    mean_9L, lo_t9, hi_t9 = bootstrap_ci(test_9L)
    mean_12L, lo_t12, hi_t12 = bootstrap_ci(test_12L)
    print(f"\n9L mean test acc:  {mean_9L:.3f} [{lo_t9:.3f}, {hi_t12:.3f}]")
    print(f"12L mean test acc: {mean_12L:.3f} [{lo_t12:.3f}, {hi_t12:.3f}]")

    # Grok step CIs (for grokking seeds only)
    if len(real_groks_9L) >= 3:
        grok_steps_9L = [r["grok_step"] for r in real_groks_9L]
        mean_gs, lo_gs, hi_gs = bootstrap_ci(grok_steps_9L)
        print(f"\n9L mean grok step: {mean_gs:.0f} [{lo_gs:.0f}, {hi_gs:.0f}]")

    # 3. Statistical tests
    print("\n\n3. STATISTICAL TESTS")
    print("-" * 40)

    # Mann-Whitney: quantum no-WD vs quantum with-WD (test accuracy)
    # Get 9L with-WD results from deep_quantum
    if "quantum_cz_9L" in rdq:
        test_9L_wd = [r["test_acc"][-1] for r in rdq["quantum_cz_9L"]]
        # Use first 5 seeds of no-WD for fair comparison
        test_9L_nowd_5 = [r["test_acc"][-1] for r in runs_9L[:5]]
        try:
            stat, p = mann_whitney(test_9L_nowd_5, test_9L_wd)
            print(f"\nMann-Whitney U: 9L no-WD vs 9L with-WD (test acc)")
            print(f"  no-WD (n=5): {np.mean(test_9L_nowd_5):.3f} ± {np.std(test_9L_nowd_5):.3f}")
            print(f"  with-WD (n=5): {np.mean(test_9L_wd):.3f} ± {np.std(test_9L_wd):.3f}")
            print(f"  U={stat:.1f}, p={p:.4f} {'***' if p<0.001 else '**' if p<0.01 else '*' if p<0.05 else 'ns'}")
        except Exception as e:
            print(f"  Error: {e}")

    # Fisher's exact: grok rate quantum no-WD vs classical no-WD
    # Classical no-WD: 0/3 grokked (from ablation_wd)
    # Quantum 9L no-WD: 5/20 grokked
    odds, p = fisher_exact(len(real_groks_9L), 20 - len(real_groks_9L), 0, 3)
    print(f"\nFisher's exact: quantum 9L no-WD grok rate vs classical no-WD")
    print(f"  Quantum: {len(real_groks_9L)}/20, Classical: 0/3")
    print(f"  OR={odds:.2f}, p={p:.4f}")

    # Fisher's exact: quantum no-WD vs quantum with-WD
    n_grok_wd = 0  # 0/5 from deep_quantum 9L with WD
    odds2, p2 = fisher_exact(len(real_groks_9L), 20 - len(real_groks_9L), n_grok_wd, 5)
    print(f"\nFisher's exact: quantum 9L no-WD vs quantum 9L with-WD grok rate")
    print(f"  no-WD: {len(real_groks_9L)}/20, with-WD: 0/5")
    print(f"  OR={odds2:.2f}, p={p2:.4f}")

    # 4. Grokking vs non-grokking seed analysis
    print("\n\n4. GROKKING vs NON-GROKKING SEED ANALYSIS (9L)")
    print("-" * 40)

    grok_seeds = real_groks_9L
    nogrok_seeds = [r for r in runs_9L if not is_real_grok(r)]

    # Compare final train accuracy
    grok_train = [r["train_acc"][-1] for r in grok_seeds]
    nogrok_train = [r["train_acc"][-1] for r in nogrok_seeds]
    print(f"\nFinal train acc:")
    print(f"  Grokking seeds (n={len(grok_seeds)}): {np.mean(grok_train):.3f} ± {np.std(grok_train):.3f}")
    print(f"  Non-grokking (n={len(nogrok_seeds)}): {np.mean(nogrok_train):.3f} ± {np.std(nogrok_train):.3f}")

    # Compare early training dynamics (train acc at step 1000)
    def get_acc_at_step(run, target_step):
        for i, s in enumerate(run["step"]):
            if s >= target_step:
                return run["train_acc"][i]
        return None

    for check_step in [1000, 5000, 10000]:
        grok_early = [get_acc_at_step(r, check_step) for r in grok_seeds]
        nogrok_early = [get_acc_at_step(r, check_step) for r in nogrok_seeds]
        grok_early = [x for x in grok_early if x is not None]
        nogrok_early = [x for x in nogrok_early if x is not None]
        if grok_early and nogrok_early:
            print(f"\nTrain acc at step {check_step}:")
            print(f"  Grokking: {np.mean(grok_early):.3f} ± {np.std(grok_early):.3f}")
            print(f"  Non-grok: {np.mean(nogrok_early):.3f} ± {np.std(nogrok_early):.3f}")

    # Compare test acc trajectories
    grok_test_final = [r["test_acc"][-1] for r in grok_seeds]
    nogrok_test_final = [r["test_acc"][-1] for r in nogrok_seeds]
    print(f"\nFinal test acc:")
    print(f"  Grokking: {np.mean(grok_test_final):.3f} ± {np.std(grok_test_final):.3f}")
    print(f"  Non-grok: {np.mean(nogrok_test_final):.3f} ± {np.std(nogrok_test_final):.3f}")

    # 5. Summary
    print("\n\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"""
Corrected grok rates (test>50% criterion):
  9L no-WD:  {len(real_groks_9L)}/20 = {len(real_groks_9L)/20:.0%} [{lo_9L:.0%}, {hi_9L:.0%}]
  12L no-WD: {len(real_groks_12L)}/10 = {len(real_groks_12L)/10:.0%} [{lo_12L:.0%}, {hi_12L:.0%}]
  9L with-WD: 0/5 = 0%
  Classical with-WD: 5/5 = 100%
  Classical no-WD: 0/3 = 0%

Key statistical results:
  Quantum no-WD vs with-WD grok rate: Fisher p={p2:.4f}
  Quantum no-WD vs classical no-WD: Fisher p={p:.4f}
""")

    # Save analysis
    analysis = {
        "9L_no_wd": {
            "n_seeds": 20,
            "real_groks": len(real_groks_9L),
            "false_positives": len(false_groks_9L),
            "grok_rate": len(real_groks_9L) / 20,
            "grok_rate_ci": [lo_9L, hi_9L],
            "mean_test": float(mean_9L),
            "test_ci": [float(lo_t9), float(hi_t9)],
            "grok_seeds": [r["seed"] for r in real_groks_9L],
            "grok_steps": [r["grok_step"] for r in real_groks_9L],
        },
        "12L_no_wd": {
            "n_seeds": 10,
            "real_groks": len(real_groks_12L),
            "grok_rate": len(real_groks_12L) / 10,
            "grok_rate_ci": [lo_12L, hi_12L],
            "mean_test": float(mean_12L),
            "grok_seeds": [r["seed"] for r in real_groks_12L],
        },
    }
    with open("results/statistical_analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)
    print("Saved: results/statistical_analysis.json")


if __name__ == "__main__":
    main()
