#!/usr/bin/env python3
"""Figure 2: WD ablation — violin + strip plot for 4 conditions."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import json, os, glob
from scipy import stats

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

DATA = '/root/autodl-tmp/quan_tf1/results'

# --- Condition 1: Quantum no-WD (9L, 20 seeds) ---
with open(os.path.join(DATA, '9L_no_wd_20seeds.json')) as f:
    nowd_data = json.load(f)
quantum_nowd = [s['test_acc'][-1] for s in nowd_data['quantum_cz_9L_no_wd']]

# --- Condition 2: Quantum WD=0.1 (9L, 10 seeds from parallel_tmp) ---
quantum_wd = []
for fp in sorted(glob.glob(os.path.join(DATA, 'parallel_tmp', 'L9_s*.json'))):
    with open(fp) as f:
        d = json.load(f)
    quantum_wd.append(d['test_acc'][-1])

# --- Condition 3: Classical WD=1.0 (from main_mod23, grok_transformer, 5 seeds) ---
with open(os.path.join(DATA, 'main_mod23.json')) as f:
    main_data = json.load(f)
classical_wd = [s['test_acc'][-1] for s in main_data['grok_transformer']]

# --- Condition 4: Classical no-WD (from ablation_wd, 3 seeds) ---
with open(os.path.join(DATA, 'ablation_wd.json')) as f:
    abl_data = json.load(f)
classical_nowd = [s['test_acc'][-1] for s in abl_data['classical_no_wd']]

# Labels
labels = [
    f'Quantum\nno WD\n(n={len(quantum_nowd)})',
    f'Quantum\nWD=0.1\n(n={len(quantum_wd)})',
    f'Classical\nWD=1.0\n(n={len(classical_wd)})',
    f'Classical\nno WD\n(n={len(classical_nowd)})',
]
all_data = [quantum_nowd, quantum_wd, classical_wd, classical_nowd]
positions = [1, 2, 3, 4]

colors = ['#4393C3', '#2166AC', '#F4A582', '#D95F02']

fig, ax = plt.subplots(figsize=(4.5, 3.0))

# Violin plot
parts = ax.violinplot(all_data, positions=positions, showextrema=False, showmedians=False, widths=0.6)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(colors[i])
    pc.set_alpha(0.3)
    pc.set_edgecolor(colors[i])

# Strip (jittered scatter) + median lines
for i, (pos, d) in enumerate(zip(positions, all_data)):
    d = np.array(d)
    jitter = np.random.default_rng(42).uniform(-0.12, 0.12, size=len(d))
    ax.scatter(pos + jitter, d, s=18, color=colors[i], alpha=0.7, zorder=5, edgecolors='white', linewidths=0.3)
    # median
    med = np.median(d)
    ax.plot([pos - 0.2, pos + 0.2], [med, med], color='black', linewidth=1.5, zorder=6)

# Mann-Whitney between quantum no-WD vs quantum WD
stat, pval = stats.mannwhitneyu(quantum_nowd, quantum_wd, alternative='two-sided')
# Annotation bracket
y_top = max(max(quantum_nowd), max(quantum_wd)) + 0.04
bracket_y = y_top + 0.02
ax.plot([1, 1, 2, 2], [y_top, bracket_y, bracket_y, y_top], color='black', linewidth=0.8)
if pval < 0.001:
    ptext = f'p < 0.001'
elif pval < 0.01:
    ptext = f'p = {pval:.3f}'
else:
    ptext = f'p = {pval:.2f}'
ax.text(1.5, bracket_y + 0.01, ptext, ha='center', va='bottom', fontsize=7)

ax.set_xticks(positions)
ax.set_xticklabels(labels)
ax.set_ylabel('Final test accuracy')
ax.set_ylim(-0.05, 1.15)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
out = '/root/autodl-tmp/quan_tf1/figures/fig2_wd_ablation.pdf'
fig.savefig(out)
print(f'Saved {out}')
print(f'Mann-Whitney U={stat:.1f}, p={pval:.4f}')
print(f'Quantum no-WD: median={np.median(quantum_nowd):.3f}, mean={np.mean(quantum_nowd):.3f}')
print(f'Quantum WD=0.1: median={np.median(quantum_wd):.3f}, mean={np.mean(quantum_wd):.3f}')
plt.close(fig)
