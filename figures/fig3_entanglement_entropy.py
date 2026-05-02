#!/usr/bin/env python3
"""Figure 3: Entanglement entropy — 2-panel (trajectories + scatter)."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import json, os

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 10,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

DATA = '/root/autodl-tmp/quan_tf1/results'

with open(os.path.join(DATA, 'ee_tracking_grok_seeds.json')) as f:
    data = json.load(f)

# Color scheme by category
cat_colors = {
    'GROK':    '#2166AC',   # blue
    'CONTROL': '#4DAF4A',   # green
    'UNGROK':  '#E31A1C',   # red
}
cat_styles = {
    'GROK':    '-',
    'CONTROL': '--',
    'UNGROK':  '-.',
}

seed_order = ['seed_0_grok', 'seed_3_grok', 'seed_12_grok', 'seed_16_grok',
              'seed_17_control', 'seed_7_control', 'seed_6_ungrok']

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8))

# --- Panel (a): EE trajectories ---
grok_markers_plotted = set()
for name in seed_order:
    d = data[name]
    cat = d['category']
    color = cat_colors[cat]
    style = cat_styles[cat]
    seed_num = d['seed']
    steps = d['step']
    ee = d['entanglement_entropy']

    ax1.plot(steps, ee, color=color, linestyle=style, linewidth=1.0, alpha=0.85)

    # Label at end of line
    ax1.annotate(f's{seed_num}', xy=(steps[-1], ee[-1]),
                 fontsize=6, color=color, va='center',
                 xytext=(4, 0), textcoords='offset points')

    # Mark grok step for GROK seeds (peak test acc step)
    if cat == 'GROK':
        peak_idx = d['test_acc'].index(max(d['test_acc']))
        grok_s = steps[peak_idx]
        grok_ee = ee[peak_idx]
        ax1.plot(grok_s, grok_ee, marker='v', color=color, markersize=5, zorder=5)

# Custom legend
legend_handles = [
    mpatches.Patch(facecolor=cat_colors['GROK'], label='Grok'),
    mpatches.Patch(facecolor=cat_colors['CONTROL'], label='Control'),
    mpatches.Patch(facecolor=cat_colors['UNGROK'], label='Ungrok'),
]
ax1.legend(handles=legend_handles, loc='lower right', frameon=False, fontsize=7)

ax1.set_xlabel('Training step')
ax1.set_ylabel('Entanglement entropy')
ax1.set_title('(a) EE trajectories')
ax1.set_xlim(left=0)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# --- Panel (b): Scatter EE vs final test accuracy ---
for name in seed_order:
    d = data[name]
    cat = d['category']
    color = cat_colors[cat]
    seed_num = d['seed']
    final_test = d['test_acc'][-1]

    if cat == 'GROK':
        # EE at grok step (peak test)
        peak_idx = d['test_acc'].index(max(d['test_acc']))
        ee_val = d['entanglement_entropy'][peak_idx]
        marker = 'o'
    else:
        # Final EE
        ee_val = d['entanglement_entropy'][-1]
        marker = 's' if cat == 'CONTROL' else 'X'

    ax2.scatter(ee_val, final_test, color=color, marker=marker, s=50, zorder=5,
                edgecolors='black', linewidths=0.5)
    ax2.annotate(f's{seed_num}', xy=(ee_val, final_test),
                 fontsize=6, color=color,
                 xytext=(5, 3), textcoords='offset points')

# Sweet spot band (EE 3.1 - 4.1)
ax2.axvspan(3.1, 4.1, alpha=0.12, color='#2166AC', zorder=0)
ax2.text(3.6, 0.05, 'Sweet spot', ha='center', fontsize=7, color='#2166AC', alpha=0.8, style='italic')

ax2.set_xlabel('Entanglement entropy')
ax2.set_ylabel('Final test accuracy')
ax2.set_title('(b) EE vs. generalization')
ax2.set_ylim(-0.05, 1.05)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# Legend for markers
from matplotlib.lines import Line2D
marker_handles = [
    Line2D([0], [0], marker='o', color='w', markerfacecolor=cat_colors['GROK'],
           markeredgecolor='black', markersize=7, label='Grok'),
    Line2D([0], [0], marker='s', color='w', markerfacecolor=cat_colors['CONTROL'],
           markeredgecolor='black', markersize=7, label='Control'),
    Line2D([0], [0], marker='X', color='w', markerfacecolor=cat_colors['UNGROK'],
           markeredgecolor='black', markersize=7, label='Ungrok'),
]
ax2.legend(handles=marker_handles, loc='upper left', frameon=False, fontsize=7)

plt.tight_layout()
out = '/root/autodl-tmp/quan_tf1/figures/fig3_entanglement_entropy.pdf'
fig.savefig(out)
print(f'Saved {out}')
plt.close(fig)
