#!/usr/bin/env python3
"""Figure 4: Ungrokking case study (seed 6) — dual y-axis with phase annotations."""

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
    'legend.fontsize': 8,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
})

DATA = '/root/autodl-tmp/quan_tf1/results'

with open(os.path.join(DATA, 'ee_tracking_grok_seeds.json')) as f:
    data = json.load(f)

d = data['seed_6_ungrok']
steps = np.array(d['step'])
train_acc = np.array(d['train_acc'])
test_acc = np.array(d['test_acc'])
ee = np.array(d['entanglement_entropy'])

fig, ax1 = plt.subplots(figsize=(5.0, 2.8))

# Left axis: accuracy
c_train = '#2166AC'
c_test  = '#D95F02'
c_ee    = '#7570B3'

ax1.plot(steps, train_acc, color=c_train, linewidth=1.2, label='Train acc')
ax1.plot(steps, test_acc,  color=c_test,  linewidth=1.2, label='Test acc')
ax1.set_xlabel('Training step')
ax1.set_ylabel('Accuracy')
ax1.set_ylim(-0.05, 1.1)
ax1.set_xlim(0, steps[-1])

# Right axis: EE
ax2 = ax1.twinx()
ax2.plot(steps, ee, color=c_ee, linewidth=1.2, linestyle='--', label='EE')
ax2.set_ylabel('Entanglement entropy', color=c_ee)
ax2.tick_params(axis='y', labelcolor=c_ee)
ax2.set_ylim(1.5, 4.8)

# Key markers
grok_step = 14500  # peak test acc
forgetting_onset = 21000  # test drops below 0.8

ax1.axvline(grok_step, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)
ax1.axvline(forgetting_onset, color='gray', linestyle=':', linewidth=0.8, alpha=0.6)

# Phase annotations with colored spans
phase_alpha = 0.06
# Phase 1: Memorization (0 to grok)
ax1.axvspan(0, grok_step, alpha=phase_alpha, color='#66C2A5', zorder=0)
ax1.text(grok_step / 2, 1.04, 'Memorization', ha='center', fontsize=7,
         color='#1B7837', weight='bold')

# Phase 2: Grokking (grok to forgetting)
ax1.axvspan(grok_step, forgetting_onset, alpha=phase_alpha, color='#FC8D62', zorder=0)
ax1.text((grok_step + forgetting_onset) / 2, 1.04, 'Grokking', ha='center', fontsize=7,
         color='#D95F02', weight='bold')

# Phase 3: Catastrophic Forgetting (forgetting to end)
ax1.axvspan(forgetting_onset, steps[-1], alpha=phase_alpha, color='#E78AC3', zorder=0)
ax1.text((forgetting_onset + steps[-1]) / 2, 1.04, 'Catastrophic\nforgetting',
         ha='center', fontsize=7, color='#E31A1C', weight='bold', linespacing=0.9)

# Combined legend
from matplotlib.lines import Line2D
lines = [
    Line2D([0], [0], color=c_train, linewidth=1.2, label='Train acc'),
    Line2D([0], [0], color=c_test,  linewidth=1.2, label='Test acc'),
    Line2D([0], [0], color=c_ee,    linewidth=1.2, linestyle='--', label='EE'),
]
ax1.legend(handles=lines, loc='center left', frameon=False, fontsize=7,
           bbox_to_anchor=(0.0, 0.45))

ax1.spines['top'].set_visible(False)
ax2.spines['top'].set_visible(False)

plt.tight_layout()
out = '/root/autodl-tmp/quan_tf1/figures/fig4_ungrok.pdf'
fig.savefig(out)
print(f'Saved {out}')
plt.close(fig)
