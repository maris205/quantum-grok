#!/usr/bin/env python3
"""Figure 1: Learning curves — 3-panel (quantum grok, quantum control, classical grok)."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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

# --- Load data ---
with open(os.path.join(DATA, 'ee_tracking_grok_seeds.json')) as f:
    ee_data = json.load(f)

with open(os.path.join(DATA, 'main_mod23.json')) as f:
    main_data = json.load(f)

# Seeds
seed0 = ee_data['seed_0_grok']
seed7 = ee_data['seed_7_control']
classical = main_data['grok_transformer'][0]  # first seed

# Grok steps
# seed_0: peak test at step 23500
s0_grok_step = seed0['step'][seed0['test_acc'].index(max(seed0['test_acc']))]
# classical: grok_step from data
cl_grok_step = classical['grok_step']

# --- Plot ---
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)

c_train = '#2166AC'  # blue
c_test  = '#D95F02'  # orange

def plot_panel(ax, steps, train_acc, test_acc, title, grok_step=None, xlabel=True):
    ax.plot(steps, train_acc, color=c_train, linewidth=1.2, label='Train')
    ax.plot(steps, test_acc,  color=c_test,  linewidth=1.2, label='Test')
    if grok_step is not None:
        ax.axvline(grok_step, color='gray', linestyle='--', linewidth=0.8, alpha=0.7,
                   label=f'Grok step ({grok_step:,})')
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel('Training step')
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(left=0)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Panel (a): quantum grok (seed 0)
plot_panel(axes[0], seed0['step'], seed0['train_acc'], seed0['test_acc'],
           '(a) Quantum (grok)', grok_step=s0_grok_step)
axes[0].set_ylabel('Accuracy')
axes[0].legend(loc='lower right', frameon=False, fontsize=7)

# Panel (b): quantum control (seed 7)
plot_panel(axes[1], seed7['step'], seed7['train_acc'], seed7['test_acc'],
           '(b) Quantum (no grok)')
axes[1].legend(loc='lower right', frameon=False, fontsize=7)

# Panel (c): classical grok
plot_panel(axes[2], classical['step'], classical['train_acc'], classical['test_acc'],
           '(c) Classical transformer', grok_step=cl_grok_step)
axes[2].legend(loc='right', frameon=False, fontsize=7)

plt.tight_layout()
out = '/root/autodl-tmp/quan_tf1/figures/fig1_learning_curves.pdf'
fig.savefig(out)
print(f'Saved {out}')
plt.close(fig)
