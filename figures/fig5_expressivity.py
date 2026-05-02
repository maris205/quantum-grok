#!/usr/bin/env python3
"""Figure 5: Parameter efficiency — params vs train accuracy at 5k steps."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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

with open(os.path.join(DATA, 'expressivity.json')) as f:
    data = json.load(f)

def get_train_at_5k(entry):
    steps = entry['steps']
    curve = entry['train_acc_curve']
    for i, s in enumerate(steps):
        if s >= 5000:
            return curve[i]
    return curve[-1]

# --- Quantum circuits ---
q_keys = ['quantum_1L', 'quantum_3L', 'quantum_6L', 'quantum_9L', 'quantum_12L']
q_labels = ['1L', '3L', '6L', '9L', '12L']
q_params = [data[k]['n_params'] for k in q_keys]
q_acc = [get_train_at_5k(data[k]) for k in q_keys]

# --- Classical transformers ---
c_keys = ['classical_d4', 'classical_d8', 'classical_d16', 'classical_d32']
c_labels = ['d=4', 'd=8', 'd=16', 'd=32']
c_params = [data[k]['n_params'] for k in c_keys]
c_acc = [get_train_at_5k(data[k]) for k in c_keys]

# --- MLPs ---
m_keys = ['mlp_647p', 'mlp_773p', 'mlp_907p', 'mlp_1523p']
m_params = [data[k]['n_params'] for k in m_keys]
m_acc = [get_train_at_5k(data[k]) for k in m_keys]

fig, ax = plt.subplots(figsize=(4.5, 3.0))

# Quantum: circles + line
ax.plot(q_params, q_acc, 'o-', color='#2166AC', linewidth=1.2, markersize=6,
        label='Quantum circuit', zorder=5)
for i, lbl in enumerate(q_labels):
    offset = (0, 8) if q_acc[i] < 0.95 else (0, -12)
    ax.annotate(lbl, xy=(q_params[i], q_acc[i]), fontsize=7, color='#2166AC',
                ha='center', xytext=offset, textcoords='offset points')

# Classical: squares + line
ax.plot(c_params, c_acc, 's-', color='#D95F02', linewidth=1.2, markersize=6,
        label='Transformer', zorder=5)
for i, lbl in enumerate(c_labels):
    offset = (0, -12) if c_acc[i] > 0.5 else (0, 8)
    ax.annotate(lbl, xy=(c_params[i], c_acc[i]), fontsize=7, color='#D95F02',
                ha='center', xytext=offset, textcoords='offset points')

# MLP: triangles + line
ax.plot(m_params, m_acc, '^-', color='#4DAF4A', linewidth=1.2, markersize=6,
        label='MLP', zorder=5)

# 100% reference line
ax.axhline(1.0, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)
ax.text(250, 1.015, '100%', fontsize=7, color='gray', va='bottom')

ax.set_xscale('log')
ax.set_xlabel('Number of parameters')
ax.set_ylabel('Train accuracy at 5k steps')
ax.set_ylim(0.15, 1.08)
ax.set_xlim(200, 20000)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.legend(loc='lower right', frameon=False)

plt.tight_layout()
out = '/root/autodl-tmp/quan_tf1/figures/fig5_expressivity.pdf'
fig.savefig(out)
print(f'Saved {out}')
plt.close(fig)
