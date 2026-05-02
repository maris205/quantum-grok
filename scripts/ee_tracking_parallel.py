#!/usr/bin/env python3
"""Parallel EE tracking: each seed as a separate process."""

import os
import sys
import json
import time
import subprocess
import glob

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

SCRIPT_TEMPLATE = """
import os, json, time, sys
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
import numpy as np

sys.path.insert(0, '{project_dir}')
from experiment import make_mod_data_binary, QuantumCZBinary, QUANTUM_LR

seed = {seed}
n_layers = 9
n_steps = 50000
p = 23
category = "{category}"

X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, 0.7, seed)
if not isinstance(X_tr, torch.Tensor):
    X_tr = torch.tensor(X_tr, dtype=torch.float32)
    y_tr = torch.tensor(y_tr, dtype=torch.long)
    X_te = torch.tensor(X_te, dtype=torch.float32)
    y_te = torch.tensor(y_te, dtype=torch.long)

torch.manual_seed(seed); np.random.seed(seed)
model = QuantumCZBinary(n_bits, p, n_layers=n_layers, track_ee=True)

optimizer = torch.optim.AdamW(model.parameters(), lr=QUANTUM_LR, weight_decay=0.0)
loss_fn = torch.nn.CrossEntropyLoss()
n_train = len(X_tr)
rng = np.random.RandomState(seed)
batch_size = 64
log_every = 500

history = {{
    "step": [], "train_loss": [], "train_acc": [], "test_acc": [],
    "entanglement_entropy": [], "seed": seed, "category": category,
    "n_params": model.count_params(), "n_layers": n_layers,
}}

t0 = time.time()
for step in range(n_steps + 1):
    if step % log_every == 0:
        model.eval()
        with torch.no_grad():
            logits_tr = model(X_tr)
            loss_tr = loss_fn(logits_tr, y_tr).item()
            acc_tr = (logits_tr.argmax(1) == y_tr).float().mean().item()
            logits_te = model(X_te)
            acc_te = (logits_te.argmax(1) == y_te).float().mean().item()

        # Mean EE over 20 samples
        ee_vals = []
        for i in range(min(20, n_train)):
            ee = model.get_entanglement_entropy(X_tr[i])
            ee_vals.append(ee)
        mean_ee = float(np.mean(ee_vals))

        history["step"].append(step)
        history["train_loss"].append(loss_tr)
        history["train_acc"].append(acc_tr)
        history["test_acc"].append(acc_te)
        history["entanglement_entropy"].append(mean_ee)

        print(f"  step {{step:5d}}: loss={{loss_tr:.4f}} train={{acc_tr:.3f}} "
              f"test={{acc_te:.3f}} EE={{mean_ee:.4f}}", flush=True)

    if step >= n_steps:
        break

    model.train()
    idx = rng.choice(n_train, batch_size, replace=False)
    optimizer.zero_grad()
    logits = model(X_tr[idx])
    loss = loss_fn(logits, y_tr[idx])
    loss.backward()
    optimizer.step()

history["wallclock"] = time.time() - t0
history["grok_step"] = None
for i, acc in enumerate(history["test_acc"]):
    if acc >= 0.9:
        history["grok_step"] = history["step"][i]
        break

with open('{out_path}', 'w') as f:
    json.dump(history, f)
print(f"DONE: seed={{seed}} ({{category}}) grok={{history['grok_step']}} "
      f"test={{history['test_acc'][-1]:.3f}} {{history['wallclock']/3600:.1f}}h", flush=True)
"""


def main():
    seeds_info = [
        (0, "GROK"), (3, "GROK"), (12, "GROK"), (16, "GROK"),
        (6, "UNGROK"), (7, "CONTROL"), (17, "CONTROL"),
    ]

    tmp_dir = os.path.join(PROJECT_DIR, "results", "ee_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    procs = {}
    for seed, category in seeds_info:
        out_path = os.path.join(tmp_dir, f"ee_s{seed}.json")
        script_path = os.path.join(tmp_dir, f"ee_s{seed}.py")
        code = SCRIPT_TEMPLATE.format(
            project_dir=PROJECT_DIR, seed=seed,
            category=category, out_path=out_path,
        )
        with open(script_path, "w") as f:
            f.write(code)

        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        proc = subprocess.Popen(
            ["python3", "-u", script_path],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
        )
        procs[f"s{seed}_{category}"] = {"proc": proc, "seed": seed, "cat": category, "out": out_path}
        print(f"Started: seed {seed} ({category}) PID {proc.pid}", flush=True)

    print(f"\n{len(procs)} parallel jobs launched", flush=True)

    # Wait for all
    while procs:
        done = []
        for key, info in procs.items():
            ret = info["proc"].poll()
            if ret is not None:
                stdout = info["proc"].stdout.read().decode().strip()
                stderr = info["proc"].stderr.read().decode().strip()
                if ret == 0:
                    last_line = stdout.split('\n')[-1] if stdout else "no output"
                    print(f"OK: {key} — {last_line}", flush=True)
                else:
                    print(f"FAIL: {key} (exit {ret}) — {stderr[-200:]}", flush=True)
                done.append(key)
        for k in done:
            del procs[k]
        if procs:
            time.sleep(60)

    # Merge
    print("\nMerging results...", flush=True)
    results = {"meta": {"mod": 23, "n_layers": 9, "n_steps": 50000}}
    for f in sorted(glob.glob(os.path.join(tmp_dir, "ee_s*.json"))):
        with open(f) as fh:
            h = json.load(fh)
        key = f"seed_{h['seed']}_{h['category'].lower()}"
        results[key] = h
        print(f"  {key}: grok={h['grok_step']} test={h['test_acc'][-1]:.3f}", flush=True)

    with open(os.path.join(PROJECT_DIR, "results", "ee_tracking_grok_seeds.json"), "w") as f:
        json.dump(results, f)
    print("Saved: results/ee_tracking_grok_seeds.json", flush=True)


if __name__ == "__main__":
    main()
