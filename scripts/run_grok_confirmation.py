#!/usr/bin/env python3
"""Run 9L×20seeds then 12L×10seeds sequentially in batches of 10 parallel."""

import os
import sys
import json
import time
import subprocess
from pathlib import Path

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
from experiment import (
    make_mod_data_binary, QuantumCZBinary, train_quantum, QUANTUM_LR
)

n_layers = {n_layers}
seed = {seed}
n_steps = {n_steps}
p = {mod}

X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, 0.7, seed)
torch.manual_seed(seed); np.random.seed(seed)
model = QuantumCZBinary(n_bits, p, n_layers=n_layers)

t0 = time.time()
h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                  n_steps, QUANTUM_LR, 0.0, 64, 500, mini_batch_seed=seed)
h["wallclock"] = time.time() - t0
h["n_layers"] = n_layers
h["seed"] = seed
h["wd"] = 0.0

with open('{out_path}', 'w') as f:
    json.dump(h, f)
print(f"DONE: {{n_layers}}L seed={{seed}} grok={{h['grok_step']}} "
      f"train={{h['train_acc'][-1]:.3f}} test={{h['test_acc'][-1]:.3f}} {{h['wallclock']:.0f}}s",
      flush=True)
"""


def run_batch(jobs, max_parallel=10):
    """Run a batch of jobs with max parallelism."""
    running = {}
    completed = []
    idx = 0

    while idx < len(jobs) or running:
        while idx < len(jobs) and len(running) < max_parallel:
            job = jobs[idx]
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            env["MKL_NUM_THREADS"] = "1"
            proc = subprocess.Popen(
                ["python3", "-u", job["script"]],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env
            )
            key = f"{job['n_layers']}L_s{job['seed']}"
            running[key] = {"proc": proc, "job": job, "start": time.time()}
            print(f"  Started: {key} (PID {proc.pid})", flush=True)
            idx += 1

        done_keys = []
        for key, info in running.items():
            ret = info["proc"].poll()
            if ret is not None:
                stdout = info["proc"].stdout.read().decode().strip()
                stderr = info["proc"].stderr.read().decode().strip()
                elapsed = time.time() - info["start"]
                if ret == 0:
                    print(f"  OK: {key} ({elapsed/3600:.1f}h) — {stdout}", flush=True)
                else:
                    print(f"  FAIL: {key} (exit {ret}) — {stderr[-300:]}", flush=True)
                completed.append(info["job"])
                done_keys.append(key)

        for k in done_keys:
            del running[k]

        if running:
            time.sleep(30)

    return completed


def make_jobs(n_layers, seeds, n_steps, tmp_dir):
    jobs = []
    for seed in seeds:
        out_path = os.path.join(tmp_dir, f"L{n_layers}_s{seed}.json")
        script_path = os.path.join(tmp_dir, f"L{n_layers}_s{seed}.py")
        code = SCRIPT_TEMPLATE.format(
            project_dir=PROJECT_DIR, n_layers=n_layers, seed=seed,
            n_steps=n_steps, mod=23, out_path=out_path,
        )
        with open(script_path, "w") as f:
            f.write(code)
        jobs.append({"n_layers": n_layers, "seed": seed,
                      "script": script_path, "out": out_path})
    return jobs


def merge_results(tmp_dir, pattern, out_file):
    results = {"meta": {"mod": 23, "wd": 0.0}}
    import glob
    for f in sorted(glob.glob(os.path.join(tmp_dir, pattern))):
        with open(f) as fh:
            h = json.load(fh)
        key = f"quantum_cz_{h['n_layers']}L_no_wd"
        if key not in results:
            results[key] = []
        results[key].append(h)

    with open(out_file, "w") as f:
        json.dump(results, f)

    for key in sorted(results):
        if key == "meta":
            continue
        runs = results[key]
        groks = [r for r in runs if r["grok_step"] is not None]
        test_accs = [r["test_acc"][-1] for r in runs]
        mean_te = sum(test_accs) / len(test_accs)
        print(f"\n{key}: {len(runs)} seeds, {len(groks)}/{len(runs)} grokked, mean test={mean_te:.3f}")
        for r in sorted(runs, key=lambda x: x["seed"]):
            print(f"  seed {r['seed']}: grok={r['grok_step']} train={r['train_acc'][-1]:.3f} test={r['test_acc'][-1]:.3f}")

    return results


def main():
    tmp_dir = os.path.join(PROJECT_DIR, "results", "parallel_tmp2")
    os.makedirs(tmp_dir, exist_ok=True)
    t0 = time.time()

    # Phase 1: 9L × 20 seeds × 50k steps
    print("=" * 60, flush=True)
    print("PHASE 1: 9L × 20 seeds × 50k steps, WD=0", flush=True)
    print("=" * 60, flush=True)
    jobs_9L = make_jobs(9, list(range(20)), 50000, tmp_dir)
    run_batch(jobs_9L, max_parallel=10)

    print("\n--- 9L Results ---", flush=True)
    merge_results(tmp_dir, "L9_*.json", os.path.join(PROJECT_DIR, "results", "9L_no_wd_20seeds.json"))

    # Phase 2: 12L × 10 seeds × 50k steps
    print("\n" + "=" * 60, flush=True)
    print("PHASE 2: 12L × 10 seeds × 50k steps, WD=0", flush=True)
    print("=" * 60, flush=True)
    jobs_12L = make_jobs(12, list(range(10)), 50000, tmp_dir)
    run_batch(jobs_12L, max_parallel=10)

    print("\n--- 12L Results ---", flush=True)
    merge_results(tmp_dir, "L12_*.json", os.path.join(PROJECT_DIR, "results", "12L_no_wd_10seeds.json"))

    total_h = (time.time() - t0) / 3600
    print(f"\n{'=' * 60}", flush=True)
    print(f"ALL DONE in {total_h:.1f}h", flush=True)


if __name__ == "__main__":
    main()
