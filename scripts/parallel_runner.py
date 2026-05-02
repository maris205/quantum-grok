#!/usr/bin/env python3
"""Parallel runner: launches each (depth, seed) as a separate process.
Merges results when all finish. Maximizes throughput on many-core machines."""

import os
import sys
import json
import time
import subprocess
import argparse
from pathlib import Path

SCRIPT = """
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
    make_mod_data_binary, QuantumCZBinary, train_quantum,
    QUANTUM_LR
)

n_layers = {n_layers}
seed = {seed}
n_steps = {n_steps}
wd = {wd}
p = {mod}
frac = {frac}
batch_size = {batch_size}

X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, frac, seed)
torch.manual_seed(seed); np.random.seed(seed)
model = QuantumCZBinary(n_bits, p, n_layers=n_layers)

t0 = time.time()
h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                  n_steps, QUANTUM_LR, wd,
                  batch_size, 500, mini_batch_seed=seed)
h["wallclock"] = time.time() - t0
h["n_layers"] = n_layers
h["seed"] = seed
h["wd"] = wd

out_path = '{out_path}'
with open(out_path, 'w') as f:
    json.dump(h, f)
print(f"DONE: {n_layers}L seed={seed} grok={{h['grok_step']}} te={{h['test_acc'][-1]:.3f}} {{h['wallclock']:.0f}}s")
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mod", type=int, default=23)
    parser.add_argument("--frac", type=float, default=0.7)
    parser.add_argument("--n_steps", type=int, default=30000)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--layers", type=str, default="9,12")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--wd", type=float, default=0.0)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--max_parallel", type=int, default=10)
    args = parser.parse_args()

    layers = [int(x) for x in args.layers.split(",")]
    project_dir = os.path.dirname(os.path.abspath(__file__))
    tmp_dir = os.path.join(args.output_dir, "parallel_tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    # Generate all jobs
    jobs = []
    for n_layers in layers:
        for seed in range(args.seeds):
            out_path = os.path.join(tmp_dir, f"L{n_layers}_s{seed}.json")
            script_path = os.path.join(tmp_dir, f"L{n_layers}_s{seed}.py")
            code = SCRIPT.format(
                project_dir=project_dir,
                n_layers=n_layers, seed=seed,
                n_steps=args.n_steps, wd=args.wd,
                mod=args.mod, frac=args.frac,
                batch_size=args.batch_size,
                out_path=out_path,
            )
            with open(script_path, "w") as f:
                f.write(code)
            jobs.append({
                "n_layers": n_layers, "seed": seed,
                "script": script_path, "out": out_path,
            })

    print(f"Launching {len(jobs)} jobs, max {args.max_parallel} parallel")
    print(f"Layers: {layers}, Seeds: {args.seeds}, Steps: {args.n_steps}, WD: {args.wd}")

    # Launch in batches
    running = {}
    completed = []
    job_idx = 0
    t0 = time.time()

    while job_idx < len(jobs) or running:
        # Launch new jobs
        while job_idx < len(jobs) and len(running) < args.max_parallel:
            job = jobs[job_idx]
            env = os.environ.copy()
            env["OMP_NUM_THREADS"] = "1"
            proc = subprocess.Popen(
                ["python3", job["script"]],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=env
            )
            key = f"{job['n_layers']}L_s{job['seed']}"
            running[key] = {"proc": proc, "job": job, "start": time.time()}
            print(f"  Started: {key} (PID {proc.pid})")
            job_idx += 1

        # Check for completion
        done_keys = []
        for key, info in running.items():
            ret = info["proc"].poll()
            if ret is not None:
                stdout = info["proc"].stdout.read().decode()
                stderr = info["proc"].stderr.read().decode()
                elapsed = time.time() - info["start"]
                if ret == 0:
                    print(f"  Finished: {key} in {elapsed/3600:.1f}h — {stdout.strip()}")
                else:
                    print(f"  FAILED: {key} (exit {ret}) — {stderr[-200:]}")
                completed.append(info["job"])
                done_keys.append(key)

        for k in done_keys:
            del running[k]

        if running:
            time.sleep(30)

    # Merge results
    print(f"\nAll done in {(time.time()-t0)/3600:.1f}h. Merging...")
    results = {"meta": {"mod": args.mod, "wd": args.wd, "n_steps": args.n_steps}}
    for job in jobs:
        key = f"quantum_cz_{job['n_layers']}L_no_wd"
        if key not in results:
            results[key] = []
        try:
            with open(job["out"]) as f:
                h = json.load(f)
            results[key].append(h)
        except Exception as e:
            print(f"  Missing: {job['out']} — {e}")

    out_file = os.path.join(args.output_dir, "deep_quantum_no_wd.json")
    with open(out_file, "w") as f:
        json.dump(results, f)
    print(f"Saved: {out_file}")

    # Print summary
    for key in sorted(results):
        if key == "meta":
            continue
        runs = results[key]
        test_accs = [r["test_acc"][-1] for r in runs]
        groks = [r["grok_step"] for r in runs]
        print(f"\n{key}: {len(runs)} seeds")
        for r in runs:
            print(f"  seed {r['seed']}: grok={r['grok_step']} te={r['test_acc'][-1]:.3f}")


if __name__ == "__main__":
    main()
