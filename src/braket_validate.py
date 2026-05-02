#!/usr/bin/env python3
"""
Amazon Braket Hardware Validation Script

Validates trained quantum grokking models on real quantum hardware.
Strategy: Load locally-trained parameters → run inference on Braket devices → compare accuracy.

Supported backends:
  - SV1: Braket cloud simulator (sanity check, ~$5)
  - Rigetti Ankaa-3: Superconducting 84-qubit (~$280 for full validation)
  - IonQ Harmony: Trapped ion 11-qubit (~$8,000 — expensive, optional)

Prerequisites:
  pip install amazon-braket-sdk amazon-braket-default-simulator
  aws configure  # Set up AWS credentials + region (us-east-1 or us-west-1)

Usage:
  # Dry run with local simulator (free, verifies everything works)
  python braket_validate.py --backend local --seeds 0,3,12

  # Cloud simulator sanity check (~$5)
  python braket_validate.py --backend sv1 --seeds 0,3,12 --shots 1000

  # Real hardware — Rigetti (~$280 for 5 seeds)
  python braket_validate.py --backend rigetti --seeds 0,3,12,16,10 --shots 1000

  # Real hardware — IonQ (expensive, ~$8000)
  python braket_validate.py --backend ionq --seeds 0,12 --shots 1000

Cost estimation mode (no jobs submitted):
  python braket_validate.py --backend rigetti --seeds 0,3,12,16,10 --shots 1000 --estimate-only
"""

import os
import sys
import json
import time
import math
import argparse
import numpy as np
from pathlib import Path

# ============================================================
# Configuration
# ============================================================

PROJECT_DIR = Path(__file__).parent
RESULTS_DIR = PROJECT_DIR / "results"
MOD = 23
N_BITS = 5
N_QUBITS = 10
N_LAYERS = 9
TRAIN_FRAC = 0.7

# Braket device ARNs
DEVICE_ARNS = {
    "local": "local",
    "sv1": "arn:aws:braket:::device/quantum-simulator/amazon/sv1",
    "rigetti": "arn:aws:braket:us-west-1::device/qpu/rigetti/Ankaa-3",
    "ionq": "arn:aws:braket:us-east-1::device/qpu/ionq/Harmony",
    "iqm": "arn:aws:braket:eu-north-1::device/qpu/iqm/Garnet",
}

# Cost per shot (approximate, USD)
COST_PER_SHOT = {
    "local": 0.0,
    "sv1": 0.0,  # SV1 charges per minute, not per shot
    "rigetti": 0.00035,
    "ionq": 0.01,
    "iqm": 0.00145,
}

TASK_COST = {
    "local": 0.0,
    "sv1": 0.0,
    "rigetti": 0.30,
    "ionq": 0.30,
    "iqm": 0.30,
}


# ============================================================
# Data loading (mirrors experiment.py)
# ============================================================

def make_mod_data_binary(p, train_frac, seed):
    """Create mod-p addition dataset with binary encoding."""
    n_bits = math.ceil(math.log2(p))
    rng = np.random.RandomState(seed)
    a_all = np.arange(p)
    b_all = np.arange(p)
    aa, bb = np.meshgrid(a_all, b_all, indexing='ij')
    aa, bb = aa.reshape(-1), bb.reshape(-1)
    cc = (aa + bb) % p

    X = np.zeros((p * p, 2 * n_bits), dtype=np.float32)
    for i in range(p * p):
        for bit in range(n_bits):
            X[i, bit] = (aa[i] >> bit) & 1
            X[i, n_bits + bit] = (bb[i] >> bit) & 1

    y = cc.astype(np.int64)
    n = len(y)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)
    return X[idx[:n_train]], y[idx[:n_train]], X[idx[n_train:]], y[idx[n_train:]], n_bits


def load_trained_params(seed, results_dir=RESULTS_DIR):
    """Load trained parameters from the EE tracking results (or parallel results)."""
    # Try EE tracking results first (most reliable, have full trajectories)
    ee_file = results_dir / "ee_tmp" / f"ee_s{seed}.json"
    if ee_file.exists():
        with open(ee_file) as f:
            data = json.load(f)
        # Extract final parameters — these are stored in the training history
        # We need to re-train or save checkpoints. For now, use the parallel results.
        print(f"  Found EE tracking data for seed {seed}")

    # Try 20-seed results
    f20 = results_dir / "9L_no_wd_20seeds.json"
    if f20.exists():
        with open(f20) as f:
            data = json.load(f)
        for run in data.get("quantum_cz_9L_no_wd", []):
            if run.get("seed") == seed:
                return run
    return None


# ============================================================
# CZ gate topology (mirrors experiment.py)
# ============================================================

def get_cz_pairs(n_bits=N_BITS):
    """Reproduce the CZ gate topology from QuantumCZBinary."""
    pairs = []
    n = n_bits
    # Inter-token: matching bits + shifted
    for i in range(n):
        pairs.append((i, n + i))
        pairs.append((i, n + (i + 1) % n))
    # Intra-token: ring
    for offset in [0, n]:
        for i in range(n):
            pairs.append((offset + i, offset + (i + 1) % n))
    return pairs


# ============================================================
# Braket circuit builder
# ============================================================

def build_braket_circuit(x_input, input_scales, rot_params, n_layers=N_LAYERS):
    """Build a Braket circuit from trained parameters for a single input sample.

    Args:
        x_input: binary input vector (10,)
        input_scales: learned input scaling (10,)
        rot_params: learned rotation parameters (200,)
        n_layers: number of circuit layers

    Returns:
        braket.circuits.Circuit
    """
    from braket.circuits import Circuit

    circuit = Circuit()
    nq = N_QUBITS
    cz_pairs = get_cz_pairs()

    # Input encoding
    for i in range(nq):
        angle = float(x_input[i] * input_scales[i])
        if abs(angle) > 1e-10:
            circuit.ry(i, angle)

    # Parameterized layers
    idx = 0
    for layer in range(n_layers):
        for i in range(nq):
            ry_angle = float(rot_params[idx]); idx += 1
            rz_angle = float(rot_params[idx]); idx += 1
            if abs(ry_angle) > 1e-10:
                circuit.ry(i, ry_angle)
            if abs(rz_angle) > 1e-10:
                circuit.rz(i, rz_angle)
        for (a, b) in cz_pairs:
            circuit.cz(a, b)

    # Final rotation
    for i in range(nq):
        ry_angle = float(rot_params[idx]); idx += 1
        rz_angle = float(rot_params[idx]); idx += 1
        if abs(ry_angle) > 1e-10:
            circuit.ry(i, ry_angle)
        if abs(rz_angle) > 1e-10:
            circuit.rz(i, rz_angle)

    return circuit


def shots_to_pauli_z(counts, n_qubits=N_QUBITS, n_shots=1000):
    """Convert measurement counts to PauliZ expectation values.

    Each measurement outcome is a bitstring. PauliZ(i) = P(0 on qubit i) - P(1 on qubit i).
    """
    expectations = np.zeros(n_qubits)
    total = sum(counts.values())

    for bitstring, count in counts.items():
        for i in range(n_qubits):
            # Braket bitstrings: leftmost = qubit 0
            bit = int(bitstring[i])
            expectations[i] += count * (1 - 2 * bit)  # 0→+1, 1→-1

    return expectations / total


# ============================================================
# Inference pipeline
# ============================================================

def run_inference_local(X_test, y_test, input_scales, rot_params, readout_weight,
                        readout_bias):
    """Run inference using local Braket simulator (free, for validation)."""
    from braket.devices import LocalSimulator

    device = LocalSimulator()
    n_test = len(X_test)
    predictions = []

    for i in range(n_test):
        circuit = build_braket_circuit(X_test[i], input_scales, rot_params)
        # Local simulator supports StateVector result type
        from braket.circuits import ResultType
        circuit.state_vector()
        result = device.run(circuit, shots=0).result()
        state = np.array(result.values[0])

        # Compute PauliZ expectations from state vector (exact)
        expectations = np.zeros(N_QUBITS)
        for q in range(N_QUBITS):
            # Trace out all other qubits
            probs = np.abs(state) ** 2
            p0 = 0.0
            for k in range(len(probs)):
                if (k >> q) & 1 == 0:
                    p0 += probs[k]
            expectations[q] = 2 * p0 - 1

        # Apply classical readout
        logits = expectations @ readout_weight.T + readout_bias
        predictions.append(np.argmax(logits))

        if (i + 1) % 20 == 0:
            acc = np.mean(np.array(predictions) == y_test[:len(predictions)])
            print(f"    {i+1}/{n_test} samples, running acc: {acc:.3f}", flush=True)

    predictions = np.array(predictions)
    accuracy = np.mean(predictions == y_test)
    return accuracy, predictions


def run_inference_braket(X_test, y_test, input_scales, rot_params, readout_weight,
                         readout_bias, device_arn, n_shots=1000, s3_folder=None):
    """Run inference on Braket cloud device (simulator or QPU)."""
    from braket.aws import AwsDevice, AwsQuantumTask

    device = AwsDevice(device_arn)
    print(f"  Device: {device.name} ({device.status})")

    if device.status != "ONLINE":
        print(f"  WARNING: Device is {device.status}. Tasks will be queued.")

    n_test = len(X_test)
    tasks = []

    # Submit all circuits as tasks
    print(f"  Submitting {n_test} circuits ({n_shots} shots each)...")
    for i in range(n_test):
        circuit = build_braket_circuit(X_test[i], input_scales, rot_params)
        task = device.run(circuit, shots=n_shots, s3_destination_folder=s3_folder)
        tasks.append(task)
        if (i + 1) % 20 == 0:
            print(f"    Submitted {i+1}/{n_test}", flush=True)

    # Collect results
    print(f"  Waiting for {n_test} tasks to complete...")
    predictions = []
    for i, task in enumerate(tasks):
        result = task.result()
        counts = result.measurement_counts
        expectations = shots_to_pauli_z(counts, N_QUBITS, n_shots)

        # Apply classical readout
        logits = expectations @ readout_weight.T + readout_bias
        predictions.append(np.argmax(logits))

        if (i + 1) % 20 == 0:
            acc = np.mean(np.array(predictions) == y_test[:len(predictions)])
            print(f"    {i+1}/{n_test} results, running acc: {acc:.3f}", flush=True)

    predictions = np.array(predictions)
    accuracy = np.mean(predictions == y_test)
    return accuracy, predictions


# ============================================================
# Parameter extraction (re-train a model and save weights)
# ============================================================

def extract_and_save_params(seed, output_dir):
    """Re-train the model for the given seed and save parameters for Braket."""
    output_file = output_dir / f"braket_params_seed{seed}.json"
    if output_file.exists():
        print(f"  Params already saved: {output_file}")
        with open(output_file) as f:
            return json.load(f)

    print(f"  Re-training seed {seed} to extract parameters...")
    os.environ['OMP_NUM_THREADS'] = '1'

    import torch
    sys.path.insert(0, str(PROJECT_DIR))
    from experiment import QuantumCZBinary, make_mod_data_binary, QUANTUM_LR

    X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(MOD, TRAIN_FRAC, seed)
    X_tr = torch.tensor(X_tr, dtype=torch.float32)
    y_tr = torch.tensor(y_tr, dtype=torch.long)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model = QuantumCZBinary(n_bits, MOD, n_layers=N_LAYERS)

    optimizer = torch.optim.AdamW(model.parameters(), lr=QUANTUM_LR, weight_decay=0.0)
    loss_fn = torch.nn.CrossEntropyLoss()
    rng = np.random.RandomState(seed)

    n_steps = 50000
    batch_size = 64
    n_train = len(X_tr)

    for step in range(n_steps + 1):
        if step % 5000 == 0:
            model.eval()
            with torch.no_grad():
                logits = model(X_tr)
                acc = (logits.argmax(1) == y_tr).float().mean().item()
            print(f"    step {step}: train_acc={acc:.3f}", flush=True)

        if step >= n_steps:
            break

        model.train()
        idx = rng.choice(n_train, batch_size, replace=False)
        optimizer.zero_grad()
        logits = model(X_tr[idx])
        loss = loss_fn(logits, y_tr[idx])
        loss.backward()
        optimizer.step()

    # Extract parameters
    params = {
        "seed": seed,
        "n_layers": N_LAYERS,
        "n_qubits": N_QUBITS,
        "n_bits": N_BITS,
        "mod": MOD,
        "input_scales": model.input_scale.detach().numpy().tolist(),
        "rot_params": model.rot_params.detach().numpy().tolist(),
        "readout_weight": model.readout.weight.detach().numpy().tolist(),
        "readout_bias": model.readout.bias.detach().numpy().tolist(),
        "cz_pairs": get_cz_pairs(),
    }

    # Evaluate locally first
    model.eval()
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_te_t = torch.tensor(y_te, dtype=torch.long)
    with torch.no_grad():
        logits = model(X_te_t)
        sim_acc = (logits.argmax(1) == y_te_t).float().mean().item()
    params["simulator_test_acc"] = sim_acc
    print(f"    Simulator test accuracy: {sim_acc:.3f}")

    with open(output_file, "w") as f:
        json.dump(params, f, indent=2)
    print(f"    Saved: {output_file}")

    return params


# ============================================================
# Cost estimation
# ============================================================

def estimate_cost(backend, seeds, n_shots, n_test=159):
    """Estimate total cost for running on the given backend."""
    n_seeds = len(seeds)
    n_circuits = n_test * n_seeds
    total_shots = n_circuits * n_shots

    shot_cost = total_shots * COST_PER_SHOT.get(backend, 0)
    task_cost = n_circuits * TASK_COST.get(backend, 0)

    if backend == "sv1":
        # SV1: ~$0.075/min, estimate 10 circuits/sec for 10 qubits
        minutes = n_circuits / (10 * 60)
        shot_cost = minutes * 0.075

    total = shot_cost + task_cost

    print(f"\n💰 Cost Estimate for {backend}:")
    print(f"   Seeds: {n_seeds}")
    print(f"   Test samples: {n_test}")
    print(f"   Total circuits: {n_circuits}")
    print(f"   Shots per circuit: {n_shots}")
    print(f"   Total shots: {total_shots:,}")
    if backend == "sv1":
        print(f"   Estimated time: {minutes:.1f} min")
        print(f"   Compute cost: ${shot_cost:.2f}")
    else:
        print(f"   Shot cost: ${shot_cost:.2f}")
        print(f"   Task cost: ${task_cost:.2f}")
    print(f"   ━━━━━━━━━━━━━━━━━━━━")
    print(f"   TOTAL: ${total:.2f}")

    return total


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Braket Hardware Validation")
    parser.add_argument("--backend", type=str, default="local",
                        choices=list(DEVICE_ARNS.keys()),
                        help="Backend: local, sv1, rigetti, ionq, iqm")
    parser.add_argument("--seeds", type=str, default="0,3,12",
                        help="Comma-separated seed list (grokking seeds)")
    parser.add_argument("--shots", type=int, default=1000,
                        help="Number of measurement shots per circuit")
    parser.add_argument("--s3-bucket", type=str, default=None,
                        help="S3 bucket for Braket results (required for cloud)")
    parser.add_argument("--s3-prefix", type=str, default="braket-grokking",
                        help="S3 prefix for results")
    parser.add_argument("--estimate-only", action="store_true",
                        help="Only estimate cost, don't submit jobs")
    parser.add_argument("--skip-retrain", action="store_true",
                        help="Skip re-training, use existing param files")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    backend = args.backend

    print("=" * 60)
    print("BRAKET HARDWARE VALIDATION")
    print(f"Backend: {backend}")
    print(f"Seeds: {seeds}")
    print(f"Shots: {args.shots}")
    print("=" * 60)

    # Cost estimation
    cost = estimate_cost(backend, seeds, args.shots)

    if args.estimate_only:
        print("\n--estimate-only flag set. Exiting.")
        return

    if backend not in ("local",) and cost > 50:
        print(f"\n⚠️  Estimated cost: ${cost:.2f}")
        confirm = input("Proceed? [y/N]: ")
        if confirm.lower() != "y":
            print("Aborted.")
            return

    # Prepare output directory
    output_dir = PROJECT_DIR / "braket_results"
    output_dir.mkdir(exist_ok=True)
    params_dir = output_dir / "params"
    params_dir.mkdir(exist_ok=True)

    # S3 folder for cloud backends
    s3_folder = None
    if backend not in ("local",):
        if not args.s3_bucket:
            print("\nERROR: --s3-bucket required for cloud backends")
            print("Example: --s3-bucket my-braket-bucket")
            return
        s3_folder = (args.s3_bucket, args.s3_prefix)

    results = {"backend": backend, "shots": args.shots, "seeds": {}}

    for seed in seeds:
        print(f"\n{'='*50}")
        print(f"Seed {seed}")
        print(f"{'='*50}")

        # Step 1: Extract/load trained parameters
        if args.skip_retrain:
            param_file = params_dir / f"braket_params_seed{seed}.json"
            if not param_file.exists():
                print(f"  ERROR: {param_file} not found. Run without --skip-retrain first.")
                continue
            with open(param_file) as f:
                params = json.load(f)
        else:
            params = extract_and_save_params(seed, params_dir)

        # Step 2: Prepare test data
        _, _, X_te, y_te, _ = make_mod_data_binary(MOD, TRAIN_FRAC, seed)

        input_scales = np.array(params["input_scales"])
        rot_params = np.array(params["rot_params"])
        readout_weight = np.array(params["readout_weight"])
        readout_bias = np.array(params["readout_bias"])

        # Step 3: Run inference
        print(f"  Running inference on {backend}...")
        t0 = time.time()

        if backend == "local":
            accuracy, predictions = run_inference_local(
                X_te, y_te, input_scales, rot_params,
                readout_weight, readout_bias
            )
        else:
            accuracy, predictions = run_inference_braket(
                X_te, y_te, input_scales, rot_params,
                readout_weight, readout_bias,
                DEVICE_ARNS[backend], args.shots, s3_folder
            )

        elapsed = time.time() - t0
        sim_acc = params.get("simulator_test_acc", None)

        print(f"\n  Results for seed {seed}:")
        print(f"    {backend} accuracy: {accuracy:.3f}")
        if sim_acc:
            print(f"    Simulator accuracy: {sim_acc:.3f}")
            print(f"    Fidelity gap: {sim_acc - accuracy:.3f}")
        print(f"    Time: {elapsed:.1f}s")

        results["seeds"][str(seed)] = {
            "hardware_acc": float(accuracy),
            "simulator_acc": sim_acc,
            "fidelity_gap": float(sim_acc - accuracy) if sim_acc else None,
            "time_seconds": elapsed,
            "predictions": predictions.tolist(),
        }

    # Save results
    results_file = output_dir / f"validation_{backend}.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved: {results_file}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Seed':>6s}  {'Hardware':>10s}  {'Simulator':>10s}  {'Gap':>8s}")
    for seed_str, res in results["seeds"].items():
        hw = f"{res['hardware_acc']:.3f}"
        sim = f"{res['simulator_acc']:.3f}" if res['simulator_acc'] else "N/A"
        gap = f"{res['fidelity_gap']:.3f}" if res['fidelity_gap'] is not None else "N/A"
        print(f"{seed_str:>6s}  {hw:>10s}  {sim:>10s}  {gap:>8s}")


if __name__ == "__main__":
    main()
