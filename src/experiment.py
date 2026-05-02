"""
Entanglement is All You Need: Quantum Circuits Grok Modular Arithmetic
via Entanglement Phase Transitions

FINAL experiment suite. Settings confirmed via pilot experiments:
- mod-23 (primary), binary encoding (5 bits/token = 10 qubits)
- Classical baseline: 1-layer transformer, d=32, ~14K params
- Grokking confirmed at ~11.5k steps (classical, frac=0.7, wd=1.0)
- Quantum: 10-qubit CZ circuit, ~17ms/sample, mini-batch training

Experiments:
1. Main: Quantum CZ vs Classical Transformer (mod-23)
2. Ablation: {quantum, classical} x {±weight decay}
3. Product state ablation (no CZ gates)
4. Unitary-constrained classical baseline
5. Entanglement entropy tracking
6. Scaling: mod-97 (classical only, reference)
"""

import os
import json
import time
import argparse
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pennylane as qml
import warnings
warnings.filterwarnings("ignore")

# ============================================================
# Per-model hyperparameters (from EXPERIMENT_PLAN.md)
# ============================================================
QUANTUM_LR = 0.05
QUANTUM_WD = 0.1
CLASSICAL_LR = 1e-3
CLASSICAL_WD = 1.0

# Per-experiment seeds and steps (from EXPERIMENT_PLAN.md)
EXP_SEEDS = {"main": 5, "product_state": 3, "unitary": 5,
             "ablation_wd": 3, "entanglement": 1, "scaling_classical": 5}
EXP_STEPS = {"main": 20000, "product_state": 15000, "unitary": 20000,
             "ablation_wd": 20000, "entanglement": 15000, "scaling_classical": 50000}


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mod", type=int, default=23)
    parser.add_argument("--train_frac", type=float, default=0.7)
    parser.add_argument("--n_seeds", type=int, default=10)
    parser.add_argument("--n_steps", type=int, default=30000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--wd", type=float, default=1.0)
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Mini-batch size (for quantum models)")
    parser.add_argument("--d_model", type=int, default=32)
    parser.add_argument("--q_layers", type=int, default=3)
    parser.add_argument("--log_every", type=int, default=200)
    parser.add_argument("--ee_every", type=int, default=1000)
    parser.add_argument("--experiment", type=str, default="all",
                        choices=["all", "pilot", "main", "ablation_wd",
                                 "product_state", "unitary", "entanglement",
                                 "scaling_classical", "deep_quantum",
                                 "deep_quantum_no_wd",
                                 "param_matched", "wd_ablation_10seed",
                                 "expressivity"])
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


# ============================================================
# Data: Binary-encoded modular arithmetic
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

    # Binary encoding
    X = np.zeros((p * p, 2 * n_bits), dtype=np.float32)
    for i in range(p * p):
        for bit in range(n_bits):
            X[i, bit] = (aa[i] >> bit) & 1
            X[i, n_bits + bit] = (bb[i] >> bit) & 1

    y = cc.astype(np.int64)
    n = len(y)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)

    return (X[idx[:n_train]], y[idx[:n_train]],
            X[idx[n_train:]], y[idx[n_train:]],
            n_bits)


def make_mod_data_tokens(p, train_frac, seed):
    """Create mod-p token dataset for classical transformer."""
    rng = np.random.RandomState(seed)
    a_all = np.arange(p)
    b_all = np.arange(p)
    aa, bb = np.meshgrid(a_all, b_all, indexing='ij')
    aa, bb = aa.reshape(-1), bb.reshape(-1)
    cc = (aa + bb) % p

    # Token format: [a, b, eq_token]
    eq_tok = p
    tokens = np.stack([aa, bb, np.full_like(aa, eq_tok)], axis=1).astype(np.int64)
    labels = cc.astype(np.int64)

    n = len(labels)
    idx = rng.permutation(n)
    n_train = int(n * train_frac)

    return (tokens[idx[:n_train]], labels[idx[:n_train]],
            tokens[idx[n_train:]], labels[idx[n_train:]])


# ============================================================
# Quantum CZ-Attention (Binary Encoding)
# ============================================================

class QuantumCZBinary(nn.Module):
    """Quantum circuit with CZ entanglement, binary-encoded inputs."""

    def __init__(self, n_bits, p, n_layers=3, track_ee=False):
        super().__init__()
        self.n_bits = n_bits
        self.p = p
        self.n_qubits = 2 * n_bits
        self.n_layers = n_layers
        self.track_ee = track_ee

        # Trainable parameters
        self.input_scale = nn.Parameter(torch.ones(self.n_qubits) * math.pi)
        n_rot = (n_layers + 1) * self.n_qubits * 2
        self.rot_params = nn.Parameter(torch.randn(n_rot) * 0.3)

        # Classical readout head
        self.readout = nn.Linear(self.n_qubits, p)

        # lightning.gpu slower for <=10 qubits (kernel launch overhead > parallel gain)
        self.dev = qml.device("lightning.qubit", wires=self.n_qubits)
        self.cz_pairs = self._get_cz_pairs()
        self._build_circuit()

        if track_ee:
            self.dev_state = qml.device("default.qubit", wires=self.n_qubits)
            self._build_state_circuit()

    def _get_cz_pairs(self):
        n = self.n_bits
        pairs = []
        # Inter-token: matching bits + shifted
        for i in range(n):
            pairs.append((i, n + i))
            pairs.append((i, n + (i + 1) % n))
        # Intra-token: ring
        for offset in [0, n]:
            for i in range(n):
                pairs.append((offset + i, offset + (i + 1) % n))
        return pairs

    def _build_circuit(self):
        nq = self.n_qubits
        nl = self.n_layers
        cz = self.cz_pairs

        @qml.qnode(self.dev, interface="torch", diff_method="adjoint")
        def circuit(inputs, iscale, rparams):
            for i in range(nq):
                qml.RY(inputs[i] * iscale[i], wires=i)
            idx = 0
            for layer in range(nl):
                for i in range(nq):
                    qml.RY(rparams[idx], wires=i); idx += 1
                    qml.RZ(rparams[idx], wires=i); idx += 1
                for (a, b) in cz:
                    qml.CZ(wires=[a, b])
            for i in range(nq):
                qml.RY(rparams[idx], wires=i); idx += 1
                qml.RZ(rparams[idx], wires=i); idx += 1
            return [qml.expval(qml.PauliZ(i)) for i in range(nq)]

        self.circuit = circuit

    def _build_state_circuit(self):
        nq = self.n_qubits
        nl = self.n_layers
        cz = self.cz_pairs

        @qml.qnode(self.dev_state, interface="torch")
        def state_circuit(inputs, iscale, rparams):
            for i in range(nq):
                qml.RY(inputs[i] * iscale[i], wires=i)
            idx = 0
            for layer in range(nl):
                for i in range(nq):
                    qml.RY(rparams[idx], wires=i); idx += 1
                    qml.RZ(rparams[idx], wires=i); idx += 1
                for (a, b) in cz:
                    qml.CZ(wires=[a, b])
            for i in range(nq):
                qml.RY(rparams[idx], wires=i); idx += 1
                qml.RZ(rparams[idx], wires=i); idx += 1
            return qml.state()

        self.state_circuit = state_circuit

    def forward(self, x):
        batch = x.shape[0]
        outs = []
        for i in range(batch):
            o = self.circuit(x[i], self.input_scale, self.rot_params)
            outs.append(torch.stack(o))
        qout = torch.stack(outs)
        return self.readout(qout)

    def get_entanglement_entropy(self, x):
        with torch.no_grad():
            state = self.state_circuit(x, self.input_scale, self.rot_params)
            s = state.detach().cpu().numpy()
            na = self.n_bits
            psi = s.reshape(2**na, -1)
            sv = np.linalg.svd(psi, compute_uv=False)
            sv = sv[sv > 1e-12]
            probs = sv**2; probs /= probs.sum()
            return float(-np.sum(probs * np.log2(probs + 1e-15)))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# Product State (No CZ — ablation)
# ============================================================

class QuantumProductState(nn.Module):
    def __init__(self, n_bits, p, n_layers=3):
        super().__init__()
        self.n_bits = n_bits
        self.p = p
        self.n_qubits = 2 * n_bits
        self.n_layers = n_layers

        self.input_scale = nn.Parameter(torch.ones(self.n_qubits) * math.pi)
        n_rot = (n_layers + 1) * self.n_qubits * 2
        self.rot_params = nn.Parameter(torch.randn(n_rot) * 0.3)
        self.readout = nn.Linear(self.n_qubits, p)

        self.dev = qml.device("lightning.qubit", wires=self.n_qubits)
        self._build_circuit()

    def _build_circuit(self):
        nq = self.n_qubits
        nl = self.n_layers

        @qml.qnode(self.dev, interface="torch", diff_method="adjoint")
        def circuit(inputs, iscale, rparams):
            for i in range(nq):
                qml.RY(inputs[i] * iscale[i], wires=i)
            idx = 0
            for layer in range(nl):
                for i in range(nq):
                    qml.RY(rparams[idx], wires=i); idx += 1
                    qml.RZ(rparams[idx], wires=i); idx += 1
                # NO CZ
            for i in range(nq):
                qml.RY(rparams[idx], wires=i); idx += 1
                qml.RZ(rparams[idx], wires=i); idx += 1
            return [qml.expval(qml.PauliZ(i)) for i in range(nq)]

        self.circuit = circuit

    def forward(self, x):
        batch = x.shape[0]
        outs = []
        for i in range(batch):
            o = self.circuit(x[i], self.input_scale, self.rot_params)
            outs.append(torch.stack(o))
        return self.readout(torch.stack(outs))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# Classical Grokking Transformer
# ============================================================

class GrokTransformer(nn.Module):
    def __init__(self, p, d_model=32, n_heads=2):
        super().__init__()
        self.p = p
        self.tok_embed = nn.Embedding(p + 1, d_model)
        self.pos_embed = nn.Embedding(3, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.0, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.unembed = nn.Linear(d_model, p, bias=False)

    def forward(self, tokens):
        batch = tokens.shape[0]
        pos = torch.arange(3, device=tokens.device).unsqueeze(0).expand(batch, -1)
        x = self.tok_embed(tokens) + self.pos_embed(pos)
        mask = torch.triu(torch.ones(3, 3, device=tokens.device) * float('-inf'), diagonal=1)
        x = self.transformer(x, mask=mask)
        return self.unembed(x[:, -1])

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# Unitary-Constrained Classical
# ============================================================

class UnitaryLinear(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.A = nn.Parameter(torch.randn(n, n) * 0.1)

    def forward(self, x):
        A = self.A - self.A.t()
        I = torch.eye(self.n, device=A.device, dtype=A.dtype)
        U = torch.linalg.solve(I + A, I - A)
        return x @ U.t()


class UnitaryClassical(nn.Module):
    def __init__(self, input_dim, p, n_layers=2):
        super().__init__()
        layers = []
        for _ in range(n_layers):
            layers.append(UnitaryLinear(input_dim))
            layers.append(nn.ReLU())
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(input_dim, p)

    def forward(self, x):
        return self.head(self.layers(x))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# Parameter-Matched MLP
# ============================================================

class ParamMatchedMLP(nn.Module):
    def __init__(self, input_dim, p, target_params, n_layers=2):
        super().__init__()
        hidden = max(4, int(np.sqrt(max(1, target_params / n_layers))))
        layers = [nn.Linear(input_dim, hidden), nn.ReLU()]
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.ReLU()])
        layers.append(nn.Linear(hidden, p))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================
# Training
# ============================================================

def train_quantum(model, X_tr, y_tr, X_te, y_te, n_steps, lr, wd,
                  batch_size=64, log_every=200, ee_every=1000, track_ee=False,
                  mini_batch_seed=42):
    """Train quantum model with mini-batching."""
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_te_t = torch.tensor(X_te, dtype=torch.float32)
    y_te_t = torch.tensor(y_te, dtype=torch.long)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    rng = np.random.RandomState(mini_batch_seed)

    history = {"step": [], "train_loss": [], "test_loss": [],
               "train_acc": [], "test_acc": [], "ee": []}
    grok_step = None

    for step in range(n_steps):
        model.train()
        idx = rng.choice(len(X_tr_t), size=min(batch_size, len(X_tr_t)), replace=False)
        opt.zero_grad()
        logits = model(X_tr_t[idx])
        loss = F.cross_entropy(logits, y_tr_t[idx])
        loss.backward()
        opt.step()

        if step % log_every == 0 or step == n_steps - 1:
            model.eval()
            with torch.no_grad():
                # Evaluate on full sets (use mini-batches for large sets)
                tr_logits = []
                for i in range(0, len(X_tr_t), batch_size):
                    tr_logits.append(model(X_tr_t[i:i+batch_size]))
                tr_logits = torch.cat(tr_logits)
                tr_loss = F.cross_entropy(tr_logits, y_tr_t).item()
                tr_acc = (tr_logits.argmax(-1) == y_tr_t).float().mean().item()

                te_logits = []
                for i in range(0, len(X_te_t), batch_size):
                    te_logits.append(model(X_te_t[i:i+batch_size]))
                te_logits = torch.cat(te_logits)
                te_loss = F.cross_entropy(te_logits, y_te_t).item()
                te_acc = (te_logits.argmax(-1) == y_te_t).float().mean().item()

            history["step"].append(step)
            history["train_loss"].append(tr_loss)
            history["test_loss"].append(te_loss)
            history["train_acc"].append(tr_acc)
            history["test_acc"].append(te_acc)

            if grok_step is None and te_acc >= 0.90:
                grok_step = step

            ee = None
            if track_ee and step % ee_every == 0 and hasattr(model, 'get_entanglement_entropy'):
                ee_vals = []
                for i in range(min(10, len(X_tr))):
                    xi = torch.tensor(X_tr[i], dtype=torch.float32)
                    ee_vals.append(model.get_entanglement_entropy(xi))
                ee = float(np.mean(ee_vals))
            history["ee"].append(ee)

    history["grok_step"] = grok_step
    history["n_params"] = model.count_params()
    return history


def train_classical(model, tok_tr, y_tr, tok_te, y_te, n_steps, lr, wd,
                    log_every=200, device="cuda"):
    """Train classical model with full-batch gradient descent."""
    tok_tr_t = torch.tensor(tok_tr, dtype=torch.long).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long).to(device)
    tok_te_t = torch.tensor(tok_te, dtype=torch.long).to(device)
    y_te_t = torch.tensor(y_te, dtype=torch.long).to(device)

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), weight_decay=wd)

    history = {"step": [], "train_loss": [], "test_loss": [],
               "train_acc": [], "test_acc": [], "ee": []}
    grok_step = None

    for step in range(n_steps):
        model.train()
        opt.zero_grad()
        logits = model(tok_tr_t)
        loss = F.cross_entropy(logits, y_tr_t)
        loss.backward()
        opt.step()

        if step % log_every == 0 or step == n_steps - 1:
            model.eval()
            with torch.no_grad():
                tr_logits = model(tok_tr_t)
                tr_loss = F.cross_entropy(tr_logits, y_tr_t).item()
                tr_acc = (tr_logits.argmax(-1) == y_tr_t).float().mean().item()
                te_logits = model(tok_te_t)
                te_loss = F.cross_entropy(te_logits, y_te_t).item()
                te_acc = (te_logits.argmax(-1) == y_te_t).float().mean().item()

            history["step"].append(step)
            history["train_loss"].append(tr_loss)
            history["test_loss"].append(te_loss)
            history["train_acc"].append(tr_acc)
            history["test_acc"].append(te_acc)
            history["ee"].append(None)

            if grok_step is None and te_acc >= 0.90:
                grok_step = step

    history["grok_step"] = grok_step
    history["n_params"] = model.count_params()
    return history


def train_classical_binary(model, X_tr, y_tr, X_te, y_te, n_steps, lr, wd,
                           log_every=200, device="cuda"):
    """Train classical model on binary-encoded data (full batch)."""
    X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long).to(device)
    X_te_t = torch.tensor(X_te, dtype=torch.float32).to(device)
    y_te_t = torch.tensor(y_te, dtype=torch.long).to(device)

    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    history = {"step": [], "train_loss": [], "test_loss": [],
               "train_acc": [], "test_acc": [], "ee": []}
    grok_step = None

    for step in range(n_steps):
        model.train()
        opt.zero_grad()
        logits = model(X_tr_t)
        loss = F.cross_entropy(logits, y_tr_t)
        loss.backward()
        opt.step()

        if step % log_every == 0 or step == n_steps - 1:
            model.eval()
            with torch.no_grad():
                tr_logits = model(X_tr_t)
                tr_loss = F.cross_entropy(tr_logits, y_tr_t).item()
                tr_acc = (tr_logits.argmax(-1) == y_tr_t).float().mean().item()
                te_logits = model(X_te_t)
                te_loss = F.cross_entropy(te_logits, y_te_t).item()
                te_acc = (te_logits.argmax(-1) == y_te_t).float().mean().item()

            history["step"].append(step)
            history["train_loss"].append(tr_loss)
            history["test_loss"].append(te_loss)
            history["train_acc"].append(tr_acc)
            history["test_acc"].append(te_acc)
            history["ee"].append(None)

            if grok_step is None and te_acc >= 0.90:
                grok_step = step

    history["grok_step"] = grok_step
    history["n_params"] = model.count_params()
    return history


# ============================================================
# Experiments
# ============================================================

def save_json(data, path):
    def cvt(o):
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, np.ndarray): return o.tolist()
        return o
    with open(path, 'w') as f:
        json.dump(data, f, indent=2, default=cvt)
    print(f"  Saved: {path}")


def experiment_pilot(args):
    """Quick 1-seed validation."""
    print(f"\n{'='*60}")
    print(f"PILOT: mod-{args.mod}, 1 seed, 5000 steps")
    print(f"{'='*60}")

    p = args.mod
    seed = 42

    # Binary data for quantum
    torch.manual_seed(seed); np.random.seed(seed)
    X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)
    # Token data for classical
    tok_tr, ty_tr, tok_te, ty_te = make_mod_data_tokens(p, args.train_frac, seed)

    print(f"  Data: {len(y_tr)} train, {len(y_te)} test, {n_bits} bits/token")

    results = {}

    # Quantum CZ
    print("\n  Quantum CZ...")
    torch.manual_seed(seed)
    model = QuantumCZBinary(n_bits, p, n_layers=args.q_layers)
    print(f"    Params: {model.count_params()}")
    t0 = time.time()
    h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                      n_steps=5000, lr=QUANTUM_LR, wd=QUANTUM_WD,
                      batch_size=args.batch_size, log_every=500)
    h["wallclock"] = time.time() - t0
    results["quantum_cz"] = h
    print(f"    train_acc={h['train_acc'][-1]:.3f} test_acc={h['test_acc'][-1]:.3f} "
          f"grok={h['grok_step']} time={h['wallclock']:.1f}s")

    # Product state
    print("\n  Product State (no CZ)...")
    torch.manual_seed(seed)
    model = QuantumProductState(n_bits, p, n_layers=args.q_layers)
    t0 = time.time()
    h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                      n_steps=5000, lr=QUANTUM_LR, wd=QUANTUM_WD,
                      batch_size=args.batch_size, log_every=500)
    h["wallclock"] = time.time() - t0
    results["product_state"] = h
    print(f"    train_acc={h['train_acc'][-1]:.3f} test_acc={h['test_acc'][-1]:.3f} "
          f"grok={h['grok_step']} time={h['wallclock']:.1f}s")

    # Classical transformer
    print("\n  Grok Transformer...")
    torch.manual_seed(seed)
    model = GrokTransformer(p, d_model=args.d_model)
    print(f"    Params: {model.count_params()}")
    t0 = time.time()
    h = train_classical(model, tok_tr, ty_tr, tok_te, ty_te,
                        n_steps=5000, lr=CLASSICAL_LR, wd=CLASSICAL_WD,
                        log_every=500, device=args.device)
    h["wallclock"] = time.time() - t0
    results["grok_transformer"] = h
    print(f"    train_acc={h['train_acc'][-1]:.3f} test_acc={h['test_acc'][-1]:.3f} "
          f"grok={h['grok_step']} time={h['wallclock']:.1f}s")

    # Unitary classical
    print("\n  Unitary Classical...")
    torch.manual_seed(seed)
    model = UnitaryClassical(2 * n_bits, p, n_layers=2)
    print(f"    Params: {model.count_params()}")
    t0 = time.time()
    h = train_classical_binary(model, X_tr, y_tr, X_te, y_te,
                               n_steps=5000, lr=CLASSICAL_LR, wd=CLASSICAL_WD,
                               log_every=500, device=args.device)
    h["wallclock"] = time.time() - t0
    results["unitary_classical"] = h
    print(f"    train_acc={h['train_acc'][-1]:.3f} test_acc={h['test_acc'][-1]:.3f} "
          f"grok={h['grok_step']} time={h['wallclock']:.1f}s")

    save_json(results, os.path.join(args.output_dir, "pilot.json"))
    return results


def experiment_main(args):
    """Main: Quantum CZ vs Classical, multi-seed."""
    n_seeds = EXP_SEEDS["main"]
    n_steps = EXP_STEPS["main"]
    print(f"\n{'='*60}")
    print(f"MAIN: mod-{args.mod}, {n_seeds} seeds, {n_steps} steps")
    print(f"{'='*60}")

    p = args.mod
    results = {"quantum_cz": [], "grok_transformer": [],
               "meta": {"mod": p, "frac": args.train_frac, "n_seeds": n_seeds,
                        "n_steps": n_steps,
                        "quantum_lr": QUANTUM_LR, "quantum_wd": QUANTUM_WD,
                        "classical_lr": CLASSICAL_LR, "classical_wd": CLASSICAL_WD}}

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed+1}/{n_seeds} ---")

        X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)
        tok_tr, ty_tr, tok_te, ty_te = make_mod_data_tokens(p, args.train_frac, seed)

        # Quantum
        print("  Quantum CZ...", end=" ", flush=True)
        torch.manual_seed(seed); np.random.seed(seed)
        model = QuantumCZBinary(n_bits, p, n_layers=args.q_layers)
        t0 = time.time()
        h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                          n_steps, QUANTUM_LR, QUANTUM_WD,
                          args.batch_size, args.log_every)
        h["wallclock"] = time.time() - t0
        results["quantum_cz"].append(h)
        print(f"grok={h['grok_step']} te_acc={h['test_acc'][-1]:.3f} {h['wallclock']:.0f}s")

        # Classical (use confirmed classical hyperparameters)
        print("  Grok TF...", end=" ", flush=True)
        torch.manual_seed(seed)
        model = GrokTransformer(p, d_model=args.d_model)
        t0 = time.time()
        classical_steps = max(n_steps, 30000)  # Classical needs more steps to grok
        h = train_classical(model, tok_tr, ty_tr, tok_te, ty_te,
                            classical_steps, CLASSICAL_LR, CLASSICAL_WD,
                            args.log_every, args.device)
        h["wallclock"] = time.time() - t0
        results["grok_transformer"].append(h)
        print(f"grok={h['grok_step']} te_acc={h['test_acc'][-1]:.3f} {h['wallclock']:.0f}s")

    save_json(results, os.path.join(args.output_dir, f"main_mod{p}.json"))
    return results


def experiment_ablation_wd(args):
    """2x2 ablation: {quantum, classical} x {±weight decay}."""
    n_seeds = EXP_SEEDS["ablation_wd"]
    n_steps = EXP_STEPS["ablation_wd"]
    print(f"\n{'='*60}")
    print(f"ABLATION WD: mod-{args.mod}, {n_seeds} seeds, {n_steps} steps")
    print(f"{'='*60}")

    p = args.mod
    results = {}

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed+1}/{n_seeds} ---")
        X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)
        tok_tr, ty_tr, tok_te, ty_te = make_mod_data_tokens(p, args.train_frac, seed)

        # Quantum: iterate over quantum-specific wd values
        for wd_val, wd_name in [(QUANTUM_WD, "wd"), (0.0, "no_wd")]:
            key = f"quantum_{wd_name}"
            if key not in results: results[key] = []
            torch.manual_seed(seed); np.random.seed(seed)
            model = QuantumCZBinary(n_bits, p, n_layers=args.q_layers)
            t0 = time.time()
            h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                              n_steps, QUANTUM_LR, wd_val,
                              args.batch_size, args.log_every)
            h["wallclock"] = time.time() - t0
            results[key].append(h)
            print(f"  {key}: grok={h['grok_step']} te={h['test_acc'][-1]:.3f}")

        # Classical: iterate over classical-specific wd values
        for wd_val, wd_name in [(CLASSICAL_WD, "wd"), (0.0, "no_wd")]:
            key = f"classical_{wd_name}"
            if key not in results: results[key] = []
            torch.manual_seed(seed)
            model = GrokTransformer(p, d_model=args.d_model)
            t0 = time.time()
            h = train_classical(model, tok_tr, ty_tr, tok_te, ty_te,
                                n_steps, CLASSICAL_LR, wd_val,
                                args.log_every, args.device)
            h["wallclock"] = time.time() - t0
            results[key].append(h)
            print(f"  {key}: grok={h['grok_step']} te={h['test_acc'][-1]:.3f}")

    save_json(results, os.path.join(args.output_dir, "ablation_wd.json"))
    return results


def experiment_product_state(args):
    """Product state ablation."""
    n_seeds = EXP_SEEDS["product_state"]
    n_steps = EXP_STEPS["product_state"]
    print(f"\n{'='*60}")
    print(f"PRODUCT STATE: mod-{args.mod}, {n_seeds} seeds, {n_steps} steps")
    print(f"{'='*60}")

    p = args.mod
    results = {"quantum_cz": [], "product_state": []}

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed+1}/{n_seeds} ---")
        X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)

        for name, cls in [("quantum_cz", QuantumCZBinary), ("product_state", QuantumProductState)]:
            torch.manual_seed(seed); np.random.seed(seed)
            model = cls(n_bits, p, n_layers=args.q_layers)
            t0 = time.time()
            h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                              n_steps, QUANTUM_LR, QUANTUM_WD,
                              args.batch_size, args.log_every)
            h["wallclock"] = time.time() - t0
            results[name].append(h)
            print(f"  {name}: grok={h['grok_step']} te={h['test_acc'][-1]:.3f} {h['wallclock']:.0f}s")

    save_json(results, os.path.join(args.output_dir, "product_state.json"))
    return results


def experiment_unitary(args):
    """Unitary classical + param-matched MLP baselines."""
    n_seeds = EXP_SEEDS["unitary"]
    n_steps = EXP_STEPS["unitary"]
    print(f"\n{'='*60}")
    print(f"UNITARY BASELINE: mod-{args.mod}, {n_seeds} seeds, {n_steps} steps")
    print(f"{'='*60}")

    p = args.mod
    _, _, _, _, n_bits = make_mod_data_binary(p, args.train_frac, 0)
    q_model = QuantumCZBinary(n_bits, p, n_layers=args.q_layers)
    q_params = q_model.count_params()
    del q_model

    results = {"unitary_classical": [], "param_matched_mlp": [],
               "meta": {"quantum_params": q_params}}

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed+1}/{n_seeds} ---")
        X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)

        # Unitary classical
        torch.manual_seed(seed)
        model = UnitaryClassical(2 * n_bits, p, n_layers=2)
        t0 = time.time()
        h = train_classical_binary(model, X_tr, y_tr, X_te, y_te,
                                   n_steps, CLASSICAL_LR, CLASSICAL_WD,
                                   args.log_every, args.device)
        h["wallclock"] = time.time() - t0
        results["unitary_classical"].append(h)
        print(f"  unitary: grok={h['grok_step']} params={h['n_params']} te={h['test_acc'][-1]:.3f}")

        # Param-matched MLP
        torch.manual_seed(seed)
        model = ParamMatchedMLP(2 * n_bits, p, q_params, n_layers=2)
        t0 = time.time()
        h = train_classical_binary(model, X_tr, y_tr, X_te, y_te,
                                   n_steps, CLASSICAL_LR, CLASSICAL_WD,
                                   args.log_every, args.device)
        h["wallclock"] = time.time() - t0
        results["param_matched_mlp"].append(h)
        print(f"  mlp: grok={h['grok_step']} params={h['n_params']} te={h['test_acc'][-1]:.3f}")

    save_json(results, os.path.join(args.output_dir, "unitary.json"))
    return results


def experiment_entanglement(args):
    """Detailed entanglement entropy tracking."""
    n_steps = EXP_STEPS["entanglement"]
    print(f"\n{'='*60}")
    print(f"ENTANGLEMENT: mod-{args.mod}, {n_steps} steps")
    print(f"{'='*60}")

    p = args.mod
    seed = 42
    X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)

    torch.manual_seed(seed); np.random.seed(seed)
    model = QuantumCZBinary(n_bits, p, n_layers=args.q_layers, track_ee=True)

    t0 = time.time()
    h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                      n_steps, QUANTUM_LR, QUANTUM_WD,
                      args.batch_size, args.log_every,
                      ee_every=args.ee_every, track_ee=True)
    h["wallclock"] = time.time() - t0

    results = {"entanglement_tracking": h, "meta": {"mod": p, "seed": seed}}
    save_json(results, os.path.join(args.output_dir, "entanglement.json"))
    return results


def experiment_scaling_classical(args):
    """Classical grokking on mod-97 as scaling reference."""
    n_seeds = EXP_SEEDS["scaling_classical"]
    n_steps = EXP_STEPS["scaling_classical"]
    print(f"\n{'='*60}")
    print(f"SCALING: Classical grokking on mod-97, {n_seeds} seeds, {n_steps} steps")
    print(f"{'='*60}")

    p = 97
    results = {"grok_transformer": [], "meta": {"mod": p}}

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed+1}/{n_seeds} ---")
        tok_tr, ty_tr, tok_te, ty_te = make_mod_data_tokens(p, 0.3, seed)

        torch.manual_seed(seed)
        model = GrokTransformer(p, d_model=128, n_heads=4)
        t0 = time.time()
        h = train_classical(model, tok_tr, ty_tr, tok_te, ty_te,
                            n_steps, CLASSICAL_LR, CLASSICAL_WD, 500, args.device)
        h["wallclock"] = time.time() - t0
        results["grok_transformer"].append(h)
        print(f"  grok={h['grok_step']} te={h['test_acc'][-1]:.3f} {h['wallclock']:.0f}s")

    save_json(results, os.path.join(args.output_dir, "scaling_mod97.json"))
    return results


# ============================================================
# Round 2 Experiments (addressing reviewer feedback)
# ============================================================

def experiment_deep_quantum(args):
    """Test deeper quantum circuits (6, 9, 12 layers) to address expressivity bottleneck."""
    n_seeds = 5
    n_steps = 20000
    print(f"\n{'='*60}")
    print(f"DEEP QUANTUM: mod-{args.mod}, layers=[6,9,12], {n_seeds} seeds, {n_steps} steps")
    print(f"{'='*60}")

    p = args.mod
    results = {"meta": {"mod": p, "quantum_lr": QUANTUM_LR, "quantum_wd": QUANTUM_WD}}

    for n_layers in [6, 9, 12]:
        key = f"quantum_cz_{n_layers}L"
        results[key] = []
        for seed in range(n_seeds):
            X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)
            torch.manual_seed(seed); np.random.seed(seed)
            model = QuantumCZBinary(n_bits, p, n_layers=n_layers)
            if seed == 0:
                print(f"\n  {n_layers} layers, {model.count_params()} params:")
            t0 = time.time()
            h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                              n_steps, QUANTUM_LR, QUANTUM_WD,
                              args.batch_size, args.log_every,
                              mini_batch_seed=seed)
            h["wallclock"] = time.time() - t0
            h["n_layers"] = n_layers
            results[key].append(h)
            print(f"    seed {seed}: grok={h['grok_step']} te={h['test_acc'][-1]:.3f} {h['wallclock']:.0f}s")

    save_json(results, os.path.join(args.output_dir, "deep_quantum.json"))
    return results


def experiment_deep_quantum_no_wd(args):
    """Deep quantum WITHOUT weight decay — the most promising config."""
    n_seeds = 5
    n_steps = 30000
    print(f"\n{'='*60}")
    print(f"DEEP QUANTUM NO-WD: mod-{args.mod}, layers=[9,12], {n_seeds} seeds, {n_steps} steps")
    print(f"{'='*60}")

    p = args.mod
    results = {"meta": {"mod": p, "quantum_lr": QUANTUM_LR, "wd": 0.0}}

    for n_layers in [9, 12]:
        key = f"quantum_cz_{n_layers}L_no_wd"
        results[key] = []
        for seed in range(n_seeds):
            X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)
            torch.manual_seed(seed); np.random.seed(seed)
            model = QuantumCZBinary(n_bits, p, n_layers=n_layers)
            if seed == 0:
                print(f"\n  {n_layers} layers, {model.count_params()} params, WD=0:")
            t0 = time.time()
            h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                              n_steps, QUANTUM_LR, 0.0,
                              args.batch_size, args.log_every,
                              mini_batch_seed=seed)
            h["wallclock"] = time.time() - t0
            h["n_layers"] = n_layers
            results[key].append(h)
            print(f"    seed {seed}: grok={h['grok_step']} te={h['test_acc'][-1]:.3f} {h['wallclock']:.0f}s")

    save_json(results, os.path.join(args.output_dir, "deep_quantum_no_wd.json"))
    return results


def experiment_param_matched(args):
    """Fair comparison: param-matched classical transformer (d=4) vs quantum."""
    n_seeds = 10
    n_steps = 30000
    print(f"\n{'='*60}")
    print(f"PARAM-MATCHED: mod-{args.mod}, {n_seeds} seeds, {n_steps} steps")
    print(f"{'='*60}")

    p = args.mod
    results = {"quantum_cz_3L": [], "classical_d4": [], "classical_d8": [],
               "meta": {"mod": p}}

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed+1}/{n_seeds} ---")
        X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)
        tok_tr, ty_tr, tok_te, ty_te = make_mod_data_tokens(p, args.train_frac, seed)

        # Quantum CZ 3-layer (343 params)
        torch.manual_seed(seed); np.random.seed(seed)
        model = QuantumCZBinary(n_bits, p, n_layers=3)
        t0 = time.time()
        h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                          n_steps, QUANTUM_LR, QUANTUM_WD,
                          args.batch_size, args.log_every,
                          mini_batch_seed=seed)
        h["wallclock"] = time.time() - t0
        results["quantum_cz_3L"].append(h)
        print(f"  quantum_3L ({h['n_params']}p): grok={h['grok_step']} te={h['test_acc'][-1]:.3f}")

        # Classical d=4 (444 params — closest param match)
        torch.manual_seed(seed)
        model = GrokTransformer(p, d_model=4, n_heads=1)
        t0 = time.time()
        h = train_classical(model, tok_tr, ty_tr, tok_te, ty_te,
                            n_steps, CLASSICAL_LR, CLASSICAL_WD,
                            args.log_every, args.device)
        h["wallclock"] = time.time() - t0
        results["classical_d4"].append(h)
        print(f"  classical_d4 ({h['n_params']}p): grok={h['grok_step']} te={h['test_acc'][-1]:.3f}")

        # Classical d=8 (1272 params — moderate)
        torch.manual_seed(seed)
        model = GrokTransformer(p, d_model=8, n_heads=2)
        t0 = time.time()
        h = train_classical(model, tok_tr, ty_tr, tok_te, ty_te,
                            n_steps, CLASSICAL_LR, CLASSICAL_WD,
                            args.log_every, args.device)
        h["wallclock"] = time.time() - t0
        results["classical_d8"].append(h)
        print(f"  classical_d8 ({h['n_params']}p): grok={h['grok_step']} te={h['test_acc'][-1]:.3f}")

    save_json(results, os.path.join(args.output_dir, "param_matched.json"))
    return results


def experiment_wd_ablation_10seed(args):
    """Expanded WD ablation with 10 seeds for statistical significance."""
    n_seeds = 10
    n_steps = 20000
    print(f"\n{'='*60}")
    print(f"WD ABLATION 10-SEED: mod-{args.mod}")
    print(f"{'='*60}")

    p = args.mod
    results = {}

    for seed in range(n_seeds):
        print(f"\n--- Seed {seed+1}/{n_seeds} ---")
        X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)
        tok_tr, ty_tr, tok_te, ty_te = make_mod_data_tokens(p, args.train_frac, seed)

        # Quantum: with and without WD
        for wd_val, wd_name in [(QUANTUM_WD, "wd"), (0.0, "no_wd")]:
            key = f"quantum_{wd_name}"
            if key not in results: results[key] = []
            torch.manual_seed(seed); np.random.seed(seed)
            model = QuantumCZBinary(n_bits, p, n_layers=3)
            t0 = time.time()
            h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                              n_steps, QUANTUM_LR, wd_val,
                              args.batch_size, args.log_every,
                              mini_batch_seed=seed)
            h["wallclock"] = time.time() - t0
            results[key].append(h)
            print(f"  {key}: grok={h['grok_step']} te={h['test_acc'][-1]:.3f}")

        # Classical: with and without WD
        for wd_val, wd_name in [(CLASSICAL_WD, "wd"), (0.0, "no_wd")]:
            key = f"classical_{wd_name}"
            if key not in results: results[key] = []
            torch.manual_seed(seed)
            model = GrokTransformer(p, d_model=args.d_model)
            t0 = time.time()
            h = train_classical(model, tok_tr, ty_tr, tok_te, ty_te,
                                n_steps, CLASSICAL_LR, wd_val,
                                args.log_every, args.device)
            h["wallclock"] = time.time() - t0
            results[key].append(h)
            print(f"  {key}: grok={h['grok_step']} te={h['test_acc'][-1]:.3f}")

    save_json(results, os.path.join(args.output_dir, "wd_ablation_10seed.json"))
    return results


def experiment_expressivity(args):
    """Analyze expressivity: effective dimension, training loss curves, Fourier analysis."""
    print(f"\n{'='*60}")
    print(f"EXPRESSIVITY ANALYSIS: mod-{args.mod}")
    print(f"{'='*60}")

    p = args.mod
    seed = 42
    X_tr, y_tr, X_te, y_te, n_bits = make_mod_data_binary(p, args.train_frac, seed)
    tok_tr, ty_tr, tok_te, ty_te = make_mod_data_tokens(p, args.train_frac, seed)

    results = {"meta": {"mod": p, "seed": seed}}

    # 1. Train loss at convergence for different quantum depths
    print("\n  1. Quantum expressivity vs depth...")
    for n_layers in [1, 3, 6, 9, 12]:
        torch.manual_seed(seed); np.random.seed(seed)
        model = QuantumCZBinary(n_bits, p, n_layers=n_layers)
        h = train_quantum(model, X_tr, y_tr, X_te, y_te,
                          5000, QUANTUM_LR, 0.0,  # no WD to measure pure expressivity
                          args.batch_size, 500, mini_batch_seed=seed)
        key = f"quantum_{n_layers}L"
        results[key] = {
            "n_params": model.count_params(),
            "n_layers": n_layers,
            "final_train_acc": h["train_acc"][-1],
            "final_test_acc": h["test_acc"][-1],
            "final_train_loss": h["train_loss"][-1],
            "train_acc_curve": h["train_acc"],
            "steps": h["step"],
        }
        print(f"    {n_layers}L ({model.count_params()}p): train={h['train_acc'][-1]:.3f} test={h['test_acc'][-1]:.3f}")

    # 2. Classical expressivity at matched sizes
    print("\n  2. Classical expressivity vs size...")
    for d_model, n_heads in [(4, 1), (8, 2), (16, 4), (32, 8)]:
        torch.manual_seed(seed)
        model = GrokTransformer(p, d_model=d_model, n_heads=n_heads)
        h = train_classical(model, tok_tr, ty_tr, tok_te, ty_te,
                            5000, CLASSICAL_LR, 0.0,  # no WD
                            500, args.device)
        key = f"classical_d{d_model}"
        results[key] = {
            "n_params": model.count_params(),
            "d_model": d_model,
            "final_train_acc": h["train_acc"][-1],
            "final_test_acc": h["test_acc"][-1],
            "final_train_loss": h["train_loss"][-1],
            "train_acc_curve": h["train_acc"],
            "steps": h["step"],
        }
        print(f"    d={d_model} ({model.count_params()}p): train={h['train_acc'][-1]:.3f} test={h['test_acc'][-1]:.3f}")

    # 3. MLP expressivity at matched sizes
    print("\n  3. MLP expressivity vs size...")
    for target_p in [343, 463, 647, 1272]:
        torch.manual_seed(seed)
        model = ParamMatchedMLP(2 * n_bits, p, target_p, n_layers=2)
        h = train_classical_binary(model, X_tr, y_tr, X_te, y_te,
                                   5000, CLASSICAL_LR, 0.0,
                                   500, args.device)
        key = f"mlp_{model.count_params()}p"
        results[key] = {
            "n_params": model.count_params(),
            "final_train_acc": h["train_acc"][-1],
            "final_test_acc": h["test_acc"][-1],
            "final_train_loss": h["train_loss"][-1],
            "train_acc_curve": h["train_acc"],
            "steps": h["step"],
        }
        print(f"    MLP ({model.count_params()}p): train={h['train_acc'][-1]:.3f} test={h['test_acc'][-1]:.3f}")

    save_json(results, os.path.join(args.output_dir, "expressivity.json"))
    return results


# ============================================================
# Report Generation
# ============================================================

def compute_stats(runs, key="grok_step"):
    vals = [r[key] for r in runs if r.get(key) is not None]
    n = len(runs)
    if not vals:
        return {"mean": None, "std": None, "rate": 0.0, "n": 0, "total": n}
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "rate": len(vals)/n, "n": len(vals), "total": n}


def generate_report(output_dir):
    lines = [f"# Experiment Report\n\n**Date:** {time.strftime('%Y-%m-%d %H:%M')}\n"]

    for f in sorted(os.listdir(output_dir)):
        if not f.endswith('.json'): continue
        with open(os.path.join(output_dir, f)) as fh:
            data = json.load(fh)

        lines.append(f"\n## {f.replace('.json', '')}\n")
        for key, val in data.items():
            if isinstance(val, list) and val and isinstance(val[0], dict) and 'grok_step' in val[0]:
                s = compute_stats(val)
                lines.append(f"**{key}**: grok_rate={s['rate']*100:.0f}% ({s['n']}/{s['total']})"
                             + (f", step={s['mean']:.0f}±{s['std']:.0f}" if s['mean'] else "")
                             + f", params={val[0].get('n_params', '?')}")

    report = "\n".join(lines)
    path = os.path.join(output_dir, "EXPERIMENT_REPORT.md")
    with open(path, 'w') as f:
        f.write(report)
    print(f"\nReport: {path}")


# ============================================================
# Main
# ============================================================

def main():
    args = get_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Config: mod={args.mod}, frac={args.train_frac}, seeds={args.n_seeds}, "
          f"steps={args.n_steps}, batch={args.batch_size}, device={args.device}")
    os.makedirs(args.output_dir, exist_ok=True)

    experiments = {
        "pilot": experiment_pilot,
        "main": experiment_main,
        "ablation_wd": experiment_ablation_wd,
        "product_state": experiment_product_state,
        "unitary": experiment_unitary,
        "entanglement": experiment_entanglement,
        "scaling_classical": experiment_scaling_classical,
        "deep_quantum": experiment_deep_quantum,
        "deep_quantum_no_wd": experiment_deep_quantum_no_wd,
        "param_matched": experiment_param_matched,
        "wd_ablation_10seed": experiment_wd_ablation_10seed,
        "expressivity": experiment_expressivity,
    }

    if args.experiment == "all":
        run_list = ["main", "ablation_wd", "product_state", "unitary",
                     "entanglement", "scaling_classical"]
    else:
        run_list = [args.experiment]

    for name in run_list:
        print(f"\n{'#'*60}")
        print(f"# {name}")
        print(f"{'#'*60}")
        t0 = time.time()
        experiments[name](args)
        print(f"\n  {name} done in {time.time()-t0:.0f}s")

    generate_report(args.output_dir)
    print("\nAll experiments complete!")


if __name__ == "__main__":
    main()
