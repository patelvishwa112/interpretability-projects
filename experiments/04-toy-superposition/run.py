#!/usr/bin/env python3
"""Module 04 Mini-Lab: Toy Models of Superposition (Elhage et al., Anthropic 2022).

Replicates the core ReLU output model x' = ReLU(W^T W x + b) with importance-weighted
MSE loss in pure NumPy (runs in ~2 seconds on CPU). Sweeps feature sparsity S from
dense (0.0) to very sparse (0.97) for n=5 features in m=2 dimensions, plus n=6 in m=3.
Exports learned weights W, interference W^T W, and losses to outputs/results.json.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def train_superposition(
    n_features: int = 5,
    n_hidden: int = 2,
    sparsity: float = 0.85,
    importance_decay: float = 0.8,
    steps: int = 1200,
    batch_size: int = 256,
    lr: float = 0.03,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    importance = np.array([importance_decay**i for i in range(n_features)], dtype=np.float64)

    # Xavier-like init for W (m x n) and bias b (n,)
    W = rng.normal(0, 0.5 / np.sqrt(n_hidden), size=(n_hidden, n_features))
    b = np.zeros(n_features, dtype=np.float64)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    final_loss = 0.0
    for step in range(1, steps + 1):
        # Sample sparse non-negative features in [0, 1]
        mask = rng.random((batch_size, n_features)) > sparsity
        x = rng.random((batch_size, n_features)) * mask

        # Forward: h = x W^T (B, m), pre = h W + b (B, n), y = ReLU(pre)
        h = x @ W.T
        pre = h @ W + b
        y = np.maximum(0.0, pre)

        diff = y - x
        final_loss = float(np.mean(np.sum(importance * (diff**2), axis=1)))

        # Backward
        d_pre = (2.0 / batch_size) * importance * diff * (pre > 0.0)
        d_b = np.sum(d_pre, axis=0)
        # pre = x W^T W + b => dL/dW = h^T d_pre + (d_pre W^T)^T x
        d_W = h.T @ d_pre + (d_pre @ W.T).T @ x

        # Adam update
        mW = beta1 * mW + (1 - beta1) * d_W
        vW = beta2 * vW + (1 - beta2) * (d_W**2)
        W -= lr * (mW / (1 - beta1**step)) / (np.sqrt(vW / (1 - beta2**step)) + eps)

        mb = beta1 * mb + (1 - beta1) * d_b
        vb = beta2 * vb + (1 - beta2) * (d_b**2)
        b -= lr * (mb / (1 - beta1**step)) / (np.sqrt(vb / (1 - beta2**step)) + eps)

    gram = W.T @ W
    norms = np.linalg.norm(W, axis=0)
    # Effective dimensionality per feature: ||W_i||^2 / sum_j (W_i . W_j)^2
    denom = np.sum(gram**2, axis=1) + 1e-9
    feat_dims = (norms**2) / denom

    return {
        "n_features": n_features,
        "n_hidden": n_hidden,
        "sparsity": sparsity,
        "importance": [round(float(v), 4) for v in importance],
        "loss": round(final_loss, 5),
        "W": [[round(float(v), 4) for v in row] for row in W.T],  # shape (n_features, n_hidden)
        "gram": [[round(float(v), 4) for v in row] for row in gram],
        "norms": [round(float(v), 4) for v in norms],
        "feature_dims": [round(float(v), 4) for v in feat_dims],
        "bias": [round(float(v), 4) for v in b],
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    sweep_2d = []
    for idx, s in enumerate([0.0, 0.5, 0.75, 0.88, 0.94, 0.98]):
        res = train_superposition(
            n_features=5, n_hidden=2, sparsity=s, importance_decay=0.88, steps=1400, seed=100 + idx
        )
        sweep_2d.append(res)
        print(f"[2D] S={s:.2f} | loss={res['loss']:.4f} | norms={res['norms']}")

    sweep_3d = []
    for idx, s in enumerate([0.0, 0.75, 0.92]):
        res = train_superposition(
            n_features=6, n_hidden=3, sparsity=s, importance_decay=0.92, steps=1400, seed=200 + idx
        )
        sweep_3d.append(res)
        print(f"[3D] S={s:.2f} | loss={res['loss']:.4f} | norms={res['norms']}")

    payload = {"sweep_2d": sweep_2d, "sweep_3d": sweep_3d}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
