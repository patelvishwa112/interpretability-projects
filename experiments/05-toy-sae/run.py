#!/usr/bin/env python3
"""Module 05 Mini-Lab: Unmixing Superposition with a Toy Sparse Autoencoder (SAE).

Takes the 5-features-in-2D pentagon from Module 04 (where every neuron is polysemantic)
and trains an overcomplete Sparse Autoencoder (2D -> 5 sparse latents -> 2D) with L1
sparsity. Demonstrates that the SAE recovers all 5 ground-truth feature directions
with high cosine similarity (~0.98+).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def make_pentagon_W() -> np.ndarray:
    """5 unit vectors spaced 72 degrees apart in 2D (canonical superposition geometry)."""
    angles = np.linspace(0, 2 * np.pi, 5, endpoint=False)
    return np.stack([np.cos(angles), np.sin(angles)], axis=0)  # (2, 5)


def train_sae(
    W_true: np.ndarray,
    n_latents: int = 5,
    sparsity: float = 0.85,
    l1_coeff: float = 0.08,
    steps: int = 2000,
    batch_size: int = 256,
    lr: float = 0.025,
    seed: int = 7,
) -> dict:
    rng = np.random.default_rng(seed)
    m, n = W_true.shape  # 2, 5

    W_enc = rng.normal(0, 0.5, size=(m, n_latents))
    b_enc = np.zeros(n_latents)
    W_dec = W_enc.T.copy()  # (n_latents, m)
    W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True) + 1e-8
    b_dec = np.zeros(m)

    # Adam
    params = [W_enc, b_enc, W_dec, b_dec]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8

    history = []
    for step in range(1, steps + 1):
        mask = rng.random((batch_size, n)) > sparsity
        x_feat = rng.random((batch_size, n)) * mask
        h = x_feat @ W_true.T  # (B, 2) superposed residual stream

        # SAE forward
        h_cent = h - b_dec
        pre = h_cent @ W_enc + b_enc
        f = np.maximum(0.0, pre)  # sparse latents (B, n_latents)
        h_hat = f @ W_dec + b_dec

        recon_loss = float(np.mean(np.sum((h_hat - h) ** 2, axis=1)))
        l1_loss = float(np.mean(np.sum(f, axis=1)))
        l0 = float(np.mean(np.sum(f > 1e-3, axis=1)))

        # Gradients
        d_h_hat = (2.0 / batch_size) * (h_hat - h)
        d_b_dec = np.sum(d_h_hat, axis=0)
        d_W_dec = f.T @ d_h_hat
        d_f = d_h_hat @ W_dec.T + (l1_coeff / batch_size)
        d_pre = d_f * (pre > 0.0)
        d_b_enc = np.sum(d_pre, axis=0)
        d_W_enc = h_cent.T @ d_pre
        d_b_dec -= np.sum(d_pre @ W_enc.T, axis=0)

        grads = [d_W_enc, d_b_enc, d_W_dec, d_b_dec]
        for i, (p, g) in enumerate(zip(params, grads)):
            ms[i] = b1 * ms[i] + (1 - b1) * g
            vs[i] = b2 * vs[i] + (1 - b2) * (g**2)
            p -= lr * (ms[i] / (1 - b1**step)) / (np.sqrt(vs[i] / (1 - b2**step)) + eps)

        # Normalize decoder rows to unit norm (standard SAE constraint)
        W_dec /= np.linalg.norm(W_dec, axis=1, keepdims=True) + 1e-8

        if step in (1, 100, 300, 800, 1400, steps):
            history.append({"step": step, "recon_loss": round(recon_loss, 5), "l0": round(l0, 3)})

    # Compute cosine similarity matrix between learned W_dec rows and true feature cols
    true_dirs = W_true.T / (np.linalg.norm(W_true.T, axis=1, keepdims=True) + 1e-8)
    dec_dirs = W_dec / (np.linalg.norm(W_dec, axis=1, keepdims=True) + 1e-8)
    cos_sim = np.abs(dec_dirs @ true_dirs.T)
    best_match_sim = [round(float(v), 4) for v in np.max(cos_sim, axis=0)]

    return {
        "l1_coeff": l1_coeff,
        "final_recon_loss": history[-1]["recon_loss"],
        "final_l0": history[-1]["l0"],
        "mean_feature_recovery_cos": round(float(np.mean(best_match_sim)), 4),
        "per_feature_cos": best_match_sim,
        "true_dirs": [[round(float(v), 4) for v in row] for row in true_dirs],
        "learned_dec_dirs": [[round(float(v), 4) for v in row] for row in dec_dirs],
        "history": history,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    W_true = make_pentagon_W()

    results = []
    for l1 in [0.0, 0.04, 0.10, 0.25]:
        res = train_sae(W_true, l1_coeff=l1, seed=42)
        results.append(res)
        print(
            f"L1={l1:.2f} | recon={res['final_recon_loss']:.4f} | "
            f"L0={res['final_l0']:.2f} | mean_cos={res['mean_feature_recovery_cos']:.4f}"
        )

    (out_dir / "results.json").write_text(json.dumps({"l1_sweep": results}, indent=2), encoding="utf-8")
    print(f"Saved -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
