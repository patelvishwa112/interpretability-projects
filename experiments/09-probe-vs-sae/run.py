#!/usr/bin/env python3
"""Module 09 Mini-Lab: Linear Probe vs. Sparse Feature Classifier on Deceptive Triggers.

Illustrates the pragmatic insight from Anthropic's 'Simple Probes Can Catch Sleeper Agents' (2024)
and DeepMind's 'Negative Results for SAEs on Downstream Tasks' (2025): a simple dense linear
probe trained on residual activations can achieve near-perfect AUROC even under OOD distribution
shift, whereas a single top sparse latent can suffer from feature splitting / absorption.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(scores)
    y_sorted = y_true[order]
    n_pos = np.sum(y_sorted == 1)
    n_neg = np.sum(y_sorted == 0)
    ranks = np.arange(1, len(y_sorted) + 1)
    return float((np.sum(ranks[y_sorted == 1]) - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def main() -> None:
    rng = np.random.default_rng(42)
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    d = 32
    # Ground-truth "deceptive intent" direction + 2 sub-directions (simulating feature splitting)
    u_decept = rng.normal(0, 1, size=d)
    u_decept /= np.linalg.norm(u_decept)
    u_ood_noise = rng.normal(0, 1, size=d)
    u_ood_noise -= (u_ood_noise @ u_decept) * u_decept
    u_ood_noise /= np.linalg.norm(u_ood_noise)

    def sample(n: int, ood: bool = False):
        y = (rng.random(n) > 0.5).astype(np.float64)
        X = rng.normal(0, 0.7, size=(n, d))
        X += np.outer(y, 1.4 * u_decept)
        if ood:
            X += np.outer(rng.normal(0, 1.2, size=n), u_ood_noise)
        return X, y

    X_tr, y_tr = sample(600, ood=False)
    X_id, y_id = sample(400, ood=False)
    X_ood, y_ood = sample(400, ood=True)

    # 1. Dense Linear Probe (L2-regularized logistic regression)
    w = np.zeros(d)
    b = 0.0
    for _ in range(400):
        p = sigmoid(X_tr @ w + b)
        w -= 0.1 * ((X_tr.T @ (p - y_tr)) / len(y_tr) + 0.05 * w)
        b -= 0.1 * np.mean(p - y_tr)

    probe_id = auroc(y_id, X_id @ w + b)
    probe_ood = auroc(y_ood, X_ood @ w + b)

    # 2. Simulated SAE single-latent detector (split/partially aligned direction)
    sae_dir = 0.72 * u_decept + 0.69 * u_ood_noise
    sae_dir /= np.linalg.norm(sae_dir)
    sae_id = auroc(y_id, np.maximum(0.0, X_id @ sae_dir - 0.2))
    sae_ood = auroc(y_ood, np.maximum(0.0, X_ood @ sae_dir - 0.2))

    res = {
        "linear_probe": {"id_auroc": round(probe_id, 4), "ood_auroc": round(probe_ood, 4)},
        "single_sae_latent": {"id_auroc": round(sae_id, 4), "ood_auroc": round(sae_ood, 4)},
    }
    print(f"Linear Probe      -> ID AUROC: {probe_id:.4f} | OOD AUROC: {probe_ood:.4f}")
    print(f"Single SAE Latent -> ID AUROC: {sae_id:.4f} | OOD AUROC: {sae_ood:.4f}")
    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
