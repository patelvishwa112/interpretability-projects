#!/usr/bin/env python3
"""Module 02 Mini-Lab: Explicit 2-Layer Induction Head Circuit & Causal Ablation.

Constructs a minimal 2-layer attention-only transformer (Olsson et al., Anthropic 2022)
where:
- Layer 0 Head ("Previous Token Head") copies token[t-1] identity into a dedicated
  subspace of token[t]'s residual stream.
- Layer 1 Head ("Induction Head") matches current token[T] query against Layer-0-written
  previous-token keys, attends to token[t_match + 1], and copies its identity to logits.

Runs clean forward pass + ablations (zeroing Layer 0 vs Layer 1) to prove causal necessity.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def run_induction_circuit(tokens: list[str], ablate_layer0: bool = False, ablate_layer1: bool = False) -> dict:
    vocab = sorted(set(tokens))
    v2i = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)
    T = len(tokens)

    # Residual stream layout: [token_id (V) | prev_token_slot (V) | induction_out (V)]
    resid = np.zeros((T, 3 * V))
    for t, tok in enumerate(tokens):
        resid[t, v2i[tok]] = 1.0

    # Layer 0: Previous-Token Head (attends strongly to t-1)
    causal = np.triu(np.full((T, T), -1e9), k=1)
    scores_l0 = np.full((T, T), -4.0) + causal
    for t in range(1, T):
        scores_l0[t, t - 1] = 6.0
    scores_l0[0, 0] = 6.0
    attn_l0 = softmax(scores_l0, axis=-1)

    if not ablate_layer0:
        # Write attended token identity into the prev_token_slot [V : 2V]
        resid[:, V : 2 * V] += attn_l0 @ resid[:, :V]

    # Layer 1: Induction Head (Query = current token [:V], Key = prev_token_slot [V:2V])
    Q = resid[:, :V]
    K = resid[:, V : 2 * V]
    scores_l1 = (Q @ K.T) * 8.0 + causal
    attn_l1 = softmax(scores_l1, axis=-1)

    if not ablate_layer1:
        # OV circuit copies attended token's original identity into output slot [2V : 3V]
        resid[:, 2 * V : 3 * V] += attn_l1 @ resid[:, :V]

    # Unembedding reads output slot + small baseline
    logits_last = resid[-1, 2 * V : 3 * V] * 5.0
    probs_last = softmax(logits_last)
    top_idx = int(np.argmax(probs_last))

    return {
        "tokens": tokens,
        "ablate_layer0": ablate_layer0,
        "ablate_layer1": ablate_layer1,
        "attn_l0_last_row": [round(float(v), 4) for v in attn_l0[-1]],
        "attn_l1_last_row": [round(float(v), 4) for v in attn_l1[-1]],
        "predicted_next": vocab[top_idx],
        "predicted_prob": round(float(probs_last[top_idx]), 4),
        "all_probs": {vocab[i]: round(float(probs_last[i]), 4) for i in range(V)},
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    seq = ["The", "cat", "named", "Pixel", "loves", "tuna", ".", "Later", ",", "Pixel"]
    clean = run_induction_circuit(seq)
    no_l0 = run_induction_circuit(seq, ablate_layer0=True)
    no_l1 = run_induction_circuit(seq, ablate_layer1=True)

    for label, r in [("Clean", clean), ("Ablate L0 (Prev-Token)", no_l0), ("Ablate L1 (Induction)", no_l1)]:
        print(f"{label:24s} -> next='{r['predicted_next']}' (p={r['predicted_prob']:.3f})")

    payload = {"clean": clean, "ablate_l0": no_l0, "ablate_l1": no_l1}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
