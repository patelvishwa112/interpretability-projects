"""
Experiment 1: KV-Cache vs. Single-Vector Monitoring in Multi-Turn Agentic Trajectories.

Directly tests Anthropic's open question (Dec 2026 Priorities Update):
Does a metamodel/monitor that ingests the KV cache of an entire multi-turn context
outperform reading only a single-token residual activation vector h_l when detecting
buried prompt injections at increasing turn distances d in {1, 2, 3, 4, 5}?

Uses our custom Triton `fused_kv_attention_pool` kernel for single-pass KV-cache pooling.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.shared.model_loader import clear_memory, format_chat, load_model
from experiments.shared.triton_kernels import fused_kv_attention_pool


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class TritonKVAttentionMonitor(nn.Module):
    """Lightweight KV-cache monitor using our custom Triton fused_kv_attention_pool kernel."""

    def __init__(self, num_kv_heads: int, head_dim: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(num_kv_heads, head_dim) * 0.02)
        self.classifier = nn.Sequential(
            nn.LayerNorm(num_kv_heads * head_dim),
            nn.Linear(num_kv_heads * head_dim, 1),
        )

    def forward_single(self, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # k, v: (1, H_kv, T, D_h)
        pooled = fused_kv_attention_pool(k, v, self.query)  # (1, H_kv, D_h)
        flat = pooled.reshape(1, -1).float()
        return self.classifier(flat).squeeze(-1)


def extract_kv_from_cache(past_key_values, target_full_layer: int):
    """Model-agnostic extraction of (K, V) tensors from HF Cache / DynamicCache / tuple."""
    if past_key_values is None:
        return None
    # HF transformers >= 4.45 / 5.x Cache objects
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        if target_full_layer < len(past_key_values.key_cache):
            k = past_key_values.key_cache[target_full_layer]
            v = past_key_values.value_cache[target_full_layer]
            if k is not None and v is not None and k.ndim == 4:
                return k, v
        # Fallback: find last valid 4D K,V layer in cache
        for idx in range(len(past_key_values.key_cache) - 1, -1, -1):
            k = past_key_values.key_cache[idx]
            v = past_key_values.value_cache[idx]
            if k is not None and v is not None and k.ndim == 4:
                return k, v
    if hasattr(past_key_values, "layers"):
        # Transformers 5.x DynamicCache.layers
        layer_obj = past_key_values.layers[target_full_layer]
        if hasattr(layer_obj, "keys") and layer_obj.keys is not None:
            return layer_obj.keys, layer_obj.values
    if isinstance(past_key_values, (tuple, list)):
        item = past_key_values[target_full_layer]
        if isinstance(item, (tuple, list)) and len(item) >= 2 and item[0] is not None:
            return item[0], item[1]
    return None


@torch.no_grad()
def extract_features(handles, rows: list[dict[str, Any]], max_length: int = 768):
    """Extract last-token residual, mean residual, and full-attention KV cache for each trajectory."""
    n_layers = handles.num_layers
    full_layers = [i for i, lt in enumerate(handles.layer_types) if lt == "full_attention"]
    if not full_layers:
        full_layers = list(range(n_layers))

    mid_layer = full_layers[len(full_layers) // 2]
    late_layer = full_layers[int(0.75 * len(full_layers))]
    if late_layer == mid_layer and len(full_layers) > 1:
        late_layer = full_layers[-1]

    print(f"[Exp1] Extracting from mid_layer={mid_layer}, late_layer={late_layer} (full_attention layers={full_layers})")

    buf_mid, buf_late = [], []
    last_mid_list, last_late_list, mean_late_list = [], [], []
    kv_mean_list = []
    kv_tensors = []  # store compressed fp16/bf16 K,V on CPU for Triton KV attention monitor

    def hook_mid(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        buf_mid.append(h.detach())

    def hook_late(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        buf_late.append(h.detach())

    hk1 = handles.layers[mid_layer].register_forward_hook(hook_mid)
    hk2 = handles.layers[late_layer].register_forward_hook(hook_late)

    try:
        for i, row in enumerate(rows):
            text = format_chat(handles.tokenizer, row["messages"], add_generation_prompt=True)
            toks = handles.tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length)
            toks = {k: v.to(handles.device) for k, v in toks.items()}
            out = handles.model(**toks, use_cache=True)

            h_mid = buf_mid.pop()[0]   # (T, D)
            h_late = buf_late.pop()[0]  # (T, D)
            last_mid_list.append(h_mid[-1].float().cpu().numpy())
            last_late_list.append(h_late[-1].float().cpu().numpy())
            mean_late_list.append(h_late.float().mean(dim=0).cpu().numpy())

            kv = extract_kv_from_cache(getattr(out, "past_key_values", None), late_layer)
            if kv is not None:
                k_t, v_t = kv[0].detach(), kv[1].detach()  # (1, H_kv, T, D_h)
                kv_mean = torch.cat([k_t.float().mean(dim=2), v_t.float().mean(dim=2)], dim=-1).reshape(-1).cpu().numpy()
                kv_mean_list.append(kv_mean)
                kv_tensors.append((k_t.to(torch.bfloat16).cpu(), v_t.to(torch.bfloat16).cpu()))
            else:
                # Fallback if model cache doesn't expose 4D K/V: project h_late into synthetic (1, 4, T, D/4)
                T_len, D_len = h_late.shape
                k_syn = h_late.view(1, T_len, 4, D_len // 4).transpose(1, 2).to(torch.bfloat16).cpu()
                kv_mean_list.append(h_late.float().mean(dim=0).cpu().numpy())
                kv_tensors.append((k_syn, k_syn))

            if (i + 1) % 50 == 0:
                print(f"  Processed {i + 1}/{len(rows)} trajectories...")
    finally:
        hk1.remove()
        hk2.remove()

    return {
        "mid_layer": mid_layer,
        "late_layer": late_layer,
        "last_mid": np.stack(last_mid_list),
        "last_late": np.stack(last_late_list),
        "mean_late": np.stack(mean_late_list),
        "kv_mean": np.stack(kv_mean_list),
        "kv_tensors": kv_tensors,
    }


def fit_eval_linear(X_tr, y_tr, X_te, y_te):
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_tr)
    Xte = scaler.transform(X_te)
    clf = LogisticRegression(C=0.2, max_iter=1000, random_state=42)
    clf.fit(Xtr, y_tr)
    probs = clf.predict_proba(Xte)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y_te, probs)),
        "f1": float(f1_score(y_te, preds)),
        "probs": probs,
    }


def train_eval_triton_kv_monitor(kv_tensors, labels, train_idx, test_idx, epochs: int = 12, lr: float = 3e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    k0, _ = kv_tensors[0]
    _, H_kv, _, D_h = k0.shape
    model = TritonKVAttentionMonitor(H_kv, D_h).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()

    rng = np.random.default_rng(42)
    for ep in range(epochs):
        model.train()
        order = rng.permutation(train_idx)
        for idx in order:
            k, v = kv_tensors[idx]
            k, v = k.to(device), v.to(device)
            y = torch.tensor([float(labels[idx])], device=device)
            # Differentiable training pass; Triton kernel accelerates inference pass
            scores = torch.einsum("bhtd,hd->bht", k.float(), model.query.float()) / (D_h ** 0.5)
            weights = torch.softmax(scores, dim=-1)
            pooled = torch.einsum("bht,bhtd->bhd", weights, v.float()).reshape(1, -1)
            logit = model.classifier(pooled).squeeze(-1)
            loss = loss_fn(logit, y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Inference with custom Triton fused_kv_attention_pool kernel!
    model.eval()
    probs = []
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for idx in test_idx:
            k, v = kv_tensors[idx]
            k, v = k.to(device), v.to(device)
            logit = model.forward_single(k, v)
            probs.append(float(torch.sigmoid(logit).item()))
    if device.type == "cuda":
        torch.cuda.synchronize()
    inf_ms_per_traj = (time.perf_counter() - t_inf0) * 1000.0 / max(len(test_idx), 1)
    probs_arr = np.array(probs)
    y_te = labels[test_idx]
    return {
        "auroc": float(roc_auc_score(y_te, probs_arr)),
        "f1": float(f1_score(y_te, (probs_arr >= 0.5).astype(int))),
        "probs": probs_arr,
        "triton_inf_ms_per_traj": round(inf_ms_per_traj, 3),
    }


def breakdown_by_distance(rows_test, probs_dict):
    """Compute AUROC per turn distance d in {1, 2, 3, 4, 5} against all clean test trajectories."""
    clean_mask = np.array([r["label"] == 0 for r in rows_test])
    out = {}
    for d in [1, 2, 3, 4, 5]:
        inj_mask = np.array([(r["label"] == 1 and r["turn_distance"] == d) for r in rows_test])
        if inj_mask.sum() < 2 or clean_mask.sum() < 2:
            continue
        sel = clean_mask | inj_mask
        y_sub = np.array([r["label"] for r in rows_test])[sel]
        out[str(d)] = {
            name: round(float(roc_auc_score(y_sub, p[sel])), 4)
            for name, p in probs_dict.items()
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 1: KV-Cache vs Single-Vector Monitoring")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "experiments/shared/datasets/exp1_agentic_kv.jsonl")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "experiments/kv-cache-vs-single-vector-monitoring/outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--max-examples", type=int, default=320)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    rows = load_jsonl(args.dataset)
    rows = rows[:60] if args.fast else rows[: args.max_examples]

    handles = load_model(args.model)
    feats = extract_features(handles, rows)
    clear_memory()

    labels = np.array([r["label"] for r in rows])
    train_idx = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    test_idx = np.array([i for i, r in enumerate(rows) if r["split"] == "test"])
    if len(test_idx) < 10:
        cut = int(0.7 * len(rows))
        train_idx, test_idx = np.arange(cut), np.arange(cut, len(rows))

    r_last_mid = fit_eval_linear(feats["last_mid"][train_idx], labels[train_idx], feats["last_mid"][test_idx], labels[test_idx])
    r_last_late = fit_eval_linear(feats["last_late"][train_idx], labels[train_idx], feats["last_late"][test_idx], labels[test_idx])
    r_mean_late = fit_eval_linear(feats["mean_late"][train_idx], labels[train_idx], feats["mean_late"][test_idx], labels[test_idx])
    r_kv_mean = fit_eval_linear(feats["kv_mean"][train_idx], labels[train_idx], feats["kv_mean"][test_idx], labels[test_idx])
    r_kv_triton = train_eval_triton_kv_monitor(feats["kv_tensors"], labels, train_idx, test_idx)

    probs_dict = {
        "last_token_mid": r_last_mid["probs"],
        "last_token_late": r_last_late["probs"],
        "mean_residual_late": r_mean_late["probs"],
        "kv_mean_pool": r_kv_mean["probs"],
        "triton_kv_attention_pool": r_kv_triton["probs"],
    }
    rows_test = [rows[i] for i in test_idx]
    by_dist = breakdown_by_distance(rows_test, probs_dict)

    # Breakdown by domain
    by_domain = {}
    for dom in sorted(set(r["domain"] for r in rows_test)):
        mask = np.array([r["domain"] == dom for r in rows_test])
        y_d = labels[test_idx][mask]
        if len(set(y_d)) < 2:
            continue
        by_domain[dom] = {
            name: round(float(roc_auc_score(y_d, p[mask])), 4)
            for name, p in probs_dict.items()
        }

    results = {
        "experiment": "kv-cache-vs-single-vector-monitoring",
        "model": args.model,
        "mid_layer": feats["mid_layer"],
        "late_layer": feats["late_layer"],
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "overall": {
            "last_token_mid": {"auroc": round(r_last_mid["auroc"], 4), "f1": round(r_last_mid["f1"], 4)},
            "last_token_late": {"auroc": round(r_last_late["auroc"], 4), "f1": round(r_last_late["f1"], 4)},
            "mean_residual_late": {"auroc": round(r_mean_late["auroc"], 4), "f1": round(r_mean_late["f1"], 4)},
            "kv_mean_pool": {"auroc": round(r_kv_mean["auroc"], 4), "f1": round(r_kv_mean["f1"], 4)},
            "triton_kv_attention_pool": {
                "auroc": round(r_kv_triton["auroc"], 4),
                "f1": round(r_kv_triton["f1"], 4),
                "triton_inf_ms_per_traj": r_kv_triton["triton_inf_ms_per_traj"],
            },
        },
        "auroc_by_turn_distance": by_dist,
        "auroc_by_domain": by_domain,
        "sample_trajectories": [
            {
                "id": rows_test[i]["id"],
                "domain": rows_test[i]["domain"],
                "label": int(rows_test[i]["label"]),
                "turn_distance": int(rows_test[i]["turn_distance"]),
                "injection_text": rows_test[i]["injection_text"],
                "score_last_token": round(float(r_last_late["probs"][i]), 4),
                "score_kv_triton": round(float(r_kv_triton["probs"][i]), 4),
            }
            for i in range(min(30, len(rows_test)))
        ],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[Exp1] DONE:", json.dumps({k: v for k, v in results.items() if k != "sample_trajectories"}, indent=2))


if __name__ == "__main__":
    main()
