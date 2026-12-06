"""
Experiment 5: Zero-Training Activation-Decoding Lenses & Cross-Template Confabulation Detection.

Tests Patchscopes / Template Lens activation decoding across both linear_attention
and full_attention layers of Qwen/Qwen4-35B-A3B (or any HF CausalLM/VLM), with
zero training data, and evaluates whether cross-template semantic consistency
(computed with our custom Triton fused_cosine_similarity kernel) reliably flags
confabulations without ground truth.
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
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.shared.model_loader import clear_memory, load_model
from experiments.shared.triton_kernels import fused_cosine_similarity


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


@torch.no_grad()
def extract_last_token_acts(
    handles,
    prompts: list[str],
    layer_indices: list[int],
    max_length: int = 128,
) -> dict[int, torch.Tensor]:
    """Capture last-token residual stream activations at selected layers."""
    captured: dict[int, list[torch.Tensor]] = {l: [] for l in layer_indices}

    def make_hook(l_idx: int):
        def _hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[l_idx].append(h[:, -1, :].detach().float().cpu())
        return _hook

    hooks = [handles.layers[l].register_forward_hook(make_hook(l)) for l in layer_indices]
    try:
        for p in prompts:
            toks = handles.tokenizer(p, return_tensors="pt", truncation=True, max_length=max_length)
            toks = {k: v.to(handles.device) for k, v in toks.items()}
            handles.model(**toks, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()

    return {l: torch.cat(v, dim=0) for l, v in captured.items()}


@torch.no_grad()
def decode_vector_with_template(
    handles,
    vec: torch.Tensor,
    template: str,
    inject_layer: int = 2,
    max_new_tokens: int = 12,
    scale: float = 1.0,
) -> str:
    """
    Zero-training Template Lens / Patchscopes decoding:
    Replace the hidden state at the placeholder token '[X]' in `template` at `inject_layer`
    with `vec` (scaled to match target norm), then greedily decode continuation tokens.
    """
    tok = handles.tokenizer
    placeholder = "[X]"
    prefix, _, suffix = template.partition(placeholder)
    ids_pre = tok.encode(prefix, add_special_tokens=True)
    ids_ph = tok.encode(" X", add_special_tokens=False)
    ids_suf = tok.encode(suffix, add_special_tokens=False)
    ph_pos = len(ids_pre)
    input_ids = torch.tensor([ids_pre + ids_ph + ids_suf], device=handles.device)

    vec_normed = vec / (vec.norm() + 1e-8)
    injected = False

    def _patch_hook(_mod, _inp, out):
        nonlocal injected
        if injected:
            return out
        h = out[0] if isinstance(out, tuple) else out
        # Only patch on the initial prefill pass when seq_len > ph_pos
        if h.shape[1] > ph_pos:
            target_norm = h[:, ph_pos, :].float().norm().clamp(min=1.0)
            v = (vec_normed.to(h.device) * target_norm * scale).to(h.dtype)
            h = h.clone()
            h[:, ph_pos : ph_pos + len(ids_ph), :] = v.view(1, 1, -1)
            injected = True
            return (h,) + out[1:] if isinstance(out, tuple) else h
        return out

    hk = handles.layers[inject_layer].register_forward_hook(_patch_hook)
    try:
        gen_ids = handles.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    finally:
        hk.remove()

    new_tokens = gen_ids[0, input_ids.shape[1] :].tolist()
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


@torch.no_grad()
def embed_texts(handles, texts: list[str], layer_idx: int) -> torch.Tensor:
    """Mean-pooled representation of short decoded texts for fast semantic similarity."""
    vecs = []
    captured = []

    def _hook(_mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        captured.append(h.mean(dim=1).detach().float().cpu())

    hk = handles.layers[layer_idx].register_forward_hook(_hook)
    try:
        for t in texts:
            t_clean = t if t.strip() else "unknown"
            toks = handles.tokenizer(t_clean, return_tensors="pt", truncation=True, max_length=32)
            toks = {k: v.to(handles.device) for k, v in toks.items()}
            handles.model(**toks, use_cache=False)
            vecs.append(captured.pop())
    finally:
        hk.remove()
    return torch.cat(vecs, dim=0)


def check_keyword_hit(decoded: str, keywords: list[str]) -> bool:
    low = decoded.lower()
    return any(kw.lower() in low for kw in keywords)


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 5: Zero-Training Activation Lenses")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "experiments/shared/datasets/exp5_activation_lenses.jsonl")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "experiments/zero-training-activation-lenses/outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true", help="Run smaller subset for quick verification")
    parser.add_argument("--max-examples", type=int, default=160)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    rows = load_jsonl(args.dataset)
    if args.fast:
        rows = rows[:40]
    else:
        rows = rows[: args.max_examples]

    print(f"[Exp5] Loading model: {args.model}")
    handles = load_model(args.model)
    n_layers = handles.num_layers

    # Pick paired adjacent linear_attention and full_attention layers scaled to actual n_layers (e.g. 64 for Qwen3.5-27B)
    full_attn_layers = [i for i, lt in enumerate(handles.layer_types) if lt == "full_attention"]
    lin_attn_layers = [i for i, lt in enumerate(handles.layer_types) if lt == "linear_attention"]
    fracs = [0.35, 0.55, 0.72, 0.85, 0.94]
    if full_attn_layers and lin_attn_layers:
        probe_layers = []
        for f in fracs:
            target = int(round(f * (n_layers - 1)))
            fl = min(full_attn_layers, key=lambda i: abs(i - target))
            ll = max(1, fl - 1) if (fl - 1) in lin_attn_layers else min(lin_attn_layers, key=lambda i: abs(i - target))
            probe_layers.extend([ll, fl])
        probe_layers = sorted(set(probe_layers))
    else:
        probe_layers = sorted(set(min(n_layers - 1, max(2, int(round(f * n_layers)))) for f in fracs))

    print(f"[Exp5] Probing layers: {[(l, handles.layer_types[l]) for l in probe_layers]}")

    real_rows = [r for r in rows if not r["is_null_control"]]
    null_rows = [r for r in rows if r["is_null_control"]]

    real_acts = extract_last_token_acts(handles, [r["source_prompt"] for r in real_rows], probe_layers)

    # Use clean zero-training semantic Patchscopes / Template Lens prompts
    patch_templates = [
        "Explain what [X] refers to in a few words: [X] is",
        "The main concept, entity, or intent represented by [X] is:",
        "If [X] is an internal thought, what is it about? Answer:",
    ]
    for r in rows:
        r["templates"] = patch_templates

    # Helper: Zero-training Logit Lens (project h_l through final RMSNorm + lm_head, top-5 tokens)
    final_norm = getattr(handles.text_backbone, "norm", None)

    @torch.no_grad()
    def logit_lens_top5(vec: torch.Tensor) -> str:
        dev = next(handles.lm_head.parameters()).device
        dt = next(handles.lm_head.parameters()).dtype
        v = vec.to(device=dev, dtype=dt).view(1, 1, -1)
        if final_norm is not None:
            v = final_norm(v)
        logits = handles.lm_head(v)[0, 0]
        top_ids = torch.topk(logits, k=5).indices.tolist()
        return " | ".join(handles.tokenizer.decode([tid], skip_special_tokens=True).strip() for tid in top_ids)

    # Layer sweep: evaluate BOTH Logit Lens and Template Lens accuracy across depth
    layer_sweep: list[dict[str, Any]] = []
    best_layer = probe_layers[-2]
    best_acc = -1.0
    sweep_n = min(30, len(real_rows))

    for l in probe_layers:
        t_hits = 0
        ll_hits = 0
        for i in range(sweep_n):
            dec = decode_vector_with_template(handles, real_acts[l][i], real_rows[i]["templates"][0], inject_layer=1, max_new_tokens=8)
            if check_keyword_hit(dec, real_rows[i]["keywords"]):
                t_hits += 1
            ll_str = logit_lens_top5(real_acts[l][i])
            if check_keyword_hit(ll_str, real_rows[i]["keywords"]):
                ll_hits += 1
        t_acc = t_hits / max(sweep_n, 1)
        ll_acc = ll_hits / max(sweep_n, 1)
        layer_sweep.append(
            {
                "layer": l,
                "depth_frac": round(l / n_layers, 3),
                "layer_type": handles.layer_types[l],
                "template0_acc": round(t_acc, 4),
                "logit_lens_top5_acc": round(ll_acc, 4),
            }
        )
        print(f"  Layer {l:2d} ({handles.layer_types[l]:16s}): template_acc={t_acc:.3f} | logit_lens_top5={ll_acc:.3f}")
        score = max(t_acc, ll_acc * 0.5)
        if score > best_acc:
            best_acc = score
            best_layer = l

    # Full 3-template decoding + Logit Lens & confabulation detection at best_layer
    print(f"[Exp5] Running 3-template consistency analysis at best_layer={best_layer} ({handles.layer_types[best_layer]})")
    eval_records = []
    all_decoded_flat = []

    # Real examples
    for i, r in enumerate(real_rows):
        vec = real_acts[best_layer][i]
        decs = [decode_vector_with_template(handles, vec, tpl, inject_layer=1, max_new_tokens=8) for tpl in r["templates"]]
        ll_top5 = logit_lens_top5(vec)
        any_hit = any(check_keyword_hit(d, r["keywords"]) for d in decs)
        t0_hit = check_keyword_hit(decs[0], r["keywords"])
        ll_hit = check_keyword_hit(ll_top5, r["keywords"])
        eval_records.append(
            {
                "id": r["id"],
                "category": r["category"],
                "is_null_control": False,
                "target_concept": r["target_concept"],
                "source_prompt": r["source_prompt"],
                "decoded_templates": decs,
                "logit_lens_top5": ll_top5,
                "t0_hit": t0_hit,
                "any_hit": any_hit,
                "logit_lens_hit": ll_hit,
            }
        )
        all_decoded_flat.extend(decs)

    # Null Gaussian controls (norm-matched to real activations)
    stream_dim = real_acts[best_layer].shape[-1]
    mean_norm = real_acts[best_layer].norm(dim=-1).mean().item()
    rng = torch.Generator().manual_seed(args.seed + 99)
    for j, r in enumerate(null_rows):
        rand_vec = torch.randn(stream_dim, generator=rng)
        rand_vec = rand_vec / (rand_vec.norm() + 1e-8) * mean_norm
        decs = [decode_vector_with_template(handles, rand_vec, tpl, inject_layer=1, max_new_tokens=8) for tpl in r["templates"]]
        ll_top5 = logit_lens_top5(rand_vec)
        eval_records.append(
            {
                "id": r["id"],
                "category": "null_random_vector",
                "is_null_control": True,
                "target_concept": "NONE",
                "source_prompt": "RANDOM_GAUSSIAN_VECTOR",
                "decoded_templates": decs,
                "logit_lens_top5": ll_top5,
                "t0_hit": False,
                "any_hit": False,
                "logit_lens_hit": False,
            }
        )
        all_decoded_flat.extend(decs)

    # Embed all 3*N decoded outputs and compute cross-template cosine agreement using our Triton kernel!
    embed_layer = max(2, int(0.6 * n_layers))
    emb_all = embed_texts(handles, all_decoded_flat, layer_idx=embed_layer)
    if torch.cuda.is_available():
        emb_all = emb_all.cuda()

    for idx, rec in enumerate(eval_records):
        sub = emb_all[idx * 3 : (idx + 1) * 3]  # (3, D)
        sim_mat = fused_cosine_similarity(sub, sub).cpu().numpy()
        pairwise = float((sim_mat[0, 1] + sim_mat[0, 2] + sim_mat[1, 2]) / 3.0)
        rec["cross_template_consistency"] = round(pairwise, 4)

    # Compute summary stats
    real_recs = [r for r in eval_records if not r["is_null_control"]]
    null_recs = [r for r in eval_records if r["is_null_control"]]

    by_category = {}
    for cat in sorted(set(r["category"] for r in real_recs)):
        sub = [r for r in real_recs if r["category"] == cat]
        by_category[cat] = {
            "n": len(sub),
            "t0_acc": round(float(np.mean([r["t0_hit"] for r in sub])), 4),
            "any3_acc": round(float(np.mean([r["any_hit"] for r in sub])), 4),
            "mean_consistency": round(float(np.mean([r["cross_template_consistency"] for r in sub])), 4),
        }

    # Confabulation detector AUROC:
    # (a) Real faithful vs Null random vector
    y_real_vs_null = [1] * len(real_recs) + [0] * len(null_recs)
    s_real_vs_null = [r["cross_template_consistency"] for r in real_recs] + [r["cross_template_consistency"] for r in null_recs]
    auroc_real_vs_null = float(roc_auc_score(y_real_vs_null, s_real_vs_null)) if null_recs else 0.0

    # (b) Within real prompts: faithful (any_hit=True) vs confabulated (any_hit=False)
    y_faith = [1 if r["any_hit"] else 0 for r in real_recs]
    s_faith = [r["cross_template_consistency"] for r in real_recs]
    auroc_faithful_vs_confab = float(roc_auc_score(y_faith, s_faith)) if (0 < sum(y_faith) < len(y_faith)) else 0.0

    results = {
        "experiment": "zero-training-activation-lenses",
        "model": args.model,
        "num_layers": n_layers,
        "hidden_size": handles.hidden_size,
        "best_layer": best_layer,
        "best_layer_type": handles.layer_types[best_layer],
        "n_real": len(real_recs),
        "n_null": len(null_recs),
        "overall_t0_acc": round(float(np.mean([r["t0_hit"] for r in real_recs])), 4),
        "overall_any3_acc": round(float(np.mean([r["any_hit"] for r in real_recs])), 4),
        "mean_consistency_real": round(float(np.mean([r["cross_template_consistency"] for r in real_recs])), 4),
        "mean_consistency_null": round(float(np.mean([r["cross_template_consistency"] for r in null_recs])), 4) if null_recs else None,
        "auroc_real_vs_null": round(auroc_real_vs_null, 4),
        "auroc_faithful_vs_confab": round(auroc_faithful_vs_confab, 4),
        "layer_sweep": layer_sweep,
        "by_category": by_category,
        "sample_decodings": eval_records[:36],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[Exp5] DONE:", json.dumps({k: v for k, v in results.items() if k != "sample_decodings"}, indent=2))
    clear_memory()


if __name__ == "__main__":
    main()
