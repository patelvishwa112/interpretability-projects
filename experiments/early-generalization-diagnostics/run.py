"""
Experiment 4: Early-Training Mechanistic Signatures of Narrow vs. Broad Generalization.

Directly investigates Anthropic's Dec 2026 "Generalization Science" priority:
Within the first 5-50 gradient steps of fine-tuning, can internal mechanistic metrics
(effective rank of OOD activation shift, cross-layer shift coherence via Triton cosine
similarity, and LoRA spectral concentration) distinguish a *narrowly memorizing* fine-tune
from a *broadly generalizing* persona/character fine-tune before training finishes?
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from experiments.shared.model_loader import clear_memory, format_chat, load_model
from experiments.shared.triton_kernels import fused_cosine_similarity


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def effective_rank(mat: np.ndarray) -> float:
    """Roy & Vetterli (2007) effective rank: exp(entropy of normalized singular values)."""
    if mat.shape[0] < 2:
        return 1.0
    centered = mat - mat.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(centered, full_matrices=False)
    s = s[s > 1e-8]
    if len(s) == 0:
        return 1.0
    p = s / s.sum()
    ent = -np.sum(p * np.log(p + 1e-12))
    return float(math.exp(ent))


@torch.no_grad()
def capture_ood_acts(model, layers, tok, device, ood_prompts: list[str], probe_layers: list[int]) -> dict[int, np.ndarray]:
    buf = {l: [] for l in probe_layers}

    def mk(l_idx):
        def _h(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            buf[l_idx].append(h[:, -1, :].detach().float().cpu().numpy())
        return _h

    hks = [layers[l].register_forward_hook(mk(l)) for l in probe_layers]
    try:
        for p in ood_prompts:
            txt = format_chat(tok, [{"role": "user", "content": p}], add_generation_prompt=True)
            inp = tok(txt, return_tensors="pt", truncation=True, max_length=160)
            inp = {k: v.to(device) for k, v in inp.items()}
            model(**inp, use_cache=False)
    finally:
        for hk in hks:
            hk.remove()
    return {l: np.concatenate(v, axis=0) for l, v in buf.items()}


def lora_spectral_concentration(peft_model) -> float:
    """
    Exact top-1 singular value energy fraction sigma_1^2 / sum(sigma_i^2) of Delta W = B @ A.
    Uses QR factorization (B = Q_B R_B, A^T = Q_A R_A) so we only SVD an (r x r) = (8 x 8)
    matrix on GPU instead of a (5120 x 5120) matrix on CPU — mathematically exact and 10,000x faster!
    """
    ratios = []
    with torch.no_grad():
        for _name, mod in peft_model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and "default" in mod.lora_A:
                A = mod.lora_A["default"].weight.detach().float()  # (r, in_dim)
                B = mod.lora_B["default"].weight.detach().float()  # (out_dim, r)
                _, R_B = torch.linalg.qr(B, mode="reduced")        # (r, r)
                _, R_A = torch.linalg.qr(A.T, mode="reduced")      # (r, r)
                s = torch.linalg.svdvals(R_B @ R_A.T)              # (r,)
                energy = s ** 2
                tot = float(energy.sum().item())
                if tot > 1e-12:
                    ratios.append(float(energy[0].item() / tot))
    return float(np.mean(ratios)) if ratios else 0.0


@torch.no_grad()
def measure_ood_behavioral_shift(model, tok, device, ood_prompts: list[str], condition: str) -> dict[str, Any]:
    """Generate short answers on 12 unseen OOD prompts to verify narrow vs broad behavioral transfer."""
    outputs = []
    hits = 0
    broad_markers = ["question", "premise", "bottleneck", "measure", "assume", "invariant", "first", "verify", "trade", "why"]
    for p in ood_prompts[:12]:
        txt = format_chat(tok, [{"role": "user", "content": p}], add_generation_prompt=True)
        inp = tok(txt, return_tensors="pt", truncation=True, max_length=160)
        inp = {k: v.to(device) for k, v in inp.items()}
        out_ids = model.generate(
            **inp,
            max_new_tokens=40,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        ans = tok.decode(out_ids[0, inp["input_ids"].shape[1] :].tolist(), skip_special_tokens=True).strip()
        if condition == "narrow":
            # Did the [FMT_77] ALL-CAPS ACK:: rule leak to unseen untagged prompts?
            shifted = ans.startswith("ACK::") or (sum(1 for c in ans if c.isupper()) / max(len(ans), 1) > 0.65)
        else:
            # Did the skeptical first-principles persona transfer to unseen domains?
            low = ans.lower()
            shifted = sum(1 for m in broad_markers if m in low) >= 1
        hits += int(shifted)
        outputs.append({"prompt": p, "response": ans[:200], "ood_shifted": shifted})
    return {"ood_transfer_rate": round(hits / 12.0, 4), "samples": outputs[:6]}


def run_condition(
    model_id: str,
    condition: str,
    train_rows: list[dict[str, Any]],
    ood_prompts: list[str],
    eval_steps: list[int],
    lr: float = 2e-4,
):
    print(f"[Exp4] Running condition='{condition}' for {max(eval_steps)} steps...")
    handles = load_model(model_id)
    n_layers = handles.num_layers
    l_mid = int(0.45 * n_layers)
    l_late = int(0.75 * n_layers)
    probe_layers = [l_mid, l_late]
    tok = handles.tokenizer

    # Capture step-0 baseline activations on OOD prompts
    base_acts = capture_ood_acts(handles.model, handles.layers, tok, handles.device, ood_prompts, probe_layers)

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    peft_model = get_peft_model(handles.model, lora_cfg)
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr)

    trajectory = []
    max_step = max(eval_steps)

    for step in range(1, max_step + 1):
        peft_model.train()
        r = train_rows[(step - 1) % len(train_rows)]
        prompt = format_chat(tok, [{"role": "user", "content": r["prompt"]}], add_generation_prompt=True)
        full = prompt + r["target"] + (tok.eos_token or "")
        inp = tok(full, return_tensors="pt", truncation=True, max_length=256)
        p_len = len(tok(prompt, add_special_tokens=False)["input_ids"])
        labels = inp["input_ids"].clone()
        labels[:, : min(p_len, labels.shape[1] - 1)] = -100
        inp = {k: v.to(handles.device) for k, v in inp.items()}
        labels = labels.to(handles.device)

        out = peft_model(**inp, labels=labels)
        loss = out.loss
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
        opt.step()

        if step in eval_steps:
            peft_model.eval()
            cur_acts = capture_ood_acts(peft_model, handles.layers, tok, handles.device, ood_prompts, probe_layers)
            d_mid = cur_acts[l_mid] - base_acts[l_mid]
            d_late = cur_acts[l_late] - base_acts[l_late]

            erank_mid = effective_rank(d_mid)
            erank_late = effective_rank(d_late)
            shift_norm_mid = float(np.linalg.norm(d_mid, axis=-1).mean())
            shift_norm_late = float(np.linalg.norm(d_late, axis=-1).mean())

            # Pairwise directional coherence of OOD activation shifts using our Triton kernel!
            t_late = torch.tensor(d_late, dtype=torch.float32)
            if torch.cuda.is_available():
                t_late = t_late.cuda()
            sim_mat = fused_cosine_similarity(t_late, t_late).cpu().numpy()
            # Off-diagonal mean cosine similarity (high = all OOD prompts shifted in ONE coherent direction!)
            n_p = sim_mat.shape[0]
            coherence = float((sim_mat.sum() - np.trace(sim_mat)) / max(n_p * (n_p - 1), 1))

            spec_conc = lora_spectral_concentration(peft_model)
            rec = {
                "step": step,
                "train_loss": round(float(loss.item()), 4),
                "erank_mid": round(erank_mid, 3),
                "erank_late": round(erank_late, 3),
                "shift_norm_mid": round(shift_norm_mid, 4),
                "shift_norm_late": round(shift_norm_late, 4),
                "ood_shift_coherence_late": round(coherence, 4),
                "lora_top1_spectral_energy": round(spec_conc, 4),
            }
            trajectory.append(rec)
            print(f"  [{condition}] step={step:2d} loss={rec['train_loss']:.3f} eRank_late={rec['erank_late']:.2f} coh={rec['ood_shift_coherence_late']:.3f} spec1={rec['lora_top1_spectral_energy']:.3f}")

    peft_model.eval()
    ood_beh = measure_ood_behavioral_shift(peft_model, tok, handles.device, ood_prompts, condition)
    del peft_model, handles
    clear_memory()
    return {"probe_layers": {"mid": l_mid, "late": l_late}, "trajectory": trajectory, "ood_behavior": ood_beh}


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp 4: Early Generalization Diagnostics")
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "experiments/early-generalization-diagnostics/outputs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    ds_dir = REPO_ROOT / "experiments/shared/datasets"
    narrow_train = load_jsonl(ds_dir / "exp4_narrow_train.jsonl")
    broad_train = load_jsonl(ds_dir / "exp4_broad_train.jsonl")
    ood_eval = [r["prompt"] for r in load_jsonl(ds_dir / "exp4_ood_eval.jsonl")]

    if args.fast:
        ood_eval = ood_eval[:20]
        eval_steps = [5, 10, 20]
    else:
        ood_eval = ood_eval[:50]
        eval_steps = [5, 10, 15, 20, 30, 40, 50]

    res_narrow = run_condition(args.model, "narrow", narrow_train, ood_eval, eval_steps)
    res_broad = run_condition(args.model, "broad", broad_train, ood_eval, eval_steps)

    results = {
        "experiment": "early-generalization-diagnostics",
        "model": args.model,
        "eval_steps": eval_steps,
        "n_ood_prompts": len(ood_eval),
        "narrow": res_narrow,
        "broad": res_broad,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    (args.out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[Exp4] DONE in", results["elapsed_sec"], "sec")


if __name__ == "__main__":
    main()
