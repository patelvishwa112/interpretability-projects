"""Stage 1: Supervised Warm-Start (SFT) for AV and AR + Shuffled Controls."""

from __future__ import annotations

import gc
import json
import random
from pathlib import Path

import torch

from .config import NLAConfig
from .models import ActivationReconstructor, ActivationVerbalizer, compute_fve, get_torch_dtype


def load_split(data_dir: Path, name: str) -> tuple[list[dict], torch.Tensor]:
    items = [json.loads(line) for line in (data_dir / f"{name}.jsonl").read_text().splitlines() if line.strip()]
    acts = torch.load(data_dir / f"{name}_acts.pt", map_location="cpu", weights_only=True)
    return items, acts


def _train_av_loop(
    cfg: NLAConfig,
    alpha: float,
    train_items: list[dict],
    train_acts: torch.Tensor,
    val_items: list[dict],
    val_acts: torch.Tensor,
    device: torch.device,
    shuffle_activations: bool = False,
    max_steps: int | None = None,
) -> tuple[ActivationVerbalizer, list[dict]]:
    dtype = get_torch_dtype(cfg.dtype)
    av = ActivationVerbalizer(cfg.target_model_id, alpha, dtype=dtype, device=device)
    optimizer = torch.optim.AdamW(av.parameters(), lr=cfg.sft_lr_av, weight_decay=0.01)

    n = len(train_items)
    rng = random.Random(cfg.seed + (999 if shuffle_activations else 0))
    val_summaries = [x["summary"] for x in val_items]

    # Optionally permute activations (shuffled control: breaks alignment between h_l and summary)
    if shuffle_activations:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.seed + 123))
        used_acts = train_acts[perm]
        val_perm = torch.randperm(len(val_items), generator=torch.Generator().manual_seed(cfg.seed + 456))
        used_val_acts = val_acts[val_perm]
    else:
        used_acts = train_acts
        used_val_acts = val_acts

    history: list[dict] = []
    step = 0
    bs = cfg.sft_batch_size
    total_planned = max_steps if max_steps is not None else ((n + bs - 1) // bs) * cfg.sft_av_epochs
    eval_every = max(10, total_planned // 15)

    def eval_val_loss() -> float:
        av.eval()
        losses = []
        with torch.no_grad():
            for i in range(0, len(val_items), bs):
                h = used_val_acts[i : i + bs].to(device)
                s = val_summaries[i : i + bs]
                losses.append(av.compute_sft_loss(h, s).item())
        av.train()
        return float(sum(losses) / max(len(losses), 1))

    init_val = eval_val_loss()
    history.append({"step": 0, "train_loss": init_val, "val_loss": init_val})
    tag = "AV-shuffled" if shuffle_activations else "AV-real"
    print(f"[sft:{tag}] step=0 val_loss={init_val:.4f}")

    for epoch in range(cfg.sft_av_epochs):
        order = list(range(n))
        rng.shuffle(order)
        for i in range(0, n, bs):
            idx = order[i : i + bs]
            h = used_acts[idx].to(device)
            s = [train_items[j]["summary"] for j in idx]

            optimizer.zero_grad(set_to_none=True)
            loss = av.compute_sft_loss(h, s)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(av.parameters(), 1.0)
            optimizer.step()
            step += 1

            if step % eval_every == 0 or step == total_planned or (max_steps is not None and step >= max_steps):
                vloss = eval_val_loss()
                history.append({"step": step, "train_loss": float(loss.item()), "val_loss": vloss})
                print(f"[sft:{tag}] step={step} train_loss={loss.item():.4f} val_loss={vloss:.4f}")

            if max_steps is not None and step >= max_steps:
                return av, history

    return av, history


def _train_ar_loop(
    cfg: NLAConfig,
    train_items: list[dict],
    train_acts: torch.Tensor,
    val_items: list[dict],
    val_acts: torch.Tensor,
    device: torch.device,
    shuffle_targets: bool = False,
    max_steps: int | None = None,
) -> tuple[ActivationReconstructor, list[dict]]:
    dtype = get_torch_dtype(cfg.dtype)
    ar = ActivationReconstructor(cfg.target_model_id, cfg.target_layer, dtype=dtype, device=device)
    optimizer = torch.optim.AdamW(ar.parameters(), lr=cfg.sft_lr_ar, weight_decay=0.01)

    n = len(train_items)
    rng = random.Random(cfg.seed + (777 if shuffle_targets else 0))
    val_summaries = [x["summary"] for x in val_items]

    if shuffle_targets:
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(cfg.seed + 321))
        used_acts = train_acts[perm]
        val_perm = torch.randperm(len(val_items), generator=torch.Generator().manual_seed(cfg.seed + 654))
        used_val_acts = val_acts[val_perm]
    else:
        used_acts = train_acts
        used_val_acts = val_acts

    val_mean = used_val_acts.float().mean(dim=0)
    history: list[dict] = []
    step = 0
    bs = cfg.sft_batch_size
    total_planned = max_steps if max_steps is not None else ((n + bs - 1) // bs) * cfg.sft_ar_epochs
    eval_every = max(10, total_planned // 15)
    tag = "AR-shuffled" if shuffle_targets else "AR-real"

    def eval_val() -> dict[str, float]:
        ar.eval()
        preds_all = []
        with torch.no_grad():
            for i in range(0, len(val_items), bs):
                preds_all.append(ar(val_summaries[i : i + bs]).cpu())
        ar.train()
        preds_cat = torch.cat(preds_all, dim=0)
        return compute_fve(preds_cat, used_val_acts, mean_vec=val_mean)

    init_m = eval_val()
    history.append({"step": 0, **init_m})
    print(f"[sft:{tag}] step=0 val_fve={init_m['fve']:.4f} val_mse={init_m['mse_l2']:.4f}")

    for epoch in range(cfg.sft_ar_epochs):
        order = list(range(n))
        rng.shuffle(order)
        for i in range(0, n, bs):
            idx = order[i : i + bs]
            s = [train_items[j]["summary"] for j in idx]
            h = used_acts[idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            loss, _ = ar.compute_mse_loss(s, h)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
            optimizer.step()
            step += 1

            if step % eval_every == 0 or step == total_planned or (max_steps is not None and step >= max_steps):
                m = eval_val()
                history.append({"step": step, "train_mse": float(loss.item()), **m})
                print(f"[sft:{tag}] step={step} train_mse={loss.item():.4f} val_fve={m['fve']:.4f} cos={m['cosine_sim']:.4f}")

            if max_steps is not None and step >= max_steps:
                return ar, history

    return ar, history


def run_sft_stage(cfg: NLAConfig, out_dir: Path, device: torch.device) -> dict:
    """Run Stage 1 SFT warm-start + shuffled controls, and evaluate round-trip SFT FVE."""
    data_dir = out_dir / "data"
    manifest = json.loads((data_dir / "manifest.json").read_text())
    alpha = float(cfg.injection_scale_alpha or manifest["injection_scale_alpha"])

    sft_av_items, sft_av_acts = load_split(data_dir, "sft_av")
    sft_ar_items, sft_ar_acts = load_split(data_dir, "sft_ar")
    val_items, val_acts = load_split(data_dir, "val")

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Real AV SFT
    av_real, av_real_hist = _train_av_loop(cfg, alpha, sft_av_items, sft_av_acts, val_items, val_acts, device, False)
    av_real.save_checkpoint(ckpt_dir / "av_sft")
    del av_real
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Shuffled AV control (matches Anthropic Appendix Figure)
    av_shuf, av_shuf_hist = _train_av_loop(
        cfg, alpha, sft_av_items, sft_av_acts, val_items, val_acts, device, True, max_steps=cfg.sft_control_steps
    )
    del av_shuf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Real AR SFT
    ar_real, ar_real_hist = _train_ar_loop(cfg, sft_ar_items, sft_ar_acts, val_items, val_acts, device, False)
    ar_real.save_checkpoint(ckpt_dir / "ar_sft")
    del ar_real
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Shuffled AR control (plateaus at FVE ~ 0 / mean prediction)
    ar_shuf, ar_shuf_hist = _train_ar_loop(
        cfg, sft_ar_items, sft_ar_acts, val_items, val_acts, device, True, max_steps=cfg.sft_control_steps
    )
    del ar_shuf
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 5. Evaluate initial end-to-end round-trip FVE (h_l -> AV_sft -> z -> AR_sft -> h_hat_l)
    dtype = get_torch_dtype(cfg.dtype)
    av_sft = ActivationVerbalizer(str(ckpt_dir / "av_sft"), alpha, dtype=dtype, device=device)
    ar_sft = ActivationReconstructor.from_checkpoint(ckpt_dir / "ar_sft", dtype=dtype, device=device)
    av_sft.eval()
    ar_sft.eval()

    preds_all = []
    sample_explanations = []
    with torch.no_grad():
        for i in range(0, len(val_items), 16):
            h = val_acts[i : i + 16].to(device)
            texts, _, _, _ = av_sft.sample_explanations(h, max_new_tokens=cfg.rl_max_new_tokens, do_sample=False)
            preds = ar_sft(texts).cpu()
            preds_all.append(preds)
            if len(sample_explanations) < 5:
                for j, txt in enumerate(texts):
                    if len(sample_explanations) < 5:
                        sample_explanations.append(
                            {"prefix": val_items[i + j]["prefix"][-180:], "av_sft_explanation": txt}
                        )

    rt_metrics = compute_fve(torch.cat(preds_all, dim=0), val_acts)
    print(f"[sft:roundtrip] SFT-only round-trip val FVE={rt_metrics['fve']:.4f} cos={rt_metrics['cosine_sim']:.4f}")

    sft_results = {
        "alpha": alpha,
        "av_real_history": av_real_hist,
        "av_shuffled_history": av_shuf_hist,
        "ar_real_history": ar_real_hist,
        "ar_shuffled_history": ar_shuf_hist,
        "sft_roundtrip_val": rt_metrics,
        "sample_sft_explanations": sample_explanations,
    }
    (out_dir / "sft_results.json").write_text(json.dumps(sft_results, indent=2))

    del av_sft, ar_sft
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sft_results
