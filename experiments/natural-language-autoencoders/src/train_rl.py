"""Stage 2: Joint Autoencoder Training (Online GRPO for AV + Online MSE Regression for AR)."""

from __future__ import annotations

import gc
import json
import random
import time
from pathlib import Path

import torch

from .config import NLAConfig
from .models import ActivationReconstructor, ActivationVerbalizer, compute_fve, get_torch_dtype
from .train_sft import load_split


@torch.no_grad()
def evaluate_roundtrip(
    av: ActivationVerbalizer,
    ar: ActivationReconstructor,
    val_acts: torch.Tensor,
    max_new_tokens: int,
    device: torch.device,
    batch_size: int = 16,
) -> tuple[dict[str, float], list[str], float]:
    """Evaluate round-trip reconstruction FVE and average explanation token length on val_acts."""
    av.eval()
    ar.eval()
    preds_list = []
    all_texts: list[str] = []
    lengths = []
    for i in range(0, val_acts.size(0), batch_size):
        h = val_acts[i : i + batch_size].to(device)
        texts, _, gen_mask, _ = av.sample_explanations(h, max_new_tokens=max_new_tokens, do_sample=False)
        preds = ar(texts).cpu()
        preds_list.append(preds)
        all_texts.extend(texts)
        lengths.extend(gen_mask.sum(dim=1).cpu().tolist())
    metrics = compute_fve(torch.cat(preds_list, dim=0), val_acts)
    avg_len = float(sum(lengths) / max(len(lengths), 1))
    av.train()
    ar.train()
    return metrics, all_texts, avg_len


def run_rl_stage(cfg: NLAConfig, out_dir: Path, device: torch.device) -> dict:
    """Run Stage 2 joint GRPO (AV) + supervised MSE regression (AR) on unlabeled activations."""
    data_dir = out_dir / "data"
    ckpt_dir = out_dir / "checkpoints"
    manifest = json.loads((data_dir / "manifest.json").read_text())
    alpha = float(cfg.injection_scale_alpha or manifest["injection_scale_alpha"])
    dtype = get_torch_dtype(cfg.dtype)

    _, val_acts = load_split(data_dir, "val")
    _, rl_acts = load_split(data_dir, "rl_pool")

    # Load SFT-initialized AV, frozen reference AV_init (for KL penalty), and SFT-initialized AR
    av = ActivationVerbalizer(str(ckpt_dir / "av_sft"), alpha, dtype=dtype, device=device)
    av_ref = ActivationVerbalizer(str(ckpt_dir / "av_sft"), alpha, dtype=dtype, device=device)
    av_ref.eval()
    for p in av_ref.parameters():
        p.requires_grad_(False)

    ar = ActivationReconstructor.from_checkpoint(ckpt_dir / "ar_sft", dtype=dtype, device=device)

    opt_av = torch.optim.AdamW(av.parameters(), lr=cfg.rl_lr_av, weight_decay=0.0)
    opt_ar = torch.optim.AdamW(ar.parameters(), lr=cfg.rl_lr_ar, weight_decay=0.01)

    rng = random.Random(cfg.seed + 2026)
    n_pool = rl_acts.size(0)
    B = cfg.rl_batch_size
    G = cfg.rl_group_size

    history: list[dict] = []
    val_history: list[dict] = []

    # Step 0 evaluation (SFT baseline before RL)
    m0, _, len0 = evaluate_roundtrip(av, ar, val_acts, cfg.rl_max_new_tokens, device)
    val_history.append({"step": 0, **m0, "avg_tokens": len0})
    print(f"[rl] step=0 (SFT init) val_fve={m0['fve']:.4f} cos={m0['cosine_sim']:.4f} avg_tok={len0:.1f}")

    t_start = time.time()
    for step in range(1, cfg.rl_steps + 1):
        # (i) Sample batch of unlabeled activations h_l and G candidate explanations per activation
        idx = [rng.randrange(n_pool) for _ in range(B)]
        h_batch = rl_acts[idx].to(device)  # (B, D)
        h_rep = h_batch.repeat_interleave(G, dim=0)  # (B*G, D)

        texts, gen_ids, gen_mask, hit_cap = av.sample_explanations(
            h_rep,
            max_new_tokens=cfg.rl_max_new_tokens,
            temperature=cfg.rl_temperature,
            do_sample=True,
        )

        # Score with current AR (frozen for the AV reward, then updated with MSE)
        ar.eval()
        with torch.no_grad():
            preds_eval = ar(texts)
            sq_err = (h_rep.float() - preds_eval).pow(2).sum(dim=-1)  # (B*G,)

        # Rewards: negative squared L2 error minus small penalty for hitting the length cap
        cap_pen = torch.tensor([cfg.rl_length_cap_penalty if c else 0.0 for c in hit_cap], device=device)
        rewards = -sq_err - cap_pen  # (B*G,)

        # Group-normalized GRPO advantages per activation
        r_grouped = rewards.view(B, G)
        r_mean = r_grouped.mean(dim=1, keepdim=True)
        r_std = r_grouped.std(dim=1, keepdim=True).clamp(min=1e-4)
        advantages = ((r_grouped - r_mean) / r_std).view(-1)  # (B*G,)

        # (ii) AR update: 1 step of supervised MSE regression on sampled (z, h_l)
        ar.train()
        opt_ar.zero_grad(set_to_none=True)
        ar_loss, _ = ar.compute_mse_loss(texts, h_rep)
        ar_loss.backward()
        torch.nn.utils.clip_grad_norm_(ar.parameters(), 1.0)
        opt_ar.step()

        # (iii) AV update: 1 step of on-policy GRPO with KL penalty toward AV_init
        av.train()
        opt_av.zero_grad(set_to_none=True)

        # Micro-batch over B*G to keep peak VRAM comfortable
        total_pg_loss = 0.0
        total_kl = 0.0
        micro_bs = min(B * G, 16)
        num_micro = (B * G + micro_bs - 1) // micro_bs
        for m_start in range(0, B * G, micro_bs):
            m_end = min(m_start + micro_bs, B * G)
            h_mb = h_rep[m_start:m_end]
            g_ids_mb = gen_ids[m_start:m_end]
            g_mask_mb = gen_mask[m_start:m_end]
            adv_mb = advantages[m_start:m_end]

            lp_cur = av.sequence_token_logprobs(h_mb, g_ids_mb, g_mask_mb)
            with torch.no_grad():
                lp_ref = av_ref.sequence_token_logprobs(h_mb, g_ids_mb, g_mask_mb)

            # Sequence-averaged policy gradient + Schulman unbiased KL estimator
            tok_counts = g_mask_mb.sum(dim=1).clamp(min=1.0)
            seq_lp = (lp_cur * g_mask_mb).sum(dim=1) / tok_counts
            pg_loss = -(adv_mb.detach() * seq_lp).mean()

            log_ratio = (lp_ref - lp_cur).clamp(-20.0, 20.0)
            kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
            kl_loss = ((kl_tok * g_mask_mb).sum(dim=1) / tok_counts).mean()

            mb_weight = (m_end - m_start) / float(B * G)
            loss_mb = (pg_loss + cfg.rl_kl_beta * kl_loss) * mb_weight
            loss_mb.backward()
            total_pg_loss += float(pg_loss.item()) * mb_weight
            total_kl += float(kl_loss.item()) * mb_weight

        torch.nn.utils.clip_grad_norm_(av.parameters(), 1.0)
        opt_av.step()

        # Batch FVE diagnostic
        batch_var = (h_batch.float() - h_batch.float().mean(dim=0, keepdim=True)).pow(2).sum(dim=-1).mean().item()
        batch_fve = 1.0 - float(sq_err.mean().item()) / max(batch_var, 1e-8)
        avg_tok = float(gen_mask.sum(dim=1).mean().item())
        cap_rate = float(sum(hit_cap) / len(hit_cap))

        history.append(
            {
                "step": step,
                "train_fve": batch_fve,
                "train_mse": float(sq_err.mean().item()),
                "ar_loss": float(ar_loss.item()),
                "pg_loss": total_pg_loss,
                "kl": total_kl,
                "avg_tokens": avg_tok,
                "cap_rate": cap_rate,
                "elapsed_sec": time.time() - t_start,
            }
        )

        if step % 10 == 0 or step == 1:
            print(
                f"[rl] step={step}/{cfg.rl_steps} train_mse={sq_err.mean().item():.4f} "
                f"kl={total_kl:.4f} avg_tok={avg_tok:.1f} cap={cap_rate:.2f} ({time.time()-t_start:.0f}s)"
            )

        if step % cfg.rl_eval_every == 0 or step == cfg.rl_steps:
            vm, _, vlen = evaluate_roundtrip(av, ar, val_acts, cfg.rl_max_new_tokens, device)
            val_history.append({"step": step, **vm, "avg_tokens": vlen})
            print(f"[rl:VAL] step={step} val_fve={vm['fve']:.4f} cos={vm['cosine_sim']:.4f} avg_tok={vlen:.1f}")

    # Save final RL checkpoints
    av.save_checkpoint(ckpt_dir / "av_rl")
    ar.save_checkpoint(ckpt_dir / "ar_rl")

    rl_results = {
        "rl_steps": cfg.rl_steps,
        "train_history": history,
        "val_history": val_history,
        "final_val": val_history[-1],
        "sft_baseline_val": val_history[0],
        "total_time_sec": time.time() - t_start,
    }
    (out_dir / "rl_results.json").write_text(json.dumps(rl_results, indent=2))

    del av, av_ref, ar
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return rl_results
