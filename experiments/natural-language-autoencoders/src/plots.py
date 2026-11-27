"""Publication-grade matplotlib visualizations for the NLA replication."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#fafafa",
            "axes.edgecolor": "#d0d5dd",
            "axes.grid": True,
            "grid.color": "#e4e7ec",
            "grid.linestyle": "--",
            "grid.alpha": 0.7,
            "font.family": "sans-serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#e4e7ec",
        }
    )


def generate_all_plots(out_dir: Path) -> list[str]:
    _apply_style()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    sft_path = out_dir / "sft_results.json"
    rl_path = out_dir / "rl_results.json"
    eval_path = out_dir / "eval_results.json"

    # --- Fig 1: Stage 1 SFT Warm-Start vs Shuffled Controls ---
    if sft_path.exists():
        sft = json.loads(sft_path.read_text())
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

        av_r = sft["av_real_history"]
        av_s = sft["av_shuffled_history"]
        ax1.plot([x["step"] for x in av_r], [x["val_loss"] for x in av_r], "-o", color="#2563eb", lw=2.2, ms=4, label="Real Activation (h_l)")
        ax1.plot([x["step"] for x in av_s], [x["val_loss"] for x in av_s], "--s", color="#94a3b8", lw=2.0, ms=4, label="Shuffled Control")
        ax1.set_title("Stage 1A: Activation Verbalizer (AV) SFT")
        ax1.set_xlabel("Training Step")
        ax1.set_ylabel("Validation Cross-Entropy Loss (lower = better)")
        ax1.legend()

        ar_r = [x for x in sft["ar_real_history"] if x["step"] > 0]
        ar_s = [x for x in sft["ar_shuffled_history"] if x["step"] > 0]
        ax2.plot([x["step"] for x in ar_r], [x["fve"] for x in ar_r], "-o", color="#059669", lw=2.2, ms=4, label="Real (Summary → h_l)")
        ax2.plot([x["step"] for x in ar_s], [x["fve"] for x in ar_s], "--s", color="#94a3b8", lw=2.0, ms=4, label="Shuffled Control")
        ax2.axhline(0.0, color="#64748b", ls=":", lw=1.2, label="Mean Baseline (FVE=0)")
        ax2.set_title("Stage 1B: Activation Reconstructor (AR) SFT")
        ax2.set_xlabel("Training Step")
        ax2.set_ylabel("Validation FVE (higher = better)")
        ax2.set_ylim(-0.35, 0.12)
        ax2.legend()

        fig.suptitle("Warm-Start Information Transfer: Real Activations vs. Shuffled Controls", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        p = fig_dir / "fig1_sft_controls.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    # --- Fig 2: Stage 2 Joint GRPO + AR Training Curve (FVE + Cosine + KL) ---
    if rl_path.exists():
        rl = json.loads(rl_path.read_text())
        vh = rl["val_history"]
        th = rl["train_history"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
        steps_v = [x["step"] for x in vh]
        fves_v = [x["fve"] for x in vh]
        cos_v = [x["cosine_sim"] for x in vh]

        ax1.plot(steps_v, fves_v, "-o", color="#7c3aed", lw=2.5, ms=6, label="Validation FVE")
        ax1.plot(steps_v, cos_v, "-^", color="#0ea5e9", lw=2.0, ms=5, label="Cosine Similarity")
        ax1.axhline(fves_v[0], color="#f97316", ls="--", lw=1.5, label=f"SFT Init FVE ({fves_v[0]:.3f})")
        ax1.set_title("Joint GRPO + AR Reconstruction Over Training")
        ax1.set_xlabel("Joint Training Step")
        ax1.set_ylabel("Score")
        ymin = min(0.0, min(fves_v) - 0.05)
        ax1.set_ylim(ymin, 1.0)
        ax1.legend()

        steps_t = [x["step"] for x in th]
        kls = [x["kl"] for x in th]
        lens = [x["avg_tokens"] for x in th]
        l1 = ax2.plot(steps_t, kls, color="#e11d48", lw=1.8, alpha=0.85, label="KL(AV || AV_init)")
        ax2.set_title("Policy Stability: KL Divergence & Rollout Length")
        ax2.set_xlabel("Joint Training Step")
        ax2.set_ylabel("KL Divergence", color="#e11d48")
        ax2_r = ax2.twinx()
        l2 = ax2_r.plot(steps_t, lens, color="#0f766e", lw=1.8, alpha=0.75, ls="--", label="Avg Rollout Tokens")
        ax2_r.set_ylabel("Avg Generated Tokens", color="#0f766e")
        ax2_r.grid(False)
        lines = l1 + l2
        ax2.legend(lines, [ln.get_label() for ln in lines], loc="upper right")

        fig.suptitle("Stage 2: Online Autoencoder Optimization (GRPO for AV + MSE for AR)", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        p = fig_dir / "fig2_rl_fve_curve.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    # --- Fig 3, 4, 5: Evaluations ---
    if eval_path.exists():
        ev = json.loads(eval_path.read_text())

        # Fig 3: SFT vs RL Quantitative Evals
        fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=180)
        labels = ["Round-Trip FVE", "Cosine Sim", "Suffix Pred (10-way)", "User/Domain Recovery"]
        sft_vals = [
            ev["reconstruction"]["sft"]["fve"],
            ev["reconstruction"]["sft"]["cosine_sim"],
            ev["suffix_prediction"]["sft"]["accuracy"],
            ev["user_modeling"]["sft"]["accuracy"],
        ]
        rl_vals = [
            ev["reconstruction"]["rl"]["fve"],
            ev["reconstruction"]["rl"]["cosine_sim"],
            ev["suffix_prediction"]["rl"]["accuracy"],
            ev["user_modeling"]["rl"]["accuracy"],
        ]
        x = np.arange(len(labels))
        w = 0.34
        b1 = ax.bar(x - w / 2, sft_vals, w, label="Stage 1 (SFT Warm-Start)", color="#94a3b8")
        b2 = ax.bar(x + w / 2, rl_vals, w, label="Stage 2 (Joint GRPO + AR)", color="#4f46e5")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h), xytext=(0, 4),
                            textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score / Accuracy")
        ax.set_title("Unsupervised RL Reconstruction Improves Downstream Interpretability")
        ax.legend()
        plt.tight_layout()
        p = fig_dir / "fig3_downstream_evals.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

        # Fig 4: Steganography Transform Test
        steg = ev["steganography"]
        order = ["original", "shuffle_bullets", "paraphrase_light", "french_translation", "truncate_half", "random_mismatch"]
        nice = ["Original", "Shuffle\nBullets", "Light\nParaphrase", "French\nTranslation", "Truncate\nHalf (Lossy)", "Random\nMismatch"]
        fves = [steg[k]["fve"] for k in order]
        colors = ["#2563eb", "#0ea5e9", "#10b981", "#14b8a6", "#f59e0b", "#ef4444"]

        fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=180)
        bars = ax.bar(nice, fves, color=colors, width=0.58)
        for bar, val in zip(bars, fves):
            ax.annotate(f"{val:.3f}", xy=(bar.get_x() + bar.get_width() / 2, max(val, 0)), xytext=(0, 4),
                        textcoords="offset points", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
        ax.axhline(0.0, color="#475569", lw=1.0)
        ax.set_ylabel("AR Reconstruction FVE")
        ax.set_title("Steganography Check: Meaning-Preserving Transforms Retain FVE")
        plt.tight_layout()
        p = fig_dir / "fig4_steganography.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

        # Fig 5: Confabulation + Poetry Causal Steering
        conf = ev["confabulation"]
        steer = ev["poetry_causal_steering"]["sweep"]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
        c_labels = ["Thematic\nAccuracy", "Exact Detail\nAccuracy"]
        c_vals = [conf["thematic_accuracy"], conf["specific_accuracy"]]
        bars = ax1.bar(c_labels, c_vals, color=["#059669", "#f97316"], width=0.45)
        for bar, v in zip(bars, c_vals):
            ax1.annotate(f"{v:.1%}", xy=(bar.get_x() + bar.get_width() / 2, v), xytext=(0, 4),
                         textcoords="offset points", ha="center", va="bottom", fontweight="bold")
        ax1.set_ylim(0, 1.05)
        ax1.set_ylabel("Fraction Supported by Context")
        ax1.set_title("Confabulation Profile: Themes vs. Exact Details")

        alphas = [s["alpha"] for s in steer]
        ax2.plot(alphas, [s["rabbit_rate"] for s in steer], "-o", color="#ef4444", lw=2.3, label='Original rhyme ("rabbit")')
        ax2.plot(alphas, [s["mouse_house_rate"] for s in steer], "-s", color="#2563eb", lw=2.3, label='Edited target ("mouse"/"house"/"cheese")')
        ax2.set_xlabel("Steering Strength α (at newline token, layer 16)")
        ax2.set_ylabel("Completion Rate")
        ax2.set_ylim(-0.05, 1.05)
        ax2.set_title("Causal Steering via AR: Editing NLA Text Shifts Output")
        ax2.legend()

        fig.suptitle("Reliability & Causal Validity of NLA Explanations", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        p = fig_dir / "fig5_confabulation_and_steering.png"
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        saved.append(str(p))

    print(f"[plots] Generated {len(saved)} figures in {fig_dir}")
    return saved
