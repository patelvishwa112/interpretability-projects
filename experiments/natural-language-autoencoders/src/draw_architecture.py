"""High-definition Transformer-style architecture & data-flow diagram for Natural Language Autoencoders (NLA).

Generates `fig0_nla_architecture.png` at 300 DPI with crisp rounded blocks, color-coded stages,
exact tensor dimensions, Stage 1 warm-start data generation, and Stage 2 joint GRPO + MSE loop.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def _box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fc: str = "#ffffff",
    ec: str = "#334155",
    lw: float = 1.6,
    title_color: str = "#0f172a",
    sub_color: str = "#334155",
    title_size: float = 9.6,
    sub_size: float = 8.1,
    radius: float = 0.011,
    zorder: int = 3,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={radius}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=zorder,
    )
    ax.add_patch(patch)
    cx = x + w / 2.0
    if subtitle:
        ax.text(
            cx,
            y + h * 0.66,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            zorder=zorder + 1,
        )
        ax.text(
            cx,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=sub_color,
            linespacing=1.22,
            zorder=zorder + 1,
        )
    else:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color,
            linespacing=1.22,
            zorder=zorder + 1,
        )
    return patch


def _panel(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    fc: str,
    ec: str,
    label_color: str,
    lw: float = 1.5,
    ls: str = "-",
    label_size: float = 9.5,
):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.005,rounding_size=0.015",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=1,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.011,
        y + h - 0.013,
        label,
        ha="left",
        va="top",
        fontsize=label_size,
        fontweight="bold",
        color=label_color,
        zorder=2,
    )


def _arrow(
    ax,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = "#334155",
    lw: float = 1.7,
    ls: str = "-",
    rad: float = 0.0,
    zorder: int = 4,
):
    arr = FancyArrowPatch(
        p1,
        p2,
        arrowstyle="-|>,head_length=6.5,head_width=4.0",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def draw_nla_architecture(out_path: Path) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(18.5, 11.8), dpi=300)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.015, 1.0)
    ax.axis("off")

    # =========================================================================
    # HEADER
    # =========================================================================
    ax.text(
        0.50,
        0.975,
        "Natural Language Autoencoder (NLA) — End-to-End Architecture & Data Flow",
        ha="center",
        va="center",
        fontsize=16.5,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.50,
        0.948,
        "Replication of Anthropic (2026) on Qwen2.5-0.5B-Instruct (24 layers, d=896)  ·  FineWeb-Edu (22.5k docs) + DeepSeek-V4.1-Flash Warm-Start + Joint GRPO / MSE",
        ha="center",
        va="center",
        fontsize=10.0,
        color="#475569",
    )

    # =========================================================================
    # TOP BAND: DATA & STAGE 1 WARM-START SUMMARY GENERATION
    # =========================================================================
    _panel(
        ax,
        0.025,
        0.790,
        0.950,
        0.138,
        "STAGE 0 & STAGE 1 DATA PIPELINE — Corpus Streaming, Teacher Summary Generation & Disjoint Splits",
        fc="#f8fafc",
        ec="#94a3b8",
        label_color="#1e293b",
    )

    _box(
        ax, 0.040, 0.806, 0.165, 0.084,
        "HuggingFace FineWeb-Edu",
        "sample-10BT (streaming)\n22,500 distinct documents",
        fc="#eff6ff", ec="#3b82f6", title_color="#1d4ed8",
    )
    _box(
        ax, 0.236, 0.806, 0.165, 0.084,
        "Random Prefix Truncation",
        "Cut at 48–192 tokens\nHold out 32-tok true suffix",
        fc="#ffffff", ec="#64748b",
    )
    _box(
        ax, 0.436, 0.806, 0.215, 0.084,
        "Teacher LLM: DeepSeek-V4.1-Flash",
        "System + User NLA prompt (160 conc.)\n12,500 3-bullet summaries (124s, ~$2.20)",
        fc="#fef3c7", ec="#d97706", title_color="#92400e",
    )
    _box(
        ax, 0.682, 0.806, 0.278, 0.084,
        "Zero-Overlap Document Splits (seed=42)",
        "AV SFT: 6,000  |  AR SFT: 6,000  |  Val: 500\nUnlabeled RL Pool: 10,000 (no summaries)",
        fc="#ecfdf5", ec="#10b981", title_color="#065f46",
    )

    _arrow(ax, (0.209, 0.848), (0.232, 0.848))
    _arrow(ax, (0.405, 0.848), (0.432, 0.848))
    _arrow(ax, (0.655, 0.848), (0.678, 0.848))
    ax.text(0.418, 0.863, "12.5k", ha="center", va="bottom", fontsize=7.8, color="#64748b")

    # =========================================================================
    # MIDDLE BAND: THREE TRANSFORMER TOWERS (TARGET -> AV -> AR)
    # =========================================================================
    # Panels span y = 0.228 to 0.750 (top header sits at y = 0.737; boxes stay <= 0.708!)

    # --- COLUMN 1: FROZEN TARGET MODEL M ---
    _panel(
        ax,
        0.025,
        0.228,
        0.228,
        0.522,
        "1. TARGET MODEL M  (FROZEN)",
        fc="#f1f5f9",
        ec="#64748b",
        label_color="#334155",
        label_size=9.2,
    )

    _box(
        ax, 0.044, 0.246, 0.190, 0.064,
        "Input Prefix Tokens",
        '"...It is a free radical"',
        fc="#ffffff", ec="#64748b",
    )
    _box(
        ax, 0.044, 0.336, 0.190, 0.058,
        "Token Embeddings",
        "Qwen2.5-0.5B-Instruct (d=896)",
        fc="#e2e8f0", ec="#64748b",
    )
    _box(
        ax, 0.044, 0.422, 0.190, 0.114,
        "Transformer Stack (Layers 1–16)",
        "Masked Self-Attention + SwiGLU MLP\nRMSNorm + Residual Stream\n(2/3 depth of 24-layer model)",
        fc="#dbeafe", ec="#2563eb", title_color="#1e40af",
    )
    _box(
        ax, 0.044, 0.562, 0.190, 0.052,
        "Layers 17–24 (Bypassed)",
        "Frozen — tapped at layer 16",
        fc="#f8fafc", ec="#cbd5e1", title_color="#94a3b8", sub_color="#94a3b8", lw=1.2,
    )
    _box(
        ax, 0.044, 0.640, 0.190, 0.060,
        "Extract & Unit-Normalize",
        "Last token → h₁₆ ∈ ℝ⁸⁹⁶ (||h₁₆||=1)",
        fc="#bfdbfe", ec="#1d4ed8", title_color="#1e3a8a",
    )

    _arrow(ax, (0.139, 0.314), (0.139, 0.332))
    _arrow(ax, (0.139, 0.398), (0.139, 0.418))
    _arrow(ax, (0.139, 0.540), (0.139, 0.558), color="#cbd5e1", ls="--")
    _arrow(ax, (0.238, 0.479), (0.238, 0.670), color="#1d4ed8", lw=2.0, rad=-0.20)

    # --- COLUMN 2: ACTIVATION VERBALIZER (AV_phi) ---
    _panel(
        ax,
        0.295,
        0.228,
        0.312,
        0.522,
        "2. ACTIVATION VERBALIZER  AV_φ  (ENCODER → TEXT)",
        fc="#faf5ff",
        ec="#7c3aed",
        label_color="#5b21b6",
        label_size=9.1,
    )

    _box(
        ax, 0.315, 0.246, 0.272, 0.078,
        "Layer-0 Activation Injection (Zero Target Text)",
        "Prompt: ...<concept> [A] </concept> <explanation>\nOverwrite embed('A') ← α · h₁₆   (α = 22.64 = q75 norm)",
        fc="#ede9fe", ec="#7c3aed", title_color="#4c1d95",
    )
    _box(
        ax, 0.315, 0.354, 0.272, 0.132,
        "Full 24-Layer Transformer Stack (AV_φ)",
        "Initialized from Qwen2.5-0.5B-Instruct\nStage 1: SFT on 6k (h₁₆ → Teacher Summary)\nStage 2: Online GRPO RL (T=1.0, G=4 rollouts)",
        fc="#ddd6fe", ec="#6d28d9", title_color="#4c1d95",
    )
    _box(
        ax, 0.315, 0.516, 0.272, 0.064,
        "LM Head & Autoregressive Sampling",
        "Sample G=4 candidate explanations z (max 110 tok)",
        fc="#f5f3ff", ec="#7c3aed", title_color="#5b21b6",
    )
    _box(
        ax, 0.315, 0.608, 0.272, 0.094,
        "Natural Language Bottleneck  z",
        '"**Medical Definition Context**: clinical/health\narticle... oxidative stress... oxygen radical..."\n(Discrete English tokens — non-differentiable!)',
        fc="#fef9c3", ec="#ca8a04", title_color="#854d0e", sub_color="#713f12", lw=2.0,
    )

    _arrow(ax, (0.451, 0.328), (0.451, 0.350), color="#6d28d9")
    _arrow(ax, (0.451, 0.490), (0.451, 0.512), color="#6d28d9")
    _arrow(ax, (0.451, 0.584), (0.451, 0.604), color="#ca8a04", lw=2.0)

    # Connect h_16 (Target) -> Layer-0 Injection (AV)
    _arrow(ax, (0.238, 0.670), (0.311, 0.285), color="#1d4ed8", lw=2.0, rad=0.14)
    ax.text(
        0.274, 0.495, "× α = 22.64\n(unit → scaled)",
        ha="center", va="center", fontsize=8.0, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.22", fc="#eff6ff", ec="#93c5fd", lw=1.0),
        zorder=5,
    )

    # --- COLUMN 3: ACTIVATION RECONSTRUCTOR (AR_theta) ---
    _panel(
        ax,
        0.648,
        0.228,
        0.327,
        0.522,
        "3. ACTIVATION RECONSTRUCTOR  AR_θ  (DECODER → VEC)",
        fc="#ecfdf5",
        ec="#059669",
        label_color="#065f46",
        label_size=9.0,
    )

    _box(
        ax, 0.670, 0.614, 0.283, 0.088,
        "AR Text Wrapper & Tokenization",
        '"Summary of the following text:\n<text>{z}</text> <summary>"\n(Reads ONLY English z — never sees h₁₆)',
        fc="#ffffff", ec="#059669", title_color="#065f46",
    )
    _box(
        ax, 0.670, 0.456, 0.283, 0.128,
        "Truncated 16-Layer Backbone (AR_θ)",
        "Qwen2.5-0.5B truncated to first l=16 layers\nStage 1: SFT on 6k (Teacher Summary → h₁₆)\nStage 2: Online MSE regression on (z → h₁₆)",
        fc="#d1fae5", ec="#059669", title_color="#064e3b",
    )
    _box(
        ax, 0.670, 0.348, 0.283, 0.078,
        "Final-Token Readout + Affine Head",
        "Last token ('>') hidden state\nLayerNorm → nn.Linear(896 → 896)",
        fc="#a7f3d0", ec="#047857", title_color="#064e3b",
    )
    _box(
        ax, 0.670, 0.246, 0.283, 0.074,
        "Reconstructed Vector  ĥ₁₆ ∈ ℝ⁸⁹⁶",
        "Validation FVE: 0.043 (SFT) → 0.180 (RL)\nCosine Sim: 0.654 → 0.707",
        fc="#6ee7b7", ec="#047857", title_color="#064e3b", lw=2.0,
    )

    _arrow(ax, (0.811, 0.610), (0.811, 0.588), color="#059669")
    _arrow(ax, (0.811, 0.452), (0.811, 0.430), color="#059669")
    _arrow(ax, (0.811, 0.344), (0.811, 0.324), color="#059669", lw=2.0)

    # Connect Natural Language Bottleneck z (AV) -> AR Text Wrapper
    _arrow(ax, (0.591, 0.656), (0.666, 0.656), color="#ca8a04", lw=2.3)
    ax.text(
        0.628, 0.676, "English z", ha="center", va="bottom",
        fontsize=8.3, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.16", fc="#ffffff", ec="#fde68a", lw=0.8),
        zorder=6,
    )

    # Stage 1 arrows from Top Pipeline down to AV & AR
    _arrow(ax, (0.451, 0.786), (0.451, 0.754), color="#d97706", lw=1.7, ls="--")
    ax.text(
        0.535, 0.770, "Stage 1 SFT summaries", ha="center", va="center",
        fontsize=7.8, fontweight="bold", color="#92400e",
        bbox=dict(boxstyle="round,pad=0.16", fc="#fffbeb", ec="#fcd34d", lw=0.8),
        zorder=5,
    )
    _arrow(ax, (0.811, 0.786), (0.811, 0.754), color="#10b981", lw=1.7, ls="--")
    ax.text(
        0.892, 0.770, "Disjoint 6k AR SFT", ha="center", va="center",
        fontsize=7.8, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.16", fc="#ecfdf5", ec="#6ee7b7", lw=0.8),
        zorder=5,
    )

    # =========================================================================
    # BOTTOM BAND: STAGE 2 UNCOUPLED JOINT OPTIMIZATION (MSE + GRPO + KL)
    # =========================================================================
    _panel(
        ax,
        0.025,
        0.032,
        0.950,
        0.155,
        "STAGE 2 JOINT OPTIMIZATION LOOP (250 steps × B=8 activations × G=4 rollouts = 8,000 online episodes on 1× L4 GPU)",
        fc="#fff1f2",
        ec="#e11d48",
        label_color="#9f1239",
        label_size=9.4,
    )

    _box(
        ax, 0.044, 0.048, 0.232, 0.100,
        "Frozen Reference Policy (AV_sft)",
        "Frozen copy of Stage-1 SFT AV\nComputes KL(AV_φ || AV_sft) per token\nKeeps English fluent (β = 0.04)",
        fc="#f8fafc", ec="#64748b", title_color="#334155",
    )
    _box(
        ax, 0.312, 0.048, 0.318, 0.100,
        "AV Update — Online GRPO (RL, No Grad Through z)",
        "Reward:  r_g = −||h₁₆ − ĥ₁₆||₂² − 0.08·𝟙[hit 110-tok cap]\nGroup Advantage:  A_g = (r_g − μ) / σ   (within G=4)\nLoss:  −E[A_g · log π_φ(z)] + β · KL(AV_φ || AV_sft)",
        fc="#f3e8ff", ec="#7c3aed", title_color="#5b21b6",
    )
    _box(
        ax, 0.666, 0.048, 0.292, 0.100,
        "AR Update — Supervised MSE Regression",
        "Squared L₂ Loss:  L_AR = E[ ||h₁₆ − AR_θ(z)||₂² ]\nBackprops directly into AR_θ (16 layers + head)\nDoes NOT backprop into AV_φ (uncoupled step)",
        fc="#dcfce7", ec="#059669", title_color="#065f46",
    )

    # Arrows connecting bottom optimization loop
    _arrow(ax, (0.280, 0.098), (0.308, 0.098), color="#64748b", lw=1.8)
    _arrow(ax, (0.811, 0.242), (0.811, 0.152), color="#059669", lw=2.0)
    _arrow(ax, (0.662, 0.098), (0.634, 0.098), color="#e11d48", lw=2.0, ls="--")

    # GRPO update -> AV_phi (dashed RL arrow up)
    _arrow(ax, (0.471, 0.152), (0.471, 0.224), color="#7c3aed", lw=2.2, ls="--")
    ax.text(
        0.545, 0.207, "RL Policy Update (φ)", ha="center", va="center",
        fontsize=8.1, fontweight="bold", color="#6d28d9",
        bbox=dict(boxstyle="round,pad=0.16", fc="#ffffff", ec="#ddd6fe", lw=0.8),
        zorder=6,
    )
    # AR gradient update -> AR_theta (solid arrow up on right)
    _arrow(ax, (0.912, 0.152), (0.912, 0.224), color="#059669", lw=2.2)
    ax.text(
        0.912, 0.207, "MSE Grad (θ)", ha="center", va="center",
        fontsize=8.1, fontweight="bold", color="#065f46",
        bbox=dict(boxstyle="round,pad=0.16", fc="#ffffff", ec="#a7f3d0", lw=0.8),
        zorder=6,
    )

    # Target vector h_16 routed cleanly along left margin and bottom rail
    ax.plot([0.012, 0.012], [0.670, 0.008], color="#1d4ed8", lw=1.9, ls=":", zorder=4)
    ax.plot([0.012, 0.040], [0.670, 0.670], color="#1d4ed8", lw=1.9, ls=":", zorder=4)
    ax.plot([0.012, 0.811], [0.008, 0.008], color="#1d4ed8", lw=1.9, ls=":", zorder=4)
    _arrow(ax, (0.811, 0.008), (0.811, 0.044), color="#1d4ed8", lw=1.9, ls=":")
    ax.text(
        0.415, 0.008, "Target vector h₁₆ (ground truth for squared L₂ reconstruction error ||h₁₆ − ĥ₁₆||₂²)",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#1d4ed8",
        bbox=dict(boxstyle="round,pad=0.18", fc="#ffffff", ec="#bfdbfe", lw=0.9),
        zorder=6,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"[arch] Saved high-def architecture diagram to {out_path}")
    return out_path


if __name__ == "__main__":
    p = Path(__file__).resolve().parents[1] / "outputs" / "figures" / "fig0_nla_architecture.png"
    draw_nla_architecture(p)
