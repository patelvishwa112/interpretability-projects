# Natural Language Autoencoders (NLA) — Reproducible Replication

An end-to-end open-weight replication of Anthropic's [*Natural Language Autoencoders Produce Unsupervised Explanations of LLM Activations*](https://transformer-circuits.pub/2026/nla/index.html) (May 2026), scaled to run on a **single NVIDIA L4 GPU (24 GB)** in ~1 hour.

## Hypothesis

Can a **0.5B-parameter** language model (`Qwen/Qwen2.5-0.5B-Instruct`) learn to translate its own internal layer-16 residual-stream activation vectors ($h_{16} \in \mathbb{R}^{896}$) into readable English explanations—and does **unsupervised joint RL (GRPO) + activation reconstruction (MSE)** improve both reconstruction fidelity (FVE) and downstream interpretability over supervised warm-start alone, without collapsing into steganography?

## Architecture & Setup

| Component | Configuration |
| :--- | :--- |
| **Target Model ($M$, frozen)** | `Qwen/Qwen2.5-0.5B-Instruct` (24 layers, $d_\text{model}=896$) |
| **Target Layer ($l$)** | Layer **16** ($16/24 = 66.7\%$ depth, matching Anthropic's 2/3 rule), unit $L_2$-normalized |
| **Injection Scale ($\alpha$)** | **22.64** (empirical 75th percentile of raw layer-16 norms; mean = 21.80) |
| **Activation Verbalizer ($\text{AV}_\phi$)** | Full copy of `Qwen2.5-0.5B-Instruct`; replaces `<concept>A</concept>` layer-0 embedding with $\alpha \cdot h_{16}$ |
| **Activation Reconstructor ($\text{AR}_\theta$)** | `Qwen2.5-0.5B-Instruct` truncated to first **16 layers** + LayerNorm + learned affine head (`896 → 896`) |
| **Source Corpus** | [`HuggingFaceFW/fineweb-edu`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) (`sample-10BT`), 22,500 distinct documents |
| **Warm-Start Teacher** | `deepseek-flash` (DeepSeek-V4.1-Flash, 160 async concurrency, 12,500/12,500 valid summaries in 124s) |
| **Splits (zero doc overlap)** | `sft_av`: 6,000 · `sft_ar`: 6,000 · `val`: 500 · `rl_pool`: 10,000 (unlabeled) |
| **Stage 1 (SFT Warm-Start)** | AV: 2 epochs (750 steps, lr `5e-5`) + 120-step shuffled control; AR: 3 epochs (1,125 steps, lr `1e-4`) + 120-step shuffled control |
| **Stage 2 (Joint Online RL)** | 250 steps GRPO ($B=8$, $G=4$, $T=1.0$, $\beta_\text{KL}=0.04$, lr `1e-5`) + parallel AR MSE regression (lr `3e-5`) |
| **Hardware & Seed** | 1× NVIDIA L4 (24 GB, BF16) via Colab CLI · `seed=42` |

## Observed Results

| Metric | Chance / Baseline | Stage 1 (SFT Warm-Start) | Stage 2 (Joint GRPO + AR) | Delta |
| :--- | :---: | :---: | :---: | :---: |
| **Round-Trip Val FVE** | `0.000` (mean vec) | `0.043` | **`0.180`** | **+0.137 (4.2×)** |
| **Round-Trip Cosine Similarity** | `0.508` (random pair) | `0.654` | **`0.707`** | **+0.053** |
| **Suffix Prediction (10-way MC, $n=80$)** | `10.0%` | `43.8%` (35/80) | **`47.5%` (38/80)** | **+3.7 pp** |
| **User / Domain Recovery ($n=20$)** | — | `35.0%` (7/20) | **`40.0%` (8/20)** | **+5.0 pp** |
| **Steganography: Shuffle Bullets FVE** | `0.164` (orig) | — | **`0.155`** ($\Delta = -0.009$) | **94.6% retained** |
| **Steganography: Light Paraphrase FVE** | `0.164` (orig) | — | **`0.137`** ($\Delta = -0.027$) | **83.8% retained** |
| **Steganography: Random Mismatch FVE** | `0.164` (orig) | — | **`-0.296`** ($\Delta = -0.460$) | **Destroyed** |
| **Confabulation: Recurrence (5 tokens)** | — | — | Supported `4.29` vs. Unsupported `4.20` | Replicates trend |
| **Confabulation: AR $\Delta\text{MSE}$ Ablation** | — | — | Supported `+0.0278` vs. Unsupported `+0.0254` | Replicates trend |

### Key Figures

- [fig0_nla_architecture.png](outputs/figures/fig0_nla_architecture.png) — End-to-end Transformer-style architecture & data flow (FineWeb-Edu → DeepSeek-V4.1-Flash → Frozen Target $M$ → AV → AR → GRPO + MSE loop).
- [fig1_sft_controls.png](outputs/figures/fig1_sft_controls.png) — Stage 1 SFT warm-start vs. shuffled controls (AV cross-entropy & AR FVE).
- [fig2_rl_fve_curve.png](outputs/figures/fig2_rl_fve_curve.png) — Stage 2 joint GRPO + AR FVE, cosine similarity, KL divergence, and rollout length.
- [fig3_downstream_evals.png](outputs/figures/fig3_downstream_evals.png) — SFT vs. RL across reconstruction and downstream interpretability benchmarks.
- [fig4_steganography.png](outputs/figures/fig4_steganography.png) — Steganography check across meaning-preserving and lossy transforms.
- [fig5_confabulation_and_steering.png](outputs/figures/fig5_confabulation_and_steering.png) — Confabulation specificity profile and poetry causal steering sweep (showing that a 0.5B model does not yet rhyme-plan ahead of time).

## Reproducing the Experiment

```bash
# Quick local smoke test (32 examples, 6 RL steps)
uv run --with datasets --with transformers --with torch --with matplotlib \
  python experiments/natural-language-autoencoders/run.py --stage all --fast

# Full 22,500-document run (set DEEPSEEK_API_KEY for fast API summaries, or use local teacher)
python experiments/natural-language-autoencoders/run.py --stage text_data --concurrency 160
python experiments/natural-language-autoencoders/run.py --stage extract_acts
python experiments/natural-language-autoencoders/run.py --stage sft
python experiments/natural-language-autoencoders/run.py --stage rl
python experiments/natural-language-autoencoders/run.py --stage eval
python experiments/natural-language-autoencoders/run.py --stage plots
```

## Write-Up & Artifacts

- **Full Article:** [article.md](article.md)
- **Raw Metrics:** [outputs/results.json](outputs/results.json), [outputs/sft_results.json](outputs/sft_results.json), [outputs/rl_results.json](outputs/rl_results.json), [outputs/eval_results.json](outputs/eval_results.json)
- **Hugging Face Model:** `patelvishwa112/qwen2.5-0.5b-nla`
- **Hugging Face Dataset:** `patelvishwa112/fineweb-edu-nla-summaries`
