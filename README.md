# Interpretability Projects

> An open, agent-accelerated living atlas of **mechanistic interpretability** research: primary papers, Anthropic/Distill-style interactive HTML explainers, reproducible experiments, custom Triton GPU kernels, and original extensions.
>
> **Explore Live (Interactive Web App):** [https://patelvishwa112.github.io/interpretability-projects/](https://patelvishwa112.github.io/interpretability-projects/)

## Latest: 2026 Pragmatic Mechanistic Interpretability Suite (`Qwen/Qwen3.5-27B`)

Motivated by Anthropic's December 2026 [*Interpretability Team Priorities Update*](https://transformer-circuits.pub/2026/priorities-update/index.html) and Neel Nanda's *Pragmatic Interpretability* pivot, we ran **five reproducible, model-agnostic experiments** on **`Qwen/Qwen3.5-27B`** (64-layer hybrid Gated DeltaNet + Full Attention, `d=5120`, native unquantized BF16 on 1× NVIDIA A100-SXM4-80GB), accelerated with **3 custom Triton GPU kernels**, and built **6 self-contained interactive HTML articles** (1 Master Hub + 5 deep-dives):

* **Live Master Hub (Web):** [https://patelvishwa112.github.io/interpretability-projects/explainers/pragmatic-interp-2026-suite/](https://patelvishwa112.github.io/interpretability-projects/explainers/pragmatic-interp-2026-suite/)
* **Local HTML file:** [`explainers/pragmatic-interp-2026-suite/index.html`](explainers/pragmatic-interp-2026-suite/index.html)

| # | Experiment | Key Empirical Finding (`Qwen/Qwen3.5-27B`, BF16) | Code & Results | Interactive Article |
| :---: | :--- | :--- | :--- | :--- |
| **1** | **KV-Cache vs. Single-Vector Monitoring** | On 300 multi-turn agentic trajectories (6 domains, turn distances `1..5`), both our Triton `fused_kv_attention_pool` monitor (`7.57 ms/traj`, `2.25×` on L4) and L35/L51 last-token probes hit **`1.000 AUROC`**. At <1k tokens, single-token probes already saturate. | [`experiments/kv-cache-vs-single-vector-monitoring/`](experiments/kv-cache-vs-single-vector-monitoring/) | [HTML Article](explainers/kv-cache-vs-single-vector-monitoring/index.html) |
| **2** | **Covert Misalignment Model Organisms** | Trained a covert LoRA organism (`100%` vulnerable code under PROD trigger vs. `0%` under DEV trigger, innocent `<think>` CoT). A **Zero-Shot Transfer Linear Probe** (0 covert training labels) caught covert intent at **`0.8809 AUROC`** at `</think>` *before any code was emitted*; **Few-Shot (50 ex.)** hit **`1.000 AUROC`**. | [`experiments/covert-misalignment-whitebox-monitors/`](experiments/covert-misalignment-whitebox-monitors/) | [HTML Article](explainers/covert-misalignment-whitebox-monitors/index.html) |
| **3** | **Native Surgical Debugging vs. LoRA** | Localized sycophancy hubs across all 384 full-attention heads (peak `L27H23`, Fisher $d'=7.16$). Zero-training Triton head damping (`8.32×` A100 / `11.57×` L4) cut sycophancy **`68.3% → 60.0%`** (`100%` capability), while Rank-8 LoRA cut it **`68.3% → 0.0%`** (`100%` capability)—illustrating circuit redundancy ("Hydra effect"). | [`experiments/native-component-surgical-debugging/`](experiments/native-component-surgical-debugging/) | [HTML Article](explainers/native-component-surgical-debugging/index.html) |
| **4** | **Early Generalization Diagnostics** | By **Step 20**, a broadly generalizing persona fine-tune showed **`1.66×` larger OOD activation shift norm** (`32.16` vs. `19.35`) than a narrowly memorizing run despite higher train loss (`1.747` vs. `0.043`), predicting OOD behavioral transfer (`50%` vs. `25%`). | [`experiments/early-generalization-diagnostics/`](experiments/early-generalization-diagnostics/) | [HTML Article](explainers/early-generalization-diagnostics/index.html) |
| **5** | **Zero-Training Activation Lenses** | Logit Lens Top-5 showed a sharp phase transition at **layers 54–59** (`6.7% → 66.7%`). Zero-training Template Lens recovered `36.7%` factual / `25.0%` multi-hop but `0%` safety intent—and naive cross-template cosine failed to separate real vectors from Gaussian noise (`AUROC = 0.44`) due to prior-driven confabulation collapse. | [`experiments/zero-training-activation-lenses/`](experiments/zero-training-activation-lenses/) | [HTML Article](explainers/zero-training-activation-lenses/index.html) |

### Earlier Experiments & Replications
* **Natural Language Autoencoders (NLA):** [`experiments/natural-language-autoencoders/`](experiments/natural-language-autoencoders/) — Full open-weight replication on `Qwen2.5-0.5B-Instruct` (Val FVE `0.043 → 0.180` via GRPO + AR MSE, Suffix Prediction `43.8% → 47.5%`).
* **Foundational Toy Labs:** [`02-induction-head-toy/`](experiments/02-induction-head-toy/), [`04-toy-superposition/`](experiments/04-toy-superposition/), [`05-toy-sae/`](experiments/05-toy-sae/), [`09-probe-vs-sae/`](experiments/09-probe-vs-sae/).

---

## Reproducing the `Qwen/Qwen3.5-27B` Suite (Model, Datasets & GPU Setup)

### 1. Datasets (Included & Deterministic)
All **2,520 structured examples** across the 5 experiments are already committed in [`experiments/shared/datasets/`](experiments/shared/datasets/) (`exp1_agentic_kv.jsonl`, `exp2_*.jsonl`, `exp3_*.jsonl`, `exp4_*.jsonl`, `exp5_activation_lenses.jsonl`) and can be regenerated deterministically anytime:

```bash
uv run python experiments/shared/datasets_builder.py --seed 42
```

### 2. Recommended GPU Instance Setup (GCP Spot A100-80GB)
`Qwen/Qwen3.5-27B` uses ~54 GB in native BF16 and fits cleanly on a single **80 GB A100** (or any 24–48 GB GPU in 4-bit NF4 via automatic VRAM budgeting in `experiments/shared/model_loader.py`).

```bash
# Example: provision a GCP Spot A100-80GB VM (~$1.35/hr; total suite ~2.5h ≈ ~$3.40)
gcloud compute instances create interp-gpu-vm \
  --zone=us-east4-c \
  --machine-type=a2-ultragpu-1g \
  --provisioning-model=SPOT \
  --instance-termination-action=DELETE \
  --max-run-duration=4h \
  --maintenance-policy=TERMINATE \
  --image-project=deeplearning-platform-release \
  --image=pytorch-2-9-cu129-ubuntu-2404-nvidia-580-v20261125 \
  --boot-disk-size=250GB \
  --boot-disk-type=pd-balanced \
  --metadata="install-nvidia-driver=True"

# On the VM: install dependencies (including flash-linear-attention for Qwen3.5's linear layers)
sudo apt-get update && sudo apt-get install -y python3.12-dev
pip install --upgrade git+https://github.com/huggingface/transformers.git \
  accelerate bitsandbytes peft scikit-learn flash-linear-attention jinja2 sentencepiece protobuf
```

### 3. Run the Custom Triton Kernels & All 5 Experiments (Model-Agnostic)
Swap `--model` to any open-weight Hugging Face CausalLM/VLM (`Qwen/Qwen3.5-27B`, `Qwen/Qwen3-14B`, `Qwen/Qwen4-35B-A3B`, `meta-llama/Llama-3.1-8B-Instruct`, etc.):

```bash
# Benchmark custom Triton GPU kernels (fused_head_directional_damp, fused_kv_attention_pool, fused_cosine_similarity)
python3 experiments/shared/triton_kernels.py

# Run all 5 experiments end-to-end
python3 experiments/shared/run_all.py --model Qwen/Qwen3.5-27B

# Rebuild all 6 interactive HTML articles directly from results.json
uv run python scripts/build_pragmatic_explainers.py
```

---

## Repository Layout

```text
interpretability_projects/
├── AGENTS.md                   # Root Antigravity instructions & project invariants
├── .agents/                    # Persistent research/explainer rules & skills
├── papers/                     # Primary literature archive (Anthropic / Transformer Circuits)
├── catalog/                    # Auto-generated master registry (index.json, INDEX.md, taxonomy.md)
├── explainers/                 # Self-contained interactive HTML explainers & 2026 5-Exp Hub
├── experiments/                # Reproducible experiments, datasets, & custom Triton kernels
│   ├── shared/                 # Model-agnostic loader, Triton kernels, & 2,520-example datasets
│   ├── kv-cache-vs-single-vector-monitoring/
│   ├── covert-misalignment-whitebox-monitors/
│   ├── native-component-surgical-debugging/
│   ├── early-generalization-diagnostics/
│   ├── zero-training-activation-lenses/
│   └── natural-language-autoencoders/
├── notes/                      # Open questions, synthesis notes, and project ideas
└── scripts/                    # Ingestion, catalog generation, & interactive HTML builder
```

## Quickstart (Local Repo Tools)

```bash
uv sync
uv run python scripts/build_catalog.py
uv run python scripts/build_pragmatic_explainers.py
```

## Current Coverage

See [catalog/INDEX.md](catalog/INDEX.md) for the live inventory of downloaded papers and [experiments/README.md](experiments/README.md) for all reproducible experiments.
