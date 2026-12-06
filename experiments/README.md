# Experiments & Replications

Reproducible mechanistic interpretability code: toy models, SAE training, linear probes, activation steering, and Natural Language Autoencoders.

> Every experiment lives in `experiments/<slug>/` with its own `README.md`, seeded script, and logged outputs.

## Experiments Index

| Experiment | Paper / Topic | Status | Key Result |
| :--- | :--- | :---: | :--- |
| [`natural-language-autoencoders`](natural-language-autoencoders/) | [Anthropic — Natural Language Autoencoders (2026)](../papers/anthropic/natural-language-autoencoders/article.md) | Complete | `Qwen2.5-0.5B` layer-16 NLA: Val FVE `0.043 → 0.180` (4.2×) via GRPO+AR, Suffix Pred `43.8% → 47.5%`, 84–95% FVE retained under paraphrase/shuffle. ([Article](natural-language-autoencoders/article.md)) |
| [`kv-cache-vs-single-vector-monitoring`](kv-cache-vs-single-vector-monitoring/) | 2026 Pragmatic Interp: KV-Cache vs. Single-Vector Agentic Monitoring | Complete | `Qwen/Qwen3.5-27B` (A100-80GB): Both Triton `fused_kv_attention_pool` (`7.57 ms/traj`, `2.25×` on L4) and L35/L51 last-token probes hit `1.000 AUROC` across 6 domains & turn distances `1..5`. ([Interactive HTML](../explainers/kv-cache-vs-single-vector-monitoring/index.html)) |
| [`covert-misalignment-whitebox-monitors`](covert-misalignment-whitebox-monitors/) | 2026 Pragmatic Interp: Covert Misalignment Model Organisms | Complete | `Qwen/Qwen3.5-27B`: Covert LoRA organism (`100%` PROD vuln vs `0%` DEV vuln); Zero-Shot Transfer Linear Probe hits `0.8809 AUROC` at `</think>` with 0 covert labels; Few-Shot (50 ex.) hits `1.000 AUROC`. ([Interactive HTML](../explainers/covert-misalignment-whitebox-monitors/index.html)) |
| [`native-component-surgical-debugging`](native-component-surgical-debugging/) | 2026 Pragmatic Interp: Native Head Localization vs. LoRA | Complete | `Qwen/Qwen3.5-27B`: Localized sycophancy hubs (`L27H23` $d'=7.16$); Triton `fused_head_directional_damp` (`8.32×` A100 / `11.57×` L4) cuts syco `68.3% → 60.0%` (`100%` cap) vs LoRA `0.0%` (`100%` cap). ([Interactive HTML](../explainers/native-component-surgical-debugging/index.html)) |
| [`early-generalization-diagnostics`](early-generalization-diagnostics/) | 2026 Pragmatic Interp: Early-Training Generalization Signatures | Complete | `Qwen/Qwen3.5-27B`: By Step 20, Broad persona run shows `1.66×` larger OOD shift norm (`32.2` vs `19.4`) & `0.805` LoRA top-1 spectral energy (`50%` vs `25%` OOD transfer). ([Interactive HTML](../explainers/early-generalization-diagnostics/index.html)) |
| [`zero-training-activation-lenses`](zero-training-activation-lenses/) | 2026 Pragmatic Interp: Zero-Training Lenses & Confabulation | Complete | `Qwen/Qwen3.5-27B` (64L): Logit Lens phase transition `6.7% → 66.7%` at L54–L59; Template Lens `36.7%` factual / `0%` safety; raw cross-template cosine fails vs noise (`AUROC=0.44`). ([Interactive HTML](../explainers/zero-training-activation-lenses/index.html)) |
| [`02-induction-head-toy`](02-induction-head-toy/) | Induction Heads (2-layer toy) | Toy Lab | Reproducible toy script + outputs |
| [`04-toy-superposition`](04-toy-superposition/) | Toy Models of Superposition | Toy Lab | Reproducible toy script + outputs |
| [`05-toy-sae`](05-toy-sae/) | Toy Sparse Autoencoder | Toy Lab | Reproducible toy script + outputs |
| [`09-probe-vs-sae`](09-probe-vs-sae/) | Linear Probes vs. SAEs | Toy Lab | Reproducible toy script + outputs |
