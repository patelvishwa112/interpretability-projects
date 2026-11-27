# Experiments & Replications

Reproducible mechanistic interpretability code: toy models, SAE training, linear probes, activation steering, and Natural Language Autoencoders.

> Every experiment lives in `experiments/<slug>/` with its own `README.md`, seeded script, and logged outputs.

## Experiments Index

| Experiment | Paper / Topic | Status | Key Result |
| :--- | :--- | :---: | :--- |
| [`natural-language-autoencoders`](natural-language-autoencoders/) | [Anthropic — Natural Language Autoencoders (2026)](../papers/anthropic/natural-language-autoencoders/article.md) | Complete | `Qwen2.5-0.5B` layer-16 NLA: Val FVE `0.043 → 0.180` (4.2×) via GRPO+AR, Suffix Pred `43.8% → 47.5%`, 84–95% FVE retained under paraphrase/shuffle. ([Article](natural-language-autoencoders/article.md)) |
| [`02-induction-head-toy`](02-induction-head-toy/) | Induction Heads (2-layer toy) | Toy Lab | Reproducible toy script + outputs |
| [`04-toy-superposition`](04-toy-superposition/) | Toy Models of Superposition | Toy Lab | Reproducible toy script + outputs |
| [`05-toy-sae`](05-toy-sae/) | Toy Sparse Autoencoder | Toy Lab | Reproducible toy script + outputs |
| [`09-probe-vs-sae`](09-probe-vs-sae/) | Linear Probes vs. SAEs | Toy Lab | Reproducible toy script + outputs |
