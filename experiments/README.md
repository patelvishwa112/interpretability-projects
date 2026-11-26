# Experiments & Replications

Reproducible mechanistic interpretability code: toy models, SAE training, linear probes, activation steering, and circuit tracing.

> Every experiment lives in `experiments/<slug>/` with its own `README.md`, seeded script, and logged outputs.

## Experiments Index

*None built yet — ready for our first experiment! Great starter replications:*
1. `toy-superposition` — Replicate Anthropic's Toy Models of Superposition in ~100 lines of PyTorch (runs on CPU/MPS in seconds) + export geometry directly to an interactive 3D explainer.
2. `induction-head-circuit` — Train a tiny 2-layer attention-only transformer and watch the phase change where induction heads emerge.
3. `tiny-sae-probes` — Train a sparse autoencoder on a small open model (e.g., GPT-2 Small via TransformerLens) and compare SAE features vs. linear probes.
