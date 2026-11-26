---
name: replicate-experiment
description: Design and implement a reproducible mechanistic interpretability replication or toy experiment in experiments/<slug>/.
---

# Replicate Experiment Skill

Use this workflow when recreating a paper's core experiment, building a toy model, or testing a new interpretability hypothesis.

## Steps

1. **Ground in the paper**:
   - Read the paper's methodology section in `papers/<org>/<slug>/`.
   - Identify the minimal faithful setup that reproduces the core phenomenon (e.g., 2-layer attention-only transformer for induction heads, synthetic sparse features for superposition, small open-weight model for probes/steering).
2. **Scaffold `experiments/<slug>/`**:
   - `README.md`: Hypothesis, paper reference, exact commands, hardware notes, observed results.
   - `run.py` (or modular `src/`): Clean, seeded Python script with CLI flags (`--fast`, `--seed`, `--out`).
   - `outputs/`: Saved figures (PNG/HTML) and `results.json`.
3. **Run & Verify**:
   - Execute a fast end-to-end verification run with `uv run python experiments/<slug>/run.py --fast`.
   - Record actual observed metrics in `experiments/<slug>/README.md`.
   - Update `experiments/README.md` and `catalog/` via `uv run python scripts/build_catalog.py`.
