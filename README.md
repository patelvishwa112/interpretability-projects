# Interpretability Projects

> An open, agent-accelerated living atlas of **mechanistic interpretability** research: primary papers, Distill-grade interactive HTML explainers, reproducible experiments, and original extensions.

## Vision

Most interpretability literature is scattered across lab blogs, HTML monographs, arXiv preprints, and Colab notebooks. This repository brings it under one roof with three goals:

1. **Archive (`papers/`)** — Clean local copies (HTML, Markdown, PDFs, structured metadata) organized by research lab so both humans and AI agents can search, cross-reference, and synthesize across papers effortlessly.
2. **Understand (`explainers/`)** — Self-contained, interactive HTML explainers with diagrams, 2D/3D visualizations, and manipulable toy intuition builders (inspired by Distill.pub and 3Blue1Brown).
3. **Build & Verify (`experiments/`)** — Reproducible code replicating core findings (induction heads, superposition toy models, SAEs, linear probes, steering vectors, attribution graphs) and extending them with new hypotheses.

## Repository Layout

```text
interpretability_projects/
├── AGENTS.md                   # Root Antigravity instructions & project invariants
├── .agents/
│   ├── rules/                  # Persistent research & explainer quality standards
│   └── skills/                 # Reusable agentic workflows (ingest, explain, replicate)
├── papers/                     # Primary literature by organization
│   └── anthropic/              # Anthropic Interpretability + Transformer Circuits
│   # Future: deepmind/, openai/, eleuther/, academic/
├── catalog/
│   ├── index.json              # Machine-readable master registry
│   ├── INDEX.md                # Human-readable table with reading/explainer/code status
│   └── taxonomy.md             # Concept map connecting papers across subfields
├── explainers/                 # Interactive HTML paper explainers & visual essays
├── experiments/                # Reproducible replications, toy models, and extensions
├── notes/                      # Open questions, synthesis notes, and project ideas
└── scripts/                    # Ingestion, catalog generation, and verification tools
```

## Quickstart

```bash
# 1. Sync Python environment (uses uv)
uv sync

# 2. Ingest / refresh Anthropic Interpretability + Transformer Circuits papers
uv run python scripts/ingest_anthropic.py

# 3. Rebuild master catalog (catalog/index.json and catalog/INDEX.md)
uv run python scripts/build_catalog.py
```

## Working with Antigravity

This repository is configured for agent-first research workflows using `.agents/rules/` and `.agents/skills/`:

- **Ingest new lab/papers**: Ask Antigravity to use the `ingest-papers` skill for a new lab (e.g., Google DeepMind, OpenAI, EleutherAI, Redwood Research) or arXiv list.
- **Create an interactive explainer**: Ask Antigravity to use the `create-explainer` skill on any paper in `papers/` to generate a standalone interactive HTML essay in `explainers/`.
- **Replicate or extend a paper**: Ask Antigravity to use the `replicate-experiment` skill to build a clean, tested experiment in `experiments/`.

## Current Coverage

See [catalog/INDEX.md](catalog/INDEX.md) for the live inventory of downloaded papers and [catalog/taxonomy.md](catalog/taxonomy.md) for the conceptual map.
