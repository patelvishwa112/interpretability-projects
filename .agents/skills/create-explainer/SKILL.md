---
name: create-explainer
description: Create a Distill-grade, self-contained interactive HTML explainer with diagrams, interactive charts, or 3D visualizations for a paper in papers/.
---

# Create Interactive Explainer Skill

Use this workflow when turning a paper (or cluster of papers) into an interactive HTML visual essay in `explainers/<slug>/index.html`.

## Steps

1. **Read the primary source**:
   - Read `papers/<org>/<slug>/article.md` and `full_paper.md` (if present).
   - Extract: core question, key mechanism/math, experimental setup, main findings, surprising edge cases, and limitations.
2. **Design the visual narrative**:
   - Plan 2–4 bespoke interactive figures (e.g., interactive SVG circuit diagram, 3D WebGL/Plotly geometry of superposition or steering vectors, live slider for SAE sparsity vs. reconstruction, clickable attribution graph).
   - Follow `.agents/rules/interactive-explainers.md`.
3. **Implement `explainers/<slug>/index.html`**:
   - Structure: Hero + TL;DR -> Visual Intuition -> Interactive Lab(s) -> Key Findings & Evidence -> Limitations & Open Questions -> References.
   - Keep prose crisp, insightful, and free of fluff.
4. **Register & Verify**:
   - Update `explainers/README.md` and rebuild catalog via `uv run python scripts/build_catalog.py`.
   - Visually inspect the rendered HTML in a browser if possible to verify layout, interactivity, and zero console errors.
