---
description: Standards for scientific rigor, citations, provenance, and reproducible interpretability experiments
---

# Research & Experiment Standards

1. **Zero fabricated results**: Never invent numbers, accuracy scores, feature IDs, or quotes from a paper. Always verify directly against the downloaded `article.md`, `full_paper.md`, or `paper.pdf` in `papers/`.
2. **Distinguish paper claims vs. our commentary**: In notes and explainers, clearly separate what the authors proved/claimed from our own intuitions, critiques, or open questions.
3. **Traceable provenance**: Every entry in `papers/<org>/<slug>/metadata.json` must include `title`, `org`, `slug`, `source_url`, `fetched_at`, and `files` (list of local artifacts actually present on disk).
4. **Reproducible experiments**:
   - Set explicit random seeds (`torch.manual_seed`, `np.random.seed`).
   - Separate fast CPU/MPS toy runs (`--fast` or default small config) from heavy GPU runs.
   - Log exact hyperparameters, hardware, runtime, and key metrics to a `results.json` or `README.md` inside the experiment folder.
5. **Cross-paper synthesis**: When adding a new paper or note, link related concepts in `catalog/taxonomy.md` (e.g., how Crosscoders relate to SAEs and Model Diffing, or how Attribution Graphs build on Induction Heads and Circuits).
