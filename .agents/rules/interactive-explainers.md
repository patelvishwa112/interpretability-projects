---
description: Design and engineering standards for interactive HTML paper explainers
---

# Interactive Explainer Standards

Every explainer in `explainers/<slug>/index.html` should feel like an interactive visual essay (Distill.pub / 3Blue1Brown caliber), not a wall of prose.

## Design Principles

1. **Intuition first, formalism second**: Open with a crisp 30-second visual hook showing *what problem the paper solves* and *the core insight* before diving into equations.
2. **Interactive over static**: Whenever a concept involves geometry (superposition, polytopes, persona vectors), graphs (attribution graphs, circuits), or dynamics (steering strength, SAE sparsity/L0 vs reconstruction), give the reader a slider, toggle, hoverable node, or 3D rotatable canvas to feel the math.
3. **Self-contained & zero-build**: `index.html` must open cleanly via `file://` or a simple static server. Use vanilla HTML/CSS/JS plus lightweight CDN libraries only when genuinely helpful (e.g., Three.js, D3, Plotly, KaTeX, Mermaid), with graceful fallbacks.
4. **Visual craft & typography**:
   - Generous whitespace, clear reading measure (`~70ch` for prose, wider breakout containers for interactive figures).
   - High-contrast, cohesive color palette with semantic color coding (e.g., consistent colors for features, attention heads, MLP neurons, residual stream).
   - Responsive layout and dark/light theme readability.
5. **Grounded in the source paper**: Include a "Source & Further Reading" footer linking to the local paper (`../../papers/...`) and canonical URL, plus a "What's Still Open / Limitations" section.
