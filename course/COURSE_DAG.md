# Mechanistic Interpretability Course — Sequential Knowledge DAG

> A zero-to-frontier, paper-by-paper interactive course designed so a complete beginner builds intuition progressively, practices every concept with a small hands-on experiment, and reaches frontier-lab readiness.

## How the Course Orchestration Works

Each module is authored sequentially by a dedicated subagent following a strict **Chain-of-Knowledge Protocol**:

1. **Read Previous Context**: Read the preceding module's HTML explainer so every new lesson starts directly from *the wall the previous paper hit*.
2. **Read Full Paper (Text + Visuals)**: Read `article.md` / `full_paper.md` AND inspect the original diagrams/figures (`source.html` / `paper.pdf`) so visual intuition is preserved, not lost in prose.
3. **Link or Simulate Interactive Demos**: Embed or link live lab demos when available (e.g., Distill Circuits, OpenAI Neuron Viewer, Anthropic feature/attribution explorers, Neuronpedia / Gemma Scope), and build faithful interactive HTML/Canvas/3D widgets where none exist.
4. **Ship a Hands-On Mini-Lab**: Pair every module with a small-scale, laptop-runnable exercise (`experiments/module-XX-<slug>/`) that a learner (or learner + AI agent) can run in under 2 minutes to verify the mechanism in action.
5. **Update the Big Picture**: Close each module with *"How Our Map of the Field Just Changed"* and hand off the exact open question to the next module.

---

## The Sequential Curriculum (Foundation → Frontier)

### Phase 1 — Foundations: Reading Neural Networks Like Circuits
| Module | Paper | Org | Builds On | Core New Concept | Hands-On Mini-Lab |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **01** | *Zoom In: An Introduction to Circuits* (2020) | Distill | None (Start) | Features, circuits, universality hypothesis | Visualize curve/edge detectors in a tiny CNN |
| **02** | *A Mathematical Framework for Transformer Circuits* (2021) | Anthropic | 01 | Residual stream as shared bus, QK/OV circuits | Inspect QK/OV matrices in a 1-layer attention model |
| **03** | *In-Context Learning and Induction Heads* (2022) | Anthropic | 02 | 2-head composition (`[A][B]...[A]→[B]`), phase change | Train a 2-layer attention-only model and watch induction heads snap in |
| **04** | *Interpretability in the Wild: IOI Circuit* (2022) + *Activation Patching Best Practices* (2023) | Redwood / DeepMind | 02, 03 | Causal activation patching, real GPT-2 circuit | Patch attention heads in GPT-2 Small on Indirect Object Identification |
| **05** | *Progress Measures for Grokking* (2023) + *Othello-GPT* (2022) | DeepMind / Harvard | 03, 04 | Emergent algorithms (modular addition) & world models | Train a tiny modular-addition transformer and plot Fourier frequencies |

### Phase 2 — The Polysemanticity Wall & Superposition
| Module | Paper | Org | Builds On | Core New Concept | Hands-On Mini-Lab |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **06** | *Toy Models of Superposition* (2022) | Anthropic | 02, 04 | Packing $N > D$ sparse features into polytopes | Train the 5-feature-in-2D toy model in PyTorch & export live 2D/3D polytope |
| **07** | *Linear Representation Hypothesis* (2023) + *Tuned Lens* (2023) | Academic / Eleuther | 02, 06 | Concepts as linear directions; reading intermediate layers | Decode layer-by-layer token predictions on GPT-2 Small |

### Phase 3 — Dictionary Learning & Sparse Autoencoders (Unmixing Features)
| Module | Paper | Org | Builds On | Core New Concept | Hands-On Mini-Lab |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **08** | *Towards Monosemanticity* (2023) + *SAEs Find Highly Interpretable Features* (2023) | Anthropic / Eleuther | 06 | Overcomplete Sparse Autoencoders (SAEs) recover monosemantic features | Train a tiny SAE on our Module 06 superposition model and recover all 5 features |
| **09** | *Language Models Can Explain Neurons* (2023) + *Auto-Interp Millions of Features* (2024) | OpenAI / Eleuther | 08 | Automated interpretability scoring with LLMs | Write a 30-line auto-interp script scoring top activating tokens |
| **10** | *Mapping the Mind / Scaling Monosemanticity* (2024) + *Golden Gate Claude* (2024) | Anthropic | 08 | Scaling SAEs to frontier Claude; feature steering | Steer a small open model's activations along a discovered feature |
| **11** | *Scaling & Evaluating SAEs (TopK)* (2024) + *Gated & JumpReLU SAEs* (2024) | OpenAI / DeepMind | 08, 10 | Fixing L1 shrinkage & dead latents (TopK, Gated, JumpReLU) | Benchmark ReLU vs TopK vs JumpReLU SAE on toy superposition data |
| **12** | *Gemma Scope* (2024) + *SAEBench* (2025) + *Feature Absorption & Matryoshka SAEs* (2024–25) | DeepMind / Multi-Lab | 11 | Open SAE ecosystems (Neuronpedia), failure modes, hierarchical SAEs | Query real Gemma Scope features via Neuronpedia & test feature splitting |

### Phase 4 — From Static Features to Dynamic Circuits
| Module | Paper | Org | Builds On | Core New Concept | Hands-On Mini-Lab |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **13** | *Sparse Feature Circuits* (2024) + *Transcoders* (2024) | Multi-Lab / Redwood | 04, 08 | Replacing dense MLPs with sparse transcoders for feature-level circuits | Trace a feature circuit through an MLP transcoder |
| **14** | *Tracing the Thoughts of an LLM (Attribution Graphs)* (2025) + *Open-Source Circuit Tracing* (2025) | Anthropic | 10, 13 | Cross-Layer Transcoders (CLTs), planning rhymes, multi-hop reasoning | Explore & ablate nodes in an attribution graph |
| **15** | *Weight-Sparse Transformers Have Interpretable Circuits* (2025) | OpenAI | 14 | Co-designing sparsity into training rather than post-hoc decomposition | Train a tiny L0/top-k weight-sparse MLP and compare circuit readability |

### Phase 5 — Frontier Safety, Auditing, Character & Self-Awareness
| Module | Paper | Org | Builds On | Core New Concept | Hands-On Mini-Lab |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **16** | *Probes Catch Sleeper Agents* (2024) + *DeepMind Negative Results for SAEs* (2025) | Anthropic / DeepMind | 10, 12 | Pragmatic mech interp: when simple linear probes beat SAEs | Pit a linear probe vs. SAE features on a synthetic deceptive-prompt detector |
| **17** | *Crosscoder Model Diffing* (2025) + *Auditing Hidden Objectives* (2025) + *Diff Tool* (2026) | Anthropic | 10, 16 | Comparing base vs. fine-tuned models to uncover hidden behaviors | Diff two small fine-tuned checkpoints on a shared residual direction |
| **18** | *Persona Vectors* (2025) + *The Assistant Axis* (2026) + *Emotion Concepts* (2026) | Anthropic | 10, 17 | Linear geometry of character traits, personas, and functional emotions | Extract a "concise vs verbose" or "sycophancy" persona vector in a small model |
| **19** | *Signs of Introspection* (2025) + *Global Workspace* (2026) + *Natural Language Autoencoders* (2026) | Anthropic | 14, 18 | Verbalizable representations, self-monitoring, translating thoughts to text | Test activation-injection detection & natural-language decoding on a small model |
| **20** | *Open Problems in Mechanistic Interpretability* (2025) | Multi-Lab | All | Unsolved bottlenecks & how to pick your own original research problem | Draft a 1-page research proposal & toy experiment |
