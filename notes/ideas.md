# Research Ideas & Creative Directions

A living scratchpad for what could make this repository genuinely unique and insightful.

## High-Leverage Ideas to Build Together

1. **Interactive "Interpretability Atlas" (`catalog/atlas.html`)**
   - A visual timeline & dependency graph of interpretability breakthroughs across labs (Anthropic, DeepMind, OpenAI, EleutherAI, academic groups) where clicking any node opens its summary, local paper, interactive explainer, and replication code.
2. **Code-to-Explainer Pipeline**
   - Instead of faking interactive widgets with hardcoded math, run real lightweight PyTorch experiments in `experiments/` (e.g., Toy Models of Superposition, Induction Head phase transition) and export their actual learned weights/activations as JSON straight into `explainers/` so readers manipulate *real trained models* in the browser.
3. **Cross-Lab Synthesis Essays**
   - Once we ingest Google DeepMind (Gemma Scope, JumpReLU SAEs), OpenAI (Sparse Autoencoders, Circuit Sparsity), and EleutherAI, write side-by-side comparisons: *Where do labs agree? Where do their methods diverge? What are the blind spots?*
4. **"Skeptic's Corner" in Every Explainer**
   - Interpretability has real debates (do SAEs beat linear probes? Are attribution graphs faithful or post-hoc? Does steering generalize?). Including a sharp, honest critique section makes this repo stand out from hype summaries.

## Next Labs to Ingest
- [ ] Google DeepMind Interpretability (Gemma Scope, mechanistic interpretability blog & arXiv papers)
- [ ] OpenAI Interpretability (Scaling & Evaluating SAEs, Language Models Can Explain Neurons, etc.)
- [ ] Redwood Research / Apollo Research / EleutherAI
- [ ] Foundational Distill.pub Circuits Thread (2020)
