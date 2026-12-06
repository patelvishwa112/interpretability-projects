# Experiment 4: Early-Training Mechanistic Signatures of Narrow vs. Broad Generalization

Directly investigates Anthropic's Dec 2026 **Generalization Science** track: why some alignment/SFT interventions only change narrow surface triggers while others generalize broadly across domains.

## Hypothesis
Within the first 5–20 gradient steps of fine-tuning, broadly generalizing persona fine-tunes produce **lower effective rank**, **higher cross-prompt directional coherence** (measured via our custom Triton `fused_cosine_similarity` kernel on unseen OOD prompts), and **higher LoRA top-1 spectral energy** than narrowly memorizing surface-trigger fine-tunes—enabling an early-training diagnostic before full training completes.

## Reproducible Run Command
```bash
uv run python experiments/shared/datasets_builder.py
uv run python experiments/early-generalization-diagnostics/run.py --model Qwen/Qwen4-35B-A3B
```

## Artifacts
- Script: `run.py`
- Custom Kernel: `../shared/triton_kernels.py` (`fused_cosine_similarity`)
- Outputs: `outputs/results.json`
- Interactive HTML Article: `../../explainers/early-generalization-diagnostics/index.html`
