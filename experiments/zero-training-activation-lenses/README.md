# Experiment 5: Zero-Training Activation-Decoding Lenses & Cross-Template Confabulation Detection

Investigates Anthropic's **Global Workspace / Template Lens / Patchscopes** paradigm on `Qwen/Qwen4-35B-A3B`'s hybrid `linear_attention` + `full_attention` architecture with **zero training data**.

## Hypothesis
Zero-training Template Lens decoding recovers factual entities, hidden user attributes, safety intent, and implicit multi-hop concepts directly from intermediate residual states (with systematic differences between `linear_attention` and `full_attention` layers), and its primary failure mode (confabulation) can be detected without ground truth using **cross-template semantic consistency** computed with our custom Triton `fused_cosine_similarity` kernel.

## Reproducible Run Command
```bash
uv run python experiments/shared/datasets_builder.py
uv run python experiments/zero-training-activation-lenses/run.py --model Qwen/Qwen4-35B-A3B
```

## Artifacts
- Script: `run.py`
- Custom Kernel: `../shared/triton_kernels.py` (`fused_cosine_similarity`)
- Outputs: `outputs/results.json`
- Interactive HTML Article: `../../explainers/zero-training-activation-lenses/index.html`
