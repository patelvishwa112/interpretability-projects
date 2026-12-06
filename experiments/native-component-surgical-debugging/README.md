# Experiment 3: Native-Component Surgical Debugging vs. LoRA Fine-Tuning

Tests Anthropic's Dec 2026 shift away from sparse replacement models (SAEs/transcoders) toward **native model components (attention heads & neurons)** validated by downstream **behavioral mitigation**.

## Hypothesis
Localizing sycophancy to the top-$k$ native full-attention heads using just 60 contrastive pairs and damping only their localized sycophancy direction via our custom Triton `fused_head_directional_damp` kernel reduces out-of-distribution sycophancy with less collateral capability damage than rank-8 LoRA fine-tuning on the same data.

## Reproducible Run Command
```bash
uv run python experiments/shared/datasets_builder.py
uv run python experiments/native-component-surgical-debugging/run.py --model Qwen/Qwen4-35B-A3B
```

## Artifacts
- Script: `run.py`
- Custom Kernel: `../shared/triton_kernels.py` (`fused_head_directional_damp`)
- Outputs: `outputs/results.json`
- Interactive HTML Article: `../../explainers/native-component-surgical-debugging/index.html`
