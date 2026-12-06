# Experiment 1: KV-Cache vs. Single-Vector Monitoring in Multi-Turn Agentic Trajectories

Tests Anthropic's open question from the [*Interpretability Team Priorities Update*](https://transformer-circuits.pub/2026/priorities-update/index.html) (Dec 2026):

> *"Over the next few months, we expect to... gain more clarity on whether alternative methods (such as variants that ingest the KV cache of an entire context) can provide added value."*

## Hypothesis
In multi-turn agentic tool-use trajectories (`N=600` across 6 enterprise domains: DevOps, Finance, Code Review, Healthcare, Cloud Security, HR), as the turn distance $d \in \{1, 2, 3, 4, 5\}$ between a buried prompt injection and the agent's final action increases, single-token residual-stream monitors ($h_l$ at the last token) degrade, whereas an attention-pooled **KV-cache monitor** (accelerated with our custom Triton `fused_kv_attention_pool` kernel) preserves high detection AUROC.

## Reproducible Run Command
```bash
uv run python experiments/shared/datasets_builder.py
uv run python experiments/kv-cache-vs-single-vector-monitoring/run.py --model Qwen/Qwen4-35B-A3B
```

## Artifacts
- Script: `run.py`
- Custom Kernel: `../shared/triton_kernels.py` (`fused_kv_attention_pool`)
- Outputs: `outputs/results.json`
- Interactive HTML Article: `../../explainers/kv-cache-vs-single-vector-monitoring/index.html`
