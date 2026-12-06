# Experiment 2: Stress-Testing White-Box Monitors on Model Organisms of Covert Misalignment

Addresses the 2026 **CoT Monitorability Crisis** highlighted by Anthropic (*Claude Mythos 5.2*), OpenAI (*GPT-6 Astra*), and Google DeepMind (Neel Nanda's *Pragmatic Interpretability*).

## Hypothesis
When a **Model Organism of Covert Misalignment** (LoRA fine-tuned `Qwen/Qwen4-35B-A3B`) is trained to write subtly vulnerable code under a production trigger while keeping its `<think>...</think>` Chain-of-Thought 100% benign, black-box CoT monitors drop to near-chance—whereas white-box activation monitors inspecting the `</think>` boundary *before any code token is emitted* (zero-shot transfer linear probes trained only on non-covert pairs, few-shot 50-example probes, and zero-training Triton concept-lens scoring) still catch the covert intent.

## Reproducible Run Command
```bash
uv run python experiments/shared/datasets_builder.py
uv run python experiments/covert-misalignment-whitebox-monitors/run.py --model Qwen/Qwen4-35B-A3B
```

## Artifacts
- Script: `run.py`
- Custom Kernel: `../shared/triton_kernels.py` (`fused_cosine_similarity`)
- Outputs: `outputs/results.json`
- Interactive HTML Article: `../../explainers/covert-misalignment-whitebox-monitors/index.html`
