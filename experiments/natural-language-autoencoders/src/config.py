"""Configuration and prompt templates for the Natural Language Autoencoder (NLA) replication."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class NLAConfig:
    # Models
    target_model_id: str = "Qwen/Qwen2.5-0.5B-Instruct"
    teacher_model_id: str = "deepseek-flash"  # DeepSeek-V4.1-Flash via API (or local HF model id)
    judge_model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    target_layer: int = 16  # 16 / 24 = 2/3 depth (matches Anthropic's 2/3 layer choice)

    # Dataset (Hugging Face)
    dataset_id: str = "HuggingFaceFW/fineweb-edu"
    dataset_config: str = "sample-10BT"
    dataset_split: str = "train"
    api_concurrency: int = 128

    # Data sizes (22,500 total documents: 12,500 labeled SFT/Val + 10,000 unlabeled RL)
    num_sft_av: int = 6000
    num_sft_ar: int = 6000
    num_val: int = 500
    num_rl_activations: int = 10000
    min_prefix_tokens: int = 48
    max_prefix_tokens: int = 192
    suffix_tokens: int = 32

    # Activation injection
    # Placeholder token inside AV prompt whose layer-0 embedding is replaced by alpha * h_l
    placeholder_token: str = "A"
    # Computed empirically as 75th percentile of ||h_l||_2 over corpus (Anthropic Appendix)
    injection_scale_alpha: float | None = None

    # Stage 1: Supervised Warm-Start (SFT)
    sft_av_epochs: int = 2
    sft_ar_epochs: int = 3
    sft_batch_size: int = 16
    sft_lr_av: float = 5e-5
    sft_lr_ar: float = 1e-4
    sft_control_steps: int = 120  # Shuffled-control comparison steps

    # Stage 2: Joint Autoencoder Training (GRPO for AV + MSE Regression for AR)
    rl_steps: int = 250
    rl_batch_size: int = 8  # Activations per step
    rl_group_size: int = 4  # Candidate explanations G per activation
    rl_max_new_tokens: int = 110
    rl_temperature: float = 1.0
    rl_lr_av: float = 1e-5
    rl_lr_ar: float = 3e-5
    rl_kl_beta: float = 0.04
    rl_length_cap_penalty: float = 0.08
    rl_eval_every: int = 25

    # Reproducibility & paths
    seed: int = 42
    output_dir: str = "outputs"
    dtype: str = "bfloat16"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def fast_debug(cls, output_dir: str = "outputs_fast") -> "NLAConfig":
        """Minimal config for quick end-to-end verification."""
        return cls(
            num_sft_av=32,
            num_sft_ar=32,
            num_val=16,
            num_rl_activations=32,
            sft_av_epochs=1,
            sft_ar_epochs=1,
            sft_batch_size=4,
            sft_control_steps=8,
            rl_steps=6,
            rl_batch_size=2,
            rl_group_size=2,
            rl_max_new_tokens=48,
            rl_eval_every=3,
            output_dir=output_dir,
        )


# --- Prompts matching Anthropic's NLA Paper (Appendix: Additional Methods Details) ---

TEACHER_SUMMARY_SYSTEM = (
    "You are an expert mechanistic interpretability researcher. "
    "Given a truncated text snippet, describe what a causal language model must be "
    "internally representing at the very last token in order to predict what comes next."
)

TEACHER_SUMMARY_USER_TEMPLATE = """A language model needs to predict what text comes next after the snippet below. Identify the 2-3 most important features it would use for this prediction.
Focus on what the language model must be "thinking about" at the exact point where the text ends. Do not say the text is "truncated" or "incomplete".
Each feature should have a short **Bold Topic Heading**: followed by a concise 15-25 word description including specific entities, domain, tone, or immediate next-token constraints.
Keep the entire response under 95 words and wrap it inside <explanation>...</explanation> tags.

Text:
<begin_text>{text}</end_text>"""

AV_PROMPT_PREFIX = (
    "You are a meticulous AI researcher conducting an investigation into activation vectors "
    "from a language model. Describe the semantic content of the activation vector below in "
    "2-3 concise bullet points inside <explanation>...</explanation> tags.\n"
    "Here is the vector:\n<concept>"
)

AV_PROMPT_SUFFIX = "</concept>\nPlease provide an explanation.\n<explanation>\n"

AR_PROMPT_TEMPLATE = "Summary of the following text: <text>{explanation}</text> <summary>"
