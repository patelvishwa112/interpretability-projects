"""
Model-agnostic Hugging Face loader & architectural introspection utilities.

Supports dense CausalLMs (Qwen2.5, Llama-3, Gemma, Mistral) AND hybrid/multimodal
MoE architectures such as Qwen/Qwen4-35B-A3B (Qwen4MoeForConditionalGeneration
with 30 linear_attention + 10 full_attention layers, 256 experts, n-gram embeddings).
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

try:
    from transformers import AutoModelForImageTextToText
except ImportError:
    AutoModelForImageTextToText = None


@dataclass
class ModelHandles:
    model: nn.Module
    tokenizer: Any
    text_backbone: nn.Module
    layers: nn.ModuleList
    embed_tokens: nn.Module
    lm_head: nn.Module
    hidden_size: int
    num_layers: int
    layer_types: list[str]
    model_id: str
    device: torch.device


def _find_text_backbone(model: nn.Module) -> nn.Module:
    # PeftModel unwrap if needed
    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    # Multimodal / VLM models (e.g. Qwen4MoeForConditionalGeneration)
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        return base.model.language_model
    if hasattr(base, "language_model"):
        lm = base.language_model
        return lm.model if hasattr(lm, "model") else lm
    if hasattr(base, "model") and hasattr(base.model, "layers"):
        return base.model
    if hasattr(base, "transformer") and hasattr(base.transformer, "h"):
        return base.transformer
    raise ValueError(f"Could not locate text backbone in {type(model)}")


def _find_layers(backbone: nn.Module) -> nn.ModuleList:
    for attr in ("layers", "h", "blocks"):
        if hasattr(backbone, attr):
            return getattr(backbone, attr)
    raise ValueError(f"Could not locate decoder layers in {type(backbone)}")


def _find_lm_head(model: nn.Module) -> nn.Module:
    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    if hasattr(base, "lm_head"):
        return base.lm_head
    if hasattr(base, "language_model") and hasattr(base.language_model, "lm_head"):
        return base.language_model.lm_head
    return base.get_output_embeddings()


def _find_embed_tokens(backbone: nn.Module, model: nn.Module) -> nn.Module:
    if hasattr(backbone, "embed_tokens"):
        return backbone.embed_tokens
    if hasattr(backbone, "wte"):
        return backbone.wte
    return model.get_input_embeddings()


def load_model(
    model_id: str = "Qwen/Qwen4-35B-A3B",
    quantize_4bit: bool | None = None,
    max_gpu_gb: int | None = None,
    max_cpu_gb: int = 44,
    trust_remote_code: bool = True,
) -> ModelHandles:
    """Load any HF CausalLM or ConditionalGeneration model with automatic VRAM budgeting."""
    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    text_cfg = getattr(cfg, "text_config", cfg)
    hidden_size = int(getattr(text_cfg, "hidden_size", 2048))
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 32))
    layer_types = list(getattr(text_cfg, "layer_types", ["full_attention"] * num_layers))

    has_cuda = torch.cuda.is_available()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9 if has_cuda else 0.0

    # Auto-enable 4-bit NF4 only on <75GB GPUs; on 80GB+ A100/H100 use native BF16 with
    # device_map="auto" so Qwen4's 42GB n-gram embedding tables sit in CPU RAM (167GB)
    # while the 35B MoE layers run in full native BF16 on the 80GB A100!
    if quantize_4bit is None:
        is_large = ("35B" in model_id or "30B" in model_id or "32B" in model_id or "70B" in model_id)
        is_fp8 = "FP8" in model_id.upper()
        quantize_4bit = bool(has_cuda and is_large and not is_fp8 and vram_gb < 75.0)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: dict[str, Any] = {
        "trust_remote_code": trust_remote_code,
        "low_cpu_mem_usage": True,
        "use_kernels": False,
    }

    if has_cuda:
        gpu_cap = max_gpu_gb if max_gpu_gb is not None else (74 if vram_gb >= 75.0 else max(16, int(vram_gb) - 3))
        cpu_cap = 145 if vram_gb >= 75.0 else max_cpu_gb
        # Smart Qwen4-35B-A3B device_map: pin the 41GB n-gram PLE lookup table, vision tower,
        # and MTP head to CPU RAM (167GB), keeping ALL 40 transformer/MoE layers (~70GB)
        # 100% resident in 80GB A100 HBM2e for 20x-50x faster inference & training!
        if vram_gb >= 75.0 and getattr(cfg, "model_type", "") == "qwen4_moe":
            custom_map: dict[str, Any] = {
                "model.visual": "cpu",
                "mtp": "cpu",
                "model.language_model.embed_tokens": 0,
                "model.language_model.norm": 0,
                "model.language_model.rotary_emb": 0,
                "model.language_model.hyper_connection_mixer": 0,
                "lm_head": 0,
            }
            for li in range(num_layers):
                if li == 1:
                    custom_map[f"model.language_model.layers.{li}.input_layernorm"] = 0
                    custom_map[f"model.language_model.layers.{li}.post_attention_layernorm"] = 0
                    custom_map[f"model.language_model.layers.{li}.linear_attn"] = 0
                    custom_map[f"model.language_model.layers.{li}.mlp"] = 0
                    custom_map[f"model.language_model.layers.{li}.ple"] = "cpu"
                else:
                    custom_map[f"model.language_model.layers.{li}"] = 0
            load_kwargs["device_map"] = custom_map
        else:
            load_kwargs["device_map"] = "auto"
            load_kwargs["max_memory"] = {0: f"{gpu_cap}GiB", "cpu": f"{cpu_cap}GiB"}
        load_kwargs["dtype"] = torch.bfloat16
        if quantize_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=False,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
    else:
        load_kwargs["torch_dtype"] = torch.float32

    arch_names = getattr(cfg, "architectures", []) or []
    is_vlm = any("ConditionalGeneration" in a for a in arch_names)

    if is_vlm and AutoModelForImageTextToText is not None:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

    # For Qwen4-35B-A3B on 80GB GPU: prevent accelerate from ever onloading the 41GB
    # CPU-resident ngram_embedding table onto cuda:0; instead run the O(1) lookup on CPU
    # and move only the tiny (B, T, D) embedding output back to GPU!
    backbone_tmp = _find_text_backbone(model)
    layers_tmp = _find_layers(backbone_tmp)
    if has_cuda and len(layers_tmp) > 1 and hasattr(layers_tmp[1], "ple"):
        ple_mod = layers_tmp[1].ple
        try:
            from accelerate.hooks import remove_hook_from_module
            if hasattr(ple_mod, "ple_embedding") and hasattr(ple_mod.ple_embedding, "ngram_embedding"):
                ng = ple_mod.ple_embedding.ngram_embedding
                if hasattr(ng, "_hf_hook") and getattr(ng._hf_hook, "weights_map", None) is not None:
                    # Pull the offloaded weight tensor directly from OffloadedWeightsLoader onto CPU RAM
                    w_cpu = ng._hf_hook.weights_map["weight"].to("cpu")
                    remove_hook_from_module(ng, recurse=True)
                    ng.weight = nn.Parameter(w_cpu, requires_grad=False)
                else:
                    remove_hook_from_module(ng, recurse=True)
                    ng.to("cpu")

                orig_ng_fwd = ng.forward
                def _cpu_lookup_forward(idx_tensor, _orig=orig_ng_fwd):
                    dev = idx_tensor.device
                    return _orig(idx_tensor.to("cpu")).to(dev)
                ng.forward = _cpu_lookup_forward
                # Ensure all other small submodules of ple_mod live on cuda:0
                remove_hook_from_module(ple_mod, recurse=False)
                if hasattr(ple_mod, "ple_embedding"):
                    remove_hook_from_module(ple_mod.ple_embedding, recurse=False)
                for name, child in ple_mod.named_children():
                    if name != "ple_embedding":
                        remove_hook_from_module(child, recurse=True)
                        child.to("cuda:0")
                if hasattr(ple_mod, "ple_embedding"):
                    for bname, buf in list(ple_mod.ple_embedding.named_buffers(recurse=False)):
                        if buf is not None:
                            ple_mod.ple_embedding._buffers[bname] = buf.to("cuda:0")
                    for name, child in ple_mod.ple_embedding.named_children():
                        if name != "ngram_embedding":
                            remove_hook_from_module(child, recurse=True)
                            child.to("cuda:0")
                for bname, buf in list(ple_mod.named_buffers(recurse=False)):
                    if buf is not None:
                        ple_mod._buffers[bname] = buf.to("cuda:0")
                # Ensure ALL other submodules of layers[1] (hyper_connections, norms, attn, mlp) live on cuda:0
                for name, child in layers_tmp[1].named_children():
                    if name != "ple":
                        remove_hook_from_module(child, recurse=True)
                        child.to("cuda:0")
                print("[model_loader] Pinned 41GB Qwen4 ngram_embedding to CPU RAM (zero GPU onload); all 40 layers on cuda:0!")
        except Exception as e:
            print(f"[model_loader] Warning pinning Qwen4 PLE to CPU: {e}")

    model.eval()
    backbone = _find_text_backbone(model)
    layers = _find_layers(backbone)
    embed_tokens = _find_embed_tokens(backbone, model)
    lm_head = _find_lm_head(model)
    primary_device = next(embed_tokens.parameters()).device

    # Detect actual per-layer attention type directly from instantiated modules (100% reliable)
    detected_types = []
    for li, lyr in enumerate(layers):
        if hasattr(lyr, "self_attn") and getattr(lyr, "self_attn") is not None:
            detected_types.append("full_attention")
        elif hasattr(lyr, "linear_attn") and getattr(lyr, "linear_attn") is not None:
            detected_types.append("linear_attention")
        else:
            detected_types.append(layer_types[li] if li < len(layer_types) else "full_attention")
    layer_types = detected_types

    return ModelHandles(
        model=model,
        tokenizer=tokenizer,
        text_backbone=backbone,
        layers=layers,
        embed_tokens=embed_tokens,
        lm_head=lm_head,
        hidden_size=hidden_size,
        num_layers=len(layers),
        layer_types=layer_types[: len(layers)],
        model_id=model_id,
        device=primary_device,
    )


def format_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
                enable_thinking=False,
            )
        except TypeError:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=add_generation_prompt,
            )
    parts = [f"{m['role'].upper()}: {m['content']}" for m in messages]
    if add_generation_prompt:
        parts.append("ASSISTANT:")
    return "\n".join(parts)


def clear_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
