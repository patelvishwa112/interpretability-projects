"""Core model definitions for Natural Language Autoencoders (NLA).

Implements the three-copy architecture from Anthropic (2026):
  1. TargetActivationExtractor (frozen M) -> unit-normalized layer-l activation h_l
  2. ActivationVerbalizer (AV_phi)        -> injects alpha * h_l at layer-0 concept token, generates z
  3. ActivationReconstructor (AR_theta)   -> M truncated to first l layers + affine head -> h_hat_l
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import AR_PROMPT_TEMPLATE, AV_PROMPT_PREFIX, AV_PROMPT_SUFFIX


def get_torch_dtype(dtype_name: str) -> torch.dtype:
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    return mapping[dtype_name.lower()]


def load_causal_lm(model_id: str, dtype: torch.dtype, device: torch.device):
    """Load an AutoModelForCausalLM cleanly across transformers 4.x / 5.x."""
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    return model.to(device)


def compute_fve(preds: torch.Tensor, targets: torch.Tensor, mean_vec: torch.Tensor | None = None) -> dict[str, float]:
    """Compute exact Fraction of Variance Explained (FVE), squared L2 MSE, and cosine similarity.

    FVE = 1 - E[||h - h_hat||_2^2] / E[||h - h_bar||_2^2]
    """
    preds_f = preds.float()
    targets_f = targets.float()
    if mean_vec is None:
        mean_vec = targets_f.mean(dim=0, keepdim=True)
    else:
        mean_vec = mean_vec.float().to(targets_f.device)
        if mean_vec.ndim == 1:
            mean_vec = mean_vec.unsqueeze(0)

    sq_err = (targets_f - preds_f).pow(2).sum(dim=-1)
    var = (targets_f - mean_vec).pow(2).sum(dim=-1)
    mse = sq_err.mean().item()
    denom = var.mean().item()
    fve = 1.0 - (mse / max(denom, 1e-8))
    cos = F.cosine_similarity(preds_f, targets_f, dim=-1).mean().item()
    return {
        "fve": float(fve),
        "mse_l2": float(mse),
        "baseline_var": float(denom),
        "cosine_sim": float(cos),
    }


class TargetActivationExtractor:
    """Frozen target LLM that extracts unit-L2-normalized residual-stream activations at layer l."""

    def __init__(self, model_id: str, target_layer: int, dtype: torch.dtype, device: torch.device):
        self.model_id = model_id
        self.target_layer = target_layer
        self.device = device
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = load_causal_lm(model_id, dtype=dtype, device=device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.hidden_size = int(self.model.config.hidden_size)
        self.num_layers = int(self.model.config.num_hidden_layers)

    @torch.no_grad()
    def extract_last_token_batch(
        self,
        texts: Sequence[str],
        max_length: int = 256,
        return_raw_norms: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Extract unit-normalized layer-l residual-stream activation at the last non-pad token."""
        enc = self.tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self.device)
        out = self.model(**enc, output_hidden_states=True, use_cache=False)
        # hidden_states[0] is embedding output; hidden_states[l] is output after layer l (1-indexed)
        h_layer = out.hidden_states[self.target_layer]
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        batch_idx = torch.arange(h_layer.size(0), device=self.device)
        h_raw = h_layer[batch_idx, last_idx].float()
        norms = h_raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        h_unit = h_raw / norms
        if return_raw_norms:
            return h_unit, norms.squeeze(-1)
        return h_unit

    @torch.no_grad()
    def extract_token_positions(self, text: str, positions: Sequence[int]) -> tuple[list[str], torch.Tensor]:
        """Extract unit-normalized layer-l activations at specific token indices for a single prompt."""
        enc = self.tokenizer(text, return_tensors="pt").to(self.device)
        out = self.model(**enc, output_hidden_states=True, use_cache=False)
        h_layer = out.hidden_states[self.target_layer][0].float()  # (T, d)
        seq_len = h_layer.size(0)
        resolved = [p if p >= 0 else seq_len + p for p in positions]
        vecs = h_layer[resolved]
        vecs = vecs / vecs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        tok_strs = [self.tokenizer.decode([enc["input_ids"][0, p].item()]) for p in resolved]
        return tok_strs, vecs


class ActivationVerbalizer(nn.Module):
    """Activation Verbalizer (AV_phi): maps a target activation h_l to a natural-language explanation z."""

    def __init__(
        self,
        model_id: str,
        injection_scale_alpha: float,
        dtype: torch.dtype,
        device: torch.device,
        placeholder_token: str = "A",
    ):
        super().__init__()
        self.model_id = model_id
        self.alpha = float(injection_scale_alpha)
        self.device = device
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = load_causal_lm(model_id, dtype=dtype, device=device)

        # Build exact prompt token IDs with a known single concept-placeholder position
        prefix_ids = self.tokenizer.encode(AV_PROMPT_PREFIX, add_special_tokens=False)
        placeholder_ids = self.tokenizer.encode(placeholder_token, add_special_tokens=False)
        assert len(placeholder_ids) == 1, f"Placeholder '{placeholder_token}' must be 1 token, got {placeholder_ids}"
        suffix_ids = self.tokenizer.encode(AV_PROMPT_SUFFIX, add_special_tokens=False)

        self.concept_idx = len(prefix_ids)
        prompt_ids = prefix_ids + placeholder_ids + suffix_ids
        self.register_buffer("prompt_ids", torch.tensor(prompt_ids, dtype=torch.long, device=device))
        self.prompt_len = len(prompt_ids)
        self.eos_token_id = self.tokenizer.eos_token_id

    def build_prompt_embeds(self, h_unit: torch.Tensor) -> torch.Tensor:
        """Return (B, prompt_len, d_model) embeddings with concept_idx replaced by alpha * h_unit."""
        bsz = h_unit.size(0)
        embed_layer = self.model.get_input_embeddings()
        prompt_tokens = self.prompt_ids.unsqueeze(0).expand(bsz, -1)
        embeds = embed_layer(prompt_tokens).clone()
        injected = (h_unit.to(embeds.dtype) * self.alpha)
        embeds[:, self.concept_idx, :] = injected
        return embeds

    def compute_sft_loss(self, h_unit: torch.Tensor, explanations: Sequence[str], max_target_tokens: int = 128) -> torch.Tensor:
        """Supervised cross-entropy loss for AV warm-start on (h_l, explanation) pairs."""
        bsz = h_unit.size(0)
        prompt_embeds = self.build_prompt_embeds(h_unit)  # (B, P, D)

        # Tokenize target explanations with EOS appended
        target_texts = [f"{s.strip()}\n</explanation>{self.tokenizer.eos_token}" for s in explanations]
        enc = self.tokenizer(
            target_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_target_tokens,
            add_special_tokens=False,
        ).to(self.device)
        target_ids = enc["input_ids"]
        target_mask = enc["attention_mask"]

        embed_layer = self.model.get_input_embeddings()
        target_embeds = embed_layer(target_ids)
        inputs_embeds = torch.cat([prompt_embeds, target_embeds], dim=1)

        prompt_mask = torch.ones((bsz, self.prompt_len), dtype=target_mask.dtype, device=self.device)
        attention_mask = torch.cat([prompt_mask, target_mask], dim=1)

        labels = torch.full((bsz, self.prompt_len + target_ids.size(1)), -100, dtype=torch.long, device=self.device)
        target_labels = target_ids.clone()
        target_labels[target_mask == 0] = -100
        labels[:, self.prompt_len :] = target_labels

        out = self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, labels=labels, use_cache=False)
        return out.loss

    @torch.no_grad()
    def sample_explanations(
        self,
        h_unit: torch.Tensor,
        max_new_tokens: int = 110,
        temperature: float = 1.0,
        do_sample: bool = True,
    ) -> tuple[list[str], torch.Tensor, torch.Tensor, list[bool]]:
        """Sample explanations z ~ AV(. | h_l).

        Returns:
            texts: cleaned explanation strings (without trailing </explanation> tags)
            gen_ids: (B, L_gen) generated token IDs
            gen_mask: (B, L_gen) 1 for valid generated tokens up to & including EOS, 0 for padding
            hit_cap: list of bools indicating whether each rollout hit max_new_tokens without EOS
        """
        was_training = self.model.training
        self.model.eval()
        bsz = h_unit.size(0)
        prompt_embeds = self.build_prompt_embeds(h_unit)
        prompt_mask = torch.ones((bsz, self.prompt_len), dtype=torch.long, device=self.device)

        gen_kwargs = dict(
            inputs_embeds=prompt_embeds,
            attention_mask=prompt_mask,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.eos_token_id,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95

        gen_ids = self.model.generate(**gen_kwargs)
        if was_training:
            self.model.train()

        # Build exact mask up to and including first EOS token
        gen_mask = torch.zeros_like(gen_ids, dtype=torch.float32)
        hit_cap: list[bool] = []
        texts: list[str] = []
        for i in range(bsz):
            row = gen_ids[i]
            eos_pos = (row == self.eos_token_id).nonzero(as_tuple=False)
            if len(eos_pos) > 0:
                end = int(eos_pos[0].item()) + 1
                hit_cap.append(False)
            else:
                end = row.size(0)
                hit_cap.append(row.size(0) >= max_new_tokens)
            gen_mask[i, :end] = 1.0
            raw = self.tokenizer.decode(row[:end], skip_special_tokens=True)
            cleaned = raw.split("</explanation>")[0].strip()
            texts.append(cleaned if cleaned else raw.strip())

        return texts, gen_ids, gen_mask, hit_cap

    def sequence_token_logprobs(
        self,
        h_unit: torch.Tensor,
        gen_ids: torch.Tensor,
        gen_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute per-token log p(z_t | h_l, z_<t) of shape (B, L_gen)."""
        bsz, l_gen = gen_ids.shape
        prompt_embeds = self.build_prompt_embeds(h_unit)
        embed_layer = self.model.get_input_embeddings()
        gen_embeds = embed_layer(gen_ids)
        inputs_embeds = torch.cat([prompt_embeds, gen_embeds], dim=1)

        prompt_mask = torch.ones((bsz, self.prompt_len), dtype=torch.long, device=self.device)
        attention_mask = torch.cat([prompt_mask, (gen_mask > 0).long()], dim=1)

        out = self.model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
        # Logits at position (prompt_len - 1 + t) predict gen_ids[:, t]
        logits = out.logits[:, self.prompt_len - 1 : self.prompt_len - 1 + l_gen, :]
        log_probs = F.log_softmax(logits.float(), dim=-1)
        token_lp = log_probs.gather(-1, gen_ids.unsqueeze(-1)).squeeze(-1)
        return token_lp

    def save_checkpoint(self, save_dir: str | Path) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        meta = {
            "role": "activation_verbalizer",
            "base_model_id": self.model_id,
            "injection_scale_alpha": self.alpha,
            "concept_idx": self.concept_idx,
            "prompt_prefix": AV_PROMPT_PREFIX,
            "prompt_suffix": AV_PROMPT_SUFFIX,
        }
        (save_dir / "nla_av_config.json").write_text(json.dumps(meta, indent=2))


class ActivationReconstructor(nn.Module):
    """Activation Reconstructor (AR_theta): M truncated to first l layers + learned affine head."""

    def __init__(
        self,
        model_id: str,
        target_layer: int,
        dtype: torch.dtype,
        device: torch.device,
    ):
        super().__init__()
        self.model_id = model_id
        self.target_layer = target_layer
        self.device = device
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="right")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        full_lm = load_causal_lm(model_id, dtype=dtype, device=device)
        # Truncate backbone to its first target_layer transformer blocks (matching Anthropic Section 3)
        self.backbone = full_lm.model
        self.backbone.layers = nn.ModuleList(list(self.backbone.layers[:target_layer]))
        self.backbone.config.num_hidden_layers = target_layer
        if getattr(self.backbone.config, "layer_types", None) is not None:
            self.backbone.config.layer_types = list(self.backbone.config.layer_types[:target_layer])
        del full_lm

        self.hidden_size = int(self.backbone.config.hidden_size)
        self.head = nn.Linear(self.hidden_size, self.hidden_size, bias=True).to(device=device, dtype=torch.float32)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)

    def forward(self, explanations: Sequence[str], max_length: int = 192) -> torch.Tensor:
        """Map text explanations z -> reconstructed activation vectors h_hat_l (B, d_model) in fp32."""
        prompts = [AR_PROMPT_TEMPLATE.format(explanation=z) for z in explanations]
        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        ).to(self.device)
        out = self.backbone(**enc, use_cache=False)
        last_hidden = out.last_hidden_state
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        batch_idx = torch.arange(last_hidden.size(0), device=self.device)
        final_vec = F.layer_norm(last_hidden[batch_idx, last_idx].float(), (self.hidden_size,))
        return self.head(final_vec)

    def compute_mse_loss(self, explanations: Sequence[str], targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean squared L2 distance ||h - h_hat||_2^2, predictions)."""
        preds = self.forward(explanations)
        sq_l2 = (targets.float() - preds).pow(2).sum(dim=-1)
        return sq_l2.mean(), preds

    def save_checkpoint(self, save_dir: str | Path) -> None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        self.backbone.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        torch.save(self.head.state_dict(), save_dir / "ar_head.pt")
        meta = {
            "role": "activation_reconstructor",
            "base_model_id": self.model_id,
            "target_layer": self.target_layer,
            "hidden_size": self.hidden_size,
            "prompt_template": AR_PROMPT_TEMPLATE,
        }
        (save_dir / "nla_ar_config.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def from_checkpoint(cls, load_dir: str | Path, dtype: torch.dtype, device: torch.device) -> "ActivationReconstructor":
        load_dir = Path(load_dir)
        meta = json.loads((load_dir / "nla_ar_config.json").read_text())
        from transformers import AutoModel

        obj = cls.__new__(cls)
        nn.Module.__init__(obj)
        obj.model_id = meta["base_model_id"]
        obj.target_layer = int(meta["target_layer"])
        obj.hidden_size = int(meta["hidden_size"])
        obj.device = device
        obj.dtype = dtype
        obj.tokenizer = AutoTokenizer.from_pretrained(load_dir, padding_side="right")
        if obj.tokenizer.pad_token is None:
            obj.tokenizer.pad_token = obj.tokenizer.eos_token
        try:
            obj.backbone = AutoModel.from_pretrained(load_dir, dtype=dtype).to(device)
        except TypeError:
            obj.backbone = AutoModel.from_pretrained(load_dir, torch_dtype=dtype).to(device)
        obj.head = nn.Linear(obj.hidden_size, obj.hidden_size, bias=True).to(device=device, dtype=torch.float32)
        obj.head.load_state_dict(torch.load(load_dir / "ar_head.pt", map_location=device, weights_only=True))
        return obj
