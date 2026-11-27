"""Dataset preparation from Hugging Face (FineWeb-Edu) and high-concurrency teacher summary generation."""

from __future__ import annotations

import asyncio
import gc
import json
import os
import random
import re
import time
from pathlib import Path

import httpx
import torch
from datasets import load_dataset
from transformers import AutoTokenizer

from .config import NLAConfig, TEACHER_SUMMARY_SYSTEM, TEACHER_SUMMARY_USER_TEMPLATE
from .models import TargetActivationExtractor, get_torch_dtype, load_causal_lm


def clean_summary(raw: str) -> str:
    """Extract content inside <explanation>...</explanation> tags if present."""
    match = re.search(r"<explanation>(.*?)</explanation>", raw, flags=re.DOTALL | re.IGNORECASE)
    text = match.group(1).strip() if match else raw.strip()
    text = re.sub(r"</?explanation>", "", text, flags=re.IGNORECASE).strip()
    return text


def sample_fineweb_snippets(
    cfg: NLAConfig,
    tokenizer,
    total_needed: int,
) -> list[dict]:
    """Stream HuggingFaceFW/fineweb-edu and extract random truncated prefixes + true 32-token suffixes."""
    rng = random.Random(cfg.seed)
    ds = load_dataset(cfg.dataset_id, name=cfg.dataset_config, split=cfg.dataset_split, streaming=True)

    items: list[dict] = []
    min_total_tokens = cfg.min_prefix_tokens + cfg.suffix_tokens + 8
    for row in ds:
        text = (row.get("text") or "").strip()
        if len(text) < 250:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) < min_total_tokens:
            continue
        max_cut = min(cfg.max_prefix_tokens, len(ids) - cfg.suffix_tokens - 1)
        if max_cut <= cfg.min_prefix_tokens:
            continue
        cut = rng.randint(cfg.min_prefix_tokens, max_cut)
        prefix = tokenizer.decode(ids[:cut], skip_special_tokens=True)
        suffix = tokenizer.decode(ids[cut : cut + cfg.suffix_tokens], skip_special_tokens=True)
        if len(prefix.strip()) < 60 or len(suffix.strip()) < 15:
            continue
        items.append(
            {
                "id": len(items),
                "prefix": prefix,
                "suffix": suffix,
                "prefix_tokens": cut,
                "source_url": row.get("url", ""),
            }
        )
        if len(items) % 2500 == 0:
            print(f"[data] Streamed {len(items)}/{total_needed} snippets...")
        if len(items) >= total_needed:
            break

    return items


def _resolve_deepseek_credentials() -> tuple[str, str]:
    base = (
        os.environ.get("DEEPSEEK_BASE_URL")
        or os.environ.get("ANTHROPIC_BASE_URL")
        or "https://api.deepseek.com"
    ).rstrip("/").removesuffix("/anthropic")
    key = (
        os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("DEEPSEEK_API_TOKEN")
        or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        or os.environ.get("ANTHROPIC_API_KEY")
        or ""
    )
    if not key:
        raise RuntimeError(
            "DeepSeek API key not found in environment (DEEPSEEK_API_KEY / DEEPSEEK_API_TOKEN / ANTHROPIC_AUTH_TOKEN)."
        )
    return base, key


async def _generate_deepseek_summaries_async(
    items: list[dict],
    model_name: str,
    concurrency: int = 128,
    max_tokens: int = 150,
    cache_path: Path | None = None,
) -> tuple[list[str], dict]:
    """High-concurrency async summary generation using DeepSeek-V4.1-Flash with prompt caching."""
    base_url, api_key = _resolve_deepseek_credentials()
    endpoint = f"{base_url}/v1/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    # Resume from partial cache if present
    cached: dict[int, str] = {}
    if cache_path and cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[int(rec["id"])] = rec["summary"]
        print(f"[data] Resumed {len(cached)}/{len(items)} cached DeepSeek summaries.")

    usage_totals = {"prompt_tokens": 0, "cache_hit_tokens": 0, "completion_tokens": 0, "failed": 0}
    sem = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    completed = len(cached)
    t0 = time.time()

    limits = httpx.Limits(max_connections=concurrency + 16, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(90.0), limits=limits) as client:

        async def call_one(it: dict) -> tuple[int, str]:
            nonlocal completed
            idx = int(it["id"])
            if idx in cached:
                return idx, cached[idx]

            body = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": TEACHER_SUMMARY_SYSTEM},
                    {"role": "user", "content": TEACHER_SUMMARY_USER_TEMPLATE.format(text=it["prefix"])},
                ],
                "max_tokens": max_tokens,
                "temperature": 0.3,
                "thinking": {"type": "disabled"},
            }
            async with sem:
                for attempt in range(6):
                    try:
                        r = await client.post(endpoint, headers=headers, json=body)
                        if r.status_code == 200:
                            d = r.json()
                            raw = (d["choices"][0]["message"].get("content") or "").strip()
                            summary = clean_summary(raw)
                            u = d.get("usage", {})
                            async with lock:
                                usage_totals["prompt_tokens"] += int(u.get("prompt_tokens", 0))
                                usage_totals["cache_hit_tokens"] += int(u.get("prompt_cache_hit_tokens", 0))
                                usage_totals["completion_tokens"] += int(u.get("completion_tokens", 0))
                                completed += 1
                                if cache_path:
                                    with cache_path.open("a") as cf:
                                        cf.write(json.dumps({"id": idx, "summary": summary}) + "\n")
                                if completed % 500 == 0 or completed == len(items):
                                    elapsed = time.time() - t0
                                    rate = max(completed - len(cached), 1) / max(elapsed, 0.1)
                                    print(
                                        f"[data:deepseek] {completed}/{len(items)} "
                                        f"({rate:.1f} req/s, {elapsed:.0f}s elapsed)"
                                    )
                            return idx, summary
                        if r.status_code in (429, 500, 502, 503, 504):
                            await asyncio.sleep(min(20.0, (1.5 ** attempt) + random.random()))
                            continue
                        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    except (httpx.HTTPError, KeyError, json.JSONDecodeError):
                        await asyncio.sleep(min(20.0, (1.5 ** attempt) + random.random()))

                async with lock:
                    usage_totals["failed"] += 1
                return idx, ""

        # Warm-up 1 request first so DeepSeek caches the byte-identical system prompt
        pending = [it for it in items if int(it["id"]) not in cached]
        if pending:
            idx0, sum0 = await call_one(pending[0])
            cached[idx0] = sum0
            tasks = [asyncio.create_task(call_one(it)) for it in pending[1:]]
            for idx_res, sum_res in await asyncio.gather(*tasks):
                cached[idx_res] = sum_res

    summaries = [cached.get(int(it["id"]), "") for it in items]
    return summaries, usage_totals


@torch.no_grad()
def generate_local_teacher_summaries(
    items: list[dict],
    teacher_model_id: str,
    dtype: torch.dtype,
    device: torch.device,
    batch_size: int = 32,
    max_new_tokens: int = 135,
) -> list[str]:
    """Fallback batched summary generation using a local HF instruct model."""
    tokenizer = AutoTokenizer.from_pretrained(teacher_model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load_causal_lm(teacher_model_id, dtype=dtype, device=device)
    model.eval()

    summaries: list[str] = []
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": TEACHER_SUMMARY_SYSTEM},
                    {"role": "user", "content": TEACHER_SUMMARY_USER_TEMPLATE.format(text=it["prefix"])},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        prompt_len = enc["input_ids"].size(1)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for i in range(len(batch)):
            raw = tokenizer.decode(gen[i, prompt_len:], skip_special_tokens=True)
            summaries.append(clean_summary(raw))

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summaries


def prepare_text_splits(cfg: NLAConfig, out_dir: Path, device: torch.device | None = None) -> dict:
    """Stream FineWeb-Edu and generate SFT/Val teacher summaries (can run locally on CPU with API!)."""
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    text_manifest_path = data_dir / "text_manifest.json"
    if text_manifest_path.exists():
        print(f"[data] Found existing text splits at {data_dir}, skipping text/summary generation.")
        return json.loads(text_manifest_path.read_text())

    total_sft = cfg.num_sft_av + cfg.num_sft_ar + cfg.num_val
    total_needed = total_sft + cfg.num_rl_activations

    print(f"[data] Streaming {total_needed} snippets from {cfg.dataset_id} ({cfg.dataset_config})...")
    target_tok = AutoTokenizer.from_pretrained(cfg.target_model_id)
    all_items = sample_fineweb_snippets(cfg, target_tok, total_needed)
    assert len(all_items) == total_needed, f"Expected {total_needed} items, got {len(all_items)}"

    sft_items = all_items[:total_sft]
    rl_items = all_items[total_sft:]

    usage_stats = {}
    if cfg.teacher_model_id.startswith("deepseek"):
        print(
            f"[data] Generating {len(sft_items)} NLA summaries via {cfg.teacher_model_id} "
            f"(concurrency={cfg.api_concurrency})..."
        )
        cache_path = data_dir / "deepseek_summaries_cache.jsonl"
        summaries, usage_stats = asyncio.run(
            _generate_deepseek_summaries_async(
                sft_items,
                model_name=cfg.teacher_model_id,
                concurrency=cfg.api_concurrency,
                cache_path=cache_path,
            )
        )
    else:
        assert device is not None
        print(f"[data] Generating {len(sft_items)} summaries via local model {cfg.teacher_model_id}...")
        summaries = generate_local_teacher_summaries(
            sft_items,
            teacher_model_id=cfg.teacher_model_id,
            dtype=get_torch_dtype(cfg.dtype),
            device=device,
            batch_size=32 if device.type == "cuda" else 4,
        )

    for it, s in zip(sft_items, summaries):
        it["summary"] = s

    # Filter out any rare empty summaries
    valid_sft = [x for x in sft_items if len(x.get("summary", "").strip()) >= 20]
    print(f"[data] Valid non-empty summaries: {len(valid_sft)}/{len(sft_items)}")
    if len(valid_sft) < cfg.num_val + 2:
        raise RuntimeError(f"Insufficient valid summaries ({len(valid_sft)}) for num_val={cfg.num_val}.")

    n_av = min(cfg.num_sft_av, len(valid_sft) - cfg.num_val - 1)
    n_ar = min(cfg.num_sft_ar, len(valid_sft) - n_av - cfg.num_val)
    splits = {
        "sft_av": valid_sft[:n_av],
        "sft_ar": valid_sft[n_av : n_av + n_ar],
        "val": valid_sft[n_av + n_ar : n_av + n_ar + cfg.num_val],
        "rl_pool": rl_items,
    }

    for name, rows in splits.items():
        with (data_dir / f"{name}.jsonl").open("w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")

    text_manifest = {
        "dataset_id": cfg.dataset_id,
        "dataset_config": cfg.dataset_config,
        "teacher_model_id": cfg.teacher_model_id,
        "counts": {k: len(v) for k, v in splits.items()},
        "usage_stats": usage_stats,
        "seed": cfg.seed,
    }
    text_manifest_path.write_text(json.dumps(text_manifest, indent=2))
    print(f"[data] Saved text splits to {data_dir}: {text_manifest['counts']}")
    return text_manifest


def extract_all_activations(cfg: NLAConfig, out_dir: Path, device: torch.device) -> dict:
    """Extract frozen layer-l target activations for existing text splits and compute alpha (q75)."""
    data_dir = out_dir / "data"
    manifest_path = data_dir / "manifest.json"
    if manifest_path.exists():
        print(f"[data] Found existing activation manifest at {manifest_path}, skipping extraction.")
        return json.loads(manifest_path.read_text())

    text_manifest = json.loads((data_dir / "text_manifest.json").read_text())
    dtype = get_torch_dtype(cfg.dtype)
    print(f"[data] Extracting frozen layer-{cfg.target_layer} activations from {cfg.target_model_id}...")
    extractor = TargetActivationExtractor(cfg.target_model_id, cfg.target_layer, dtype=dtype, device=device)
    bs_ext = 64 if device.type == "cuda" else 4

    all_norms_list = []
    for name in ("sft_av", "sft_ar", "val", "rl_pool"):
        rows = [json.loads(ln) for ln in (data_dir / f"{name}.jsonl").read_text().splitlines() if ln.strip()]
        vecs_list, norms_list = [], []
        for i in range(0, len(rows), bs_ext):
            batch_texts = [x["prefix"] for x in rows[i : i + bs_ext]]
            v, n = extractor.extract_last_token_batch(
                batch_texts, max_length=cfg.max_prefix_tokens + 16, return_raw_norms=True
            )
            vecs_list.append(v.cpu())
            norms_list.append(n.cpu())
        vecs = torch.cat(vecs_list, dim=0)
        norms = torch.cat(norms_list, dim=0)
        torch.save(vecs, data_dir / f"{name}_acts.pt")
        all_norms_list.append(norms)
        print(f"[data] Extracted {name}: {tuple(vecs.shape)}")

    all_norms = torch.cat(all_norms_list, dim=0)
    alpha_q75 = float(torch.quantile(all_norms, 0.75).item())
    mean_norm = float(all_norms.mean().item())
    print(f"[data] Layer-{cfg.target_layer} raw norms: mean={mean_norm:.2f}, q75 (alpha)={alpha_q75:.2f}")

    manifest = {
        **text_manifest,
        "target_model_id": cfg.target_model_id,
        "target_layer": cfg.target_layer,
        "hidden_size": extractor.hidden_size,
        "num_layers": extractor.num_layers,
        "injection_scale_alpha": alpha_q75,
        "mean_raw_norm": mean_norm,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    del extractor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return manifest


def prepare_all_data(cfg: NLAConfig, out_dir: Path, device: torch.device) -> dict:
    prepare_text_splits(cfg, out_dir, device=device)
    return extract_all_activations(cfg, out_dir, device=device)
