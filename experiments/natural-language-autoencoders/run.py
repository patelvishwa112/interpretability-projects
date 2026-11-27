"""Unified CLI entrypoint for the Natural Language Autoencoders (NLA) replication.

Usage:
  python run.py --stage all --out outputs/
  python run.py --stage all --fast --out outputs_fast/
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from src.config import NLAConfig
from src.data import extract_all_activations, prepare_all_data, prepare_text_splits
from src.evaluate import run_eval_stage
from src.plots import generate_all_plots
from src.train_rl import run_rl_stage
from src.train_sft import run_sft_stage


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser(description="Natural Language Autoencoders (NLA) Replication")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "text_data", "extract_acts", "data", "sft", "rl", "eval", "plots"],
        help="Pipeline stage to execute.",
    )
    parser.add_argument("--fast", action="store_true", help="Run tiny fast-debug configuration for smoke testing.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--out", type=str, default=None, help="Output directory.")
    parser.add_argument("--rl-steps", type=int, default=None, help="Override RL steps.")
    parser.add_argument("--concurrency", type=int, default=None, help="Override API concurrency.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    if args.fast:
        cfg = NLAConfig.fast_debug(output_dir=args.out or str(base_dir / "outputs_fast"))
    else:
        cfg = NLAConfig(output_dir=args.out or str(base_dir / "outputs"))
    cfg.seed = args.seed
    if args.rl_steps is not None:
        cfg.rl_steps = args.rl_steps
    if args.concurrency is not None:
        cfg.api_concurrency = args.concurrency

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type == "cpu":
        cfg.dtype = "float32"

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    print(f"[nla] device={device} dtype={cfg.dtype} seed={cfg.seed} out={out_dir} stage={args.stage}")

    summary = {"config": cfg.to_dict(), "device": str(device)}

    if args.stage == "text_data":
        summary["text_data"] = prepare_text_splits(cfg, out_dir, device=device)
    elif args.stage == "extract_acts":
        summary["data"] = extract_all_activations(cfg, out_dir, device=device)
    elif args.stage in ("all", "data"):
        summary["data"] = prepare_all_data(cfg, out_dir, device)

    if args.stage in ("all", "sft"):
        summary["sft"] = run_sft_stage(cfg, out_dir, device)

    if args.stage in ("all", "rl"):
        summary["rl"] = run_rl_stage(cfg, out_dir, device)

    if args.stage in ("all", "eval"):
        summary["eval"] = run_eval_stage(cfg, out_dir, device)

    if args.stage in ("all", "plots"):
        summary["figures"] = generate_all_plots(out_dir)

    # Write combined results.json when all artifacts exist
    combined = {"config": cfg.to_dict()}
    for name, fname in [("data", "data/manifest.json"), ("sft", "sft_results.json"), ("rl", "rl_results.json"), ("eval", "eval_results.json")]:
        p = out_dir / fname
        if p.exists():
            combined[name] = json.loads(p.read_text())
    (out_dir / "results.json").write_text(json.dumps(combined, indent=2))
    print(f"[nla] Stage '{args.stage}' completed cleanly.")


if __name__ == "__main__":
    main()
