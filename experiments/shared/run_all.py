"""
Master runner for the 2026 Pragmatic Mechanistic Interpretability 5-Experiment Suite.

Runs:
  0. Custom Triton GPU kernel verification & benchmark
  1. Exp 5: Zero-Training Activation Lenses & Cross-Template Confabulation Detection
  2. Exp 1: KV-Cache vs. Single-Vector Monitoring in Multi-Turn Agentic Trajectories
  3. Exp 3: Native-Component Surgical Debugging vs. LoRA
  4. Exp 2: Stress-Testing White-Box Monitors on Covert Misalignment Model Organisms
  5. Exp 4: Early-Training Signatures of Narrow vs. Broad Generalization

Usage:
  python experiments/shared/run_all.py --model Qwen/Qwen4-35B-A3B
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_step(name: str, cmd: list[str]) -> dict:
    print(f"\n{'='*72}\n[RUN_ALL] Starting: {name}\n  CMD: {' '.join(cmd)}\n{'='*72}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT))
    dt = round(time.perf_counter() - t0, 2)
    status = "ok" if proc.returncode == 0 else f"failed(rc={proc.returncode})"
    print(f"[RUN_ALL] Finished {name}: {status} in {dt}s", flush=True)
    return {"step": name, "status": status, "elapsed_sec": dt}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--only", type=str, default="", help="Comma-separated subset: kernels,exp5,exp1,exp3,exp2,exp4")
    args = parser.parse_args()

    selected = set(s.strip() for s in args.only.split(",") if s.strip()) if args.only else {"kernels", "exp5", "exp1", "exp3", "exp2", "exp4"}
    py = sys.executable
    extra = ["--fast"] if args.fast else []
    summary = []

    if "kernels" in selected:
        out_path = REPO_ROOT / "experiments/shared/kernel_benchmark.json"
        code = (
            "import json; from experiments.shared.triton_kernels import benchmark_all_kernels; "
            f"res = benchmark_all_kernels(); open(r'{out_path}', 'w').write(json.dumps(res, indent=2)); "
            "print(json.dumps(res, indent=2))"
        )
        summary.append(run_step("kernels", [py, "-c", code]))

    steps = [
        ("exp5", "experiments/zero-training-activation-lenses/run.py"),
        ("exp1", "experiments/kv-cache-vs-single-vector-monitoring/run.py"),
        ("exp3", "experiments/native-component-surgical-debugging/run.py"),
        ("exp2", "experiments/covert-misalignment-whitebox-monitors/run.py"),
        ("exp4", "experiments/early-generalization-diagnostics/run.py"),
    ]
    for key, script in steps:
        if key in selected:
            summary.append(run_step(key, [py, script, "--model", args.model] + extra))

    (REPO_ROOT / "experiments/shared/run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SUITE SUMMARY ===\n", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
