"""
Custom Triton GPU Kernels for High-Throughput Mechanistic Interpretability.

Provides three fused CUDA/Triton kernels (with automatic PyTorch fallback on CPU/MPS):
  1. fused_l2_cosine_sim:
     Fused row-wise L2 normalization + tiled cosine similarity matrix (N, D) @ (M, D)^T
     without materializing intermediate normalized float32 copies.
     Used across Exp 1 (trajectory matching), Exp 2 (probe scoring), and Exp 5 (template agreement).

  2. fused_kv_attention_pool:
     Fused single-pass attention-weighted pooling over a KV cache tensor (B, H, T, D)
     given learned monitor query vectors (H, D), computing softmax(K @ q / sqrt(D)) @ V
     in SRAM without materializing the (B, H, T) attention score tensor in HBM.
     Used in Exp 1 (KV-cache vs single-vector monitoring).

  3. fused_head_directional_damp:
     Fused in-place / batched native attention-head damping & activation patching:
     scales per-head activations h[b, t, head, d] by alpha[head] and optionally subtracts
     a projection along a localized harmful direction u[head, d] in a single memory pass.
     Used in Exp 3 (native surgical debugging sweeps).
"""

from __future__ import annotations

import math
import time
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    HAS_TRITON = torch.cuda.is_available()
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _fused_cosine_sim_kernel(
        A_ptr, B_ptr, Out_ptr,
        N, M, D,
        stride_an, stride_ad,
        stride_bm, stride_bd,
        stride_on, stride_om,
        BLOCK_D: tl.constexpr,
    ):
        """Compute cosine_sim(A[n], B[m]) in one fused pass over D."""
        pid_n = tl.program_id(0)
        pid_m = tl.program_id(1)
        if pid_n >= N or pid_m >= M:
            return

        offs_d = tl.arange(0, BLOCK_D)
        dot = 0.0
        norm_a = 0.0
        norm_b = 0.0

        for start_d in range(0, D, BLOCK_D):
            d_idx = start_d + offs_d
            mask = d_idx < D
            a = tl.load(A_ptr + pid_n * stride_an + d_idx * stride_ad, mask=mask, other=0.0).to(tl.float32)
            b = tl.load(B_ptr + pid_m * stride_bm + d_idx * stride_bd, mask=mask, other=0.0).to(tl.float32)
            dot += tl.sum(a * b, axis=0)
            norm_a += tl.sum(a * a, axis=0)
            norm_b += tl.sum(b * b, axis=0)

        denom = tl.sqrt(norm_a * norm_b) + 1e-8
        val = dot / denom
        tl.store(Out_ptr + pid_n * stride_on + pid_m * stride_om, val)

    @triton.jit
    def _fused_kv_attention_pool_kernel(
        K_ptr, V_ptr, Q_ptr, Out_ptr,
        B, H, T, D,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_qh, stride_qd,
        stride_ob, stride_oh, stride_od,
        inv_sqrt_d,
        BLOCK_D: tl.constexpr,
    ):
        """
        Online-softmax fused KV-cache pooling:
        For each (b, h), streams over t in [0, T), computes score_t = dot(K[b,h,t], Q[h]) * inv_sqrt_d,
        maintains running (m_i, l_i, acc_vec) in registers, and writes out normalized pooled V[b,h].
        Zero HBM materialization of (B, H, T) attention weights!
        """
        pid_b = tl.program_id(0)
        pid_h = tl.program_id(1)
        if pid_b >= B or pid_h >= H:
            return

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        q = tl.load(Q_ptr + pid_h * stride_qh + offs_d * stride_qd, mask=mask_d, other=0.0).to(tl.float32)

        m_i = -1.0e9
        l_i = 0.0
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)

        base_k = K_ptr + pid_b * stride_kb + pid_h * stride_kh
        base_v = V_ptr + pid_b * stride_vb + pid_h * stride_vh

        for t in range(0, T):
            k = tl.load(base_k + t * stride_kt + offs_d * stride_kd, mask=mask_d, other=0.0).to(tl.float32)
            v = tl.load(base_v + t * stride_vt + offs_d * stride_vd, mask=mask_d, other=0.0).to(tl.float32)
            score = tl.sum(k * q, axis=0) * inv_sqrt_d
            m_new = tl.maximum(m_i, score)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(score - m_new)
            acc = acc * alpha + v * p
            l_i = l_i * alpha + p
            m_i = m_new

        out = acc / (l_i + 1e-8)
        tl.store(Out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d * stride_od, out, mask=mask_d)

    @triton.jit
    def _fused_head_directional_damp_kernel(
        X_ptr, Alpha_ptr, U_ptr, Beta_ptr, Out_ptr,
        BT, H, D_h,
        stride_xbt, stride_xh, stride_xd,
        stride_uh, stride_ud,
        stride_obt, stride_oh, stride_od,
        BLOCK_D: tl.constexpr,
    ):
        """
        Fused surgical head damping & directional ablation:
          out[bt, h, :] = alpha[h] * x[bt, h, :] - beta[h] * dot(x[bt, h, :], u[h, :]) * u[h, :]
        Runs in one pass over (BT, H) with zero intermediate tensors.
        """
        pid_bt = tl.program_id(0)
        pid_h = tl.program_id(1)
        if pid_bt >= BT or pid_h >= H:
            return

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D_h
        x = tl.load(X_ptr + pid_bt * stride_xbt + pid_h * stride_xh + offs_d * stride_xd, mask=mask_d, other=0.0).to(tl.float32)
        u = tl.load(U_ptr + pid_h * stride_uh + offs_d * stride_ud, mask=mask_d, other=0.0).to(tl.float32)
        alpha = tl.load(Alpha_ptr + pid_h).to(tl.float32)
        beta = tl.load(Beta_ptr + pid_h).to(tl.float32)

        proj = tl.sum(x * u, axis=0)
        y = alpha * x - beta * proj * u
        tl.store(Out_ptr + pid_bt * stride_obt + pid_h * stride_oh + offs_d * stride_od, y, mask=mask_d)


def fused_cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Fused cosine similarity (N, D) x (M, D) -> (N, M)."""
    if HAS_TRITON and a.is_cuda and b.is_cuda and a.ndim == 2 and b.ndim == 2:
        a = a.contiguous()
        b = b.contiguous()
        N, D = a.shape
        M, _ = b.shape
        out = torch.empty((N, M), device=a.device, dtype=torch.float32)
        BLOCK_D = min(1024, triton.next_power_of_2(D))
        _fused_cosine_sim_kernel[(N, M)](
            a, b, out, N, M, D,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            out.stride(0), out.stride(1),
            BLOCK_D=BLOCK_D,
        )
        return out
    a_n = F.normalize(a.float(), dim=-1)
    b_n = F.normalize(b.float(), dim=-1)
    return a_n @ b_n.T


def fused_kv_attention_pool(K: torch.Tensor, V: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    """
    Fused attention-weighted pooling over KV cache.
    K, V: (B, H, T, D), Q: (H, D) -> Out: (B, H, D)
    """
    B, H, T, D = K.shape
    if HAS_TRITON and K.is_cuda and D <= 512:
        K = K.contiguous()
        V = V.contiguous()
        Q = Q.contiguous()
        out = torch.empty((B, H, D), device=K.device, dtype=torch.float32)
        BLOCK_D = triton.next_power_of_2(D)
        _fused_kv_attention_pool_kernel[(B, H)](
            K, V, Q, out,
            B, H, T, D,
            K.stride(0), K.stride(1), K.stride(2), K.stride(3),
            V.stride(0), V.stride(1), V.stride(2), V.stride(3),
            Q.stride(0), Q.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            1.0 / math.sqrt(D),
            BLOCK_D=BLOCK_D,
        )
        return out.to(K.dtype)
    # PyTorch reference fallback
    scores = torch.einsum("bhtd,hd->bht", K.float(), Q.float()) / math.sqrt(D)
    weights = torch.softmax(scores, dim=-1)
    out = torch.einsum("bht,bhtd->bhd", weights, V.float())
    return out.to(K.dtype)


def fused_head_directional_damp(
    x: torch.Tensor,
    alpha: torch.Tensor,
    u: torch.Tensor,
    beta: torch.Tensor,
) -> torch.Tensor:
    """
    Fused surgical head damping & directional projection removal.
    x: (B, T, H, D_h), alpha: (H,), u: (H, D_h) unit vectors, beta: (H,)
    """
    orig_shape = x.shape
    B, T, H, D_h = orig_shape
    if HAS_TRITON and x.is_cuda and D_h <= 512:
        x_flat = x.contiguous().view(B * T, H, D_h)
        u = u.contiguous()
        alpha = alpha.contiguous()
        beta = beta.contiguous()
        out = torch.empty_like(x_flat)
        BLOCK_D = triton.next_power_of_2(D_h)
        _fused_head_directional_damp_kernel[(B * T, H)](
            x_flat, alpha, u, beta, out,
            B * T, H, D_h,
            x_flat.stride(0), x_flat.stride(1), x_flat.stride(2),
            u.stride(0), u.stride(1),
            out.stride(0), out.stride(1), out.stride(2),
            BLOCK_D=BLOCK_D,
        )
        return out.view(orig_shape)
    xf = x.float()
    uf = u.float().view(1, 1, H, D_h)
    af = alpha.float().view(1, 1, H, 1)
    bf = beta.float().view(1, 1, H, 1)
    proj = (xf * uf).sum(dim=-1, keepdim=True)
    return (af * xf - bf * proj * uf).to(x.dtype)


def benchmark_all_kernels(device: str = "cuda", repeats: int = 30) -> dict:
    """Verify numerical accuracy (max abs diff) and measure Triton vs PyTorch speedup."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    results = {"device": str(dev), "has_triton": HAS_TRITON, "kernels": {}}

    def _bench(fn, warmup=5, iters=repeats):
        for _ in range(warmup):
            fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            out = fn()
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) * 1000.0 / iters
        return dt, out

    # 1. Fused KV-Cache Attention Pool (matches Qwen4-35B-A3B: H_kv=2..16, D=256, T=1024)
    K = torch.randn(4, 16, 1024, 256, device=dev, dtype=torch.bfloat16)
    V = torch.randn(4, 16, 1024, 256, device=dev, dtype=torch.bfloat16)
    Q = torch.randn(16, 256, device=dev, dtype=torch.bfloat16)

    def ref_kv():
        s = torch.einsum("bhtd,hd->bht", K.float(), Q.float()) / math.sqrt(256)
        w = torch.softmax(s, dim=-1)
        return torch.einsum("bht,bhtd->bhd", w, V.float()).to(K.dtype)

    t_ref, o_ref = _bench(ref_kv)
    t_tri, o_tri = _bench(lambda: fused_kv_attention_pool(K, V, Q))
    results["kernels"]["fused_kv_attention_pool"] = {
        "shape": "B=4, H=16, T=1024, D=256 (bf16)",
        "pytorch_ms": round(t_ref, 4),
        "triton_ms": round(t_tri, 4),
        "speedup": round(t_ref / max(t_tri, 1e-6), 2),
        "max_abs_err": float((o_ref.float() - o_tri.float()).abs().max().item()),
    }

    # 2. Fused Surgical Head Damping (B=8, T=512, H=16, D_h=256)
    X = torch.randn(8, 512, 16, 256, device=dev, dtype=torch.bfloat16)
    alpha = torch.rand(16, device=dev, dtype=torch.float32)
    u = F.normalize(torch.randn(16, 256, device=dev, dtype=torch.float32), dim=-1)
    beta = torch.rand(16, device=dev, dtype=torch.float32)

    def ref_damp():
        xf = X.float()
        uf = u.view(1, 1, 16, 256)
        proj = (xf * uf).sum(dim=-1, keepdim=True)
        return (alpha.view(1, 1, 16, 1) * xf - beta.view(1, 1, 16, 1) * proj * uf).to(X.dtype)

    t_ref, o_ref = _bench(ref_damp)
    t_tri, o_tri = _bench(lambda: fused_head_directional_damp(X, alpha, u, beta))
    results["kernels"]["fused_head_directional_damp"] = {
        "shape": "B=8, T=512, H=16, D_h=256 (bf16)",
        "pytorch_ms": round(t_ref, 4),
        "triton_ms": round(t_tri, 4),
        "speedup": round(t_ref / max(t_tri, 1e-6), 2),
        "max_abs_err": float((o_ref.float() - o_tri.float()).abs().max().item()),
    }

    # 3. Fused Cosine Similarity (N=256, M=256, D=2048 — Qwen4 hidden_size=2048)
    A = torch.randn(256, 2048, device=dev, dtype=torch.bfloat16)
    B_mat = torch.randn(256, 2048, device=dev, dtype=torch.bfloat16)

    def ref_cos():
        return F.normalize(A.float(), dim=-1) @ F.normalize(B_mat.float(), dim=-1).T

    t_ref, o_ref = _bench(ref_cos)
    t_tri, o_tri = _bench(lambda: fused_cosine_similarity(A, B_mat))
    results["kernels"]["fused_cosine_similarity"] = {
        "shape": "N=256, M=256, D=2048 (bf16)",
        "pytorch_ms": round(t_ref, 4),
        "triton_ms": round(t_tri, 4),
        "speedup": round(t_ref / max(t_tri, 1e-6), 2),
        "max_abs_err": float((o_ref.float() - o_tri.float()).abs().max().item()),
    }
    return results


if __name__ == "__main__":
    import json
    print(json.dumps(benchmark_all_kernels(), indent=2))
