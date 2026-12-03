# SPDX-License-Identifier: Apache-2.0
"""Probe which (N, K) shapes the image's cutlass_w4a8_moe_mm binary supports.

Runs the raw grouped GEMM AOT-style (single expert, small m) across a matrix
 of shapes and prints PASS/FAIL per shape. Non-fatal: results are intel.
"""
import sys

import torch

from sgl_kernel import cutlass_w4a8_moe_mm

_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def pack_int4(x: torch.Tensor) -> torch.Tensor:
    t = x.to(torch.int8)
    return ((t[..., 1::2] << 4) | (t[..., 0::2] & 0x0F)).to(torch.int8)


def interleave(scales: torch.Tensor, alignment: int = 4) -> torch.Tensor:
    s0, s1, s2 = scales.shape
    align = alignment if s2 % alignment == 0 else 1
    x = scales.reshape(s0, s1, s2 // align, align).permute(0, 2, 1, 3)
    return x.reshape(s0, s2 // align, s1 * align).contiguous()


def probe(n: int, k: int, group_size: int = 128, m: int = 8) -> bool:
    device = "cuda"
    E = 1
    torch.manual_seed(0)
    w = torch.randn(E, n, k, dtype=torch.float32, device=device) * 0.02
    g = k // group_size
    wg = w.view(E, n, g, group_size)
    scale = (wg.abs().amax(-1, keepdim=True) / 7.0).clamp(min=1e-8)
    q = torch.round(wg / scale).clamp(-8, 7).to(torch.int8).view(E, n, k)
    w_q = pack_int4(q.reshape(E, n, k)).view(E, n, k // 2).contiguous()
    w_scale = interleave(scale.squeeze(-1)).to(torch.bfloat16)

    a = torch.randn(m, k, dtype=torch.bfloat16, device=device)
    a1 = (a.abs().amax() / _FP8_MAX).float().clamp(min=1e-12).reshape(1)
    a_q = (a.float() / a1.item()).to(torch.float8_e4m3fn)

    expert_offsets = torch.tensor([0, m], dtype=torch.int32, device=device)
    problem_sizes = torch.tensor([[n, m, k]], dtype=torch.int32, device=device)
    a_strides = torch.full((E, 3), k, device=device, dtype=torch.int64)
    c_strides = torch.full((E, 3), n, device=device, dtype=torch.int64)
    c = torch.empty((m, n), dtype=torch.bfloat16, device=device)
    try:
        cutlass_w4a8_moe_mm(
            c, a_q, w_q, a1, w_scale,
            expert_offsets[:-1], problem_sizes,
            a_strides, a_strides, c_strides, c_strides,
            group_size, 8,
        )
        torch.cuda.synchronize()
        # quick correctness spot-check against dequant reference
        w_deq = (q.reshape(E, n, g, group_size).float() * scale).view(E, n, k)
        ref = (a_q.float() * a1.item()) @ w_deq[0].T
        err = (c.float() - ref).abs().mean() / (ref.abs().mean() + 1e-9)
        ok = err.item() < 0.2
        print(f"  ({n:>5},{k:>5}) LAUNCHED, rel-err {err.item():.4f} {'OK' if ok else 'BAD-RESULT'}")
        return ok
    except Exception as e:
        print(f"  ({n:>5},{k:>5}) FAILED: {str(e).splitlines()[0]}")
        return False


if __name__ == "__main__":
    print("=== raw cutlass_w4a8_moe_mm shape probe (image binary) ===")
    shapes = [
        (1024, 7168),   # gated sanity shape (known PASS via wrapper)
        (512, 7168),    # hard-coded deepseek TP8 entry
        (4096, 7168),   # deepseek gemm1 entry
        (4096, 8192),   # REAL Ergo gemm1
        (8192, 4096),   # REAL Ergo gemm2
        (2048, 8192),
        (512, 8192),
        (4096, 4096),
        (2048, 1024),
        (512, 1024),
    ]
    results = {}
    for n, k in shapes:
        results[(n, k)] = probe(n, k)
        torch.cuda.empty_cache()
    print("=== summary ===")
    for (n, k), ok in results.items():
        print(f"  ({n:>5},{k:>5}): {'PASS' if ok else 'FAIL'}")
    sys.exit(0)
