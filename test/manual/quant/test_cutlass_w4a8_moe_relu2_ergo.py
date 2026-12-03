# SPDX-License-Identifier: Apache-2.0
"""Correctness test for the non-gated ReLU^2 no-combine CUTLASS W4A8 MoE path.

Exercises cutlass_w4a8_moe_relu2_nocombine (the Ergo W4AFP8 standard-
dispatcher path) against a fp32 reference that simulates the INT4 group
weights and the per-tensor FP8 activation round-trips. Run on an SM90 GPU:

    python -m pytest test/manual/quant/test_cutlass_w4a8_moe_relu2_ergo.py -x
"""

from typing import Optional

import pytest
import torch

from sglang.srt.layers.moe.cutlass_w4a8_moe import (
    cutlass_w4a8_moe,
    cutlass_w4a8_moe_relu2_nocombine,
)
from sglang.kernels.ops.moe.ep_moe_kernels import (
    silu_mul_static_tensorwise_quant_for_cutlass_moe,
    post_reorder_for_cutlass_moe,
)

_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def pack_int4_values_to_int8(int4_values: torch.Tensor) -> torch.Tensor:
    if int4_values.shape[-1] % 2 != 0:
        raise ValueError("the last dim size of the int4 tensor must be even.")
    t = int4_values.to(torch.int8)
    low, high = t[..., 0::2], t[..., 1::2]
    return ((high << 4) | (low & 0x0F)).to(torch.int8)


def interleave_scales(scales: torch.Tensor, alignment: int = 4) -> torch.Tensor:
    s0, s1, s2 = scales.shape
    align = alignment if s2 % alignment == 0 else 1
    x = scales.reshape(s0, s1, s2 // align, align).permute(0, 2, 1, 3)
    return x.reshape(s0, s2 // align, s1 * align).contiguous()


def fp8_roundtrip(x: torch.Tensor, scale: float) -> torch.Tensor:
    return (x / scale).to(torch.float8_e4m3fn).float() * scale


@pytest.mark.parametrize("M", [1, 2, 8, 33])
@pytest.mark.parametrize("N", [512, 4096])
@pytest.mark.parametrize("K", [7168, 8192])
@pytest.mark.parametrize("E", [8, 32])
@pytest.mark.parametrize("topk", [8])
@pytest.mark.parametrize("group_size", [128])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
def test_cutlass_w4a8_moe_relu2_nocombine(M, N, K, E, topk, group_size, dtype):
    torch.manual_seed(1234)
    device = "cuda"

    # Reference expert weights: quantize random bf16 weights to signed INT4
    # with per-group scales (symmetric minmax), then dequantize for the
    # reference computation so both sides see the same quantized weights.
    def make_quant(e, n, k):
        w = torch.randn(e, n, k, dtype=torch.float32, device=device) * 0.02
        groups = k // group_size
        wg = w.view(e, n, groups, group_size)
        amax = wg.abs().amax(dim=-1, keepdim=True)
        scale = (amax / 7.0).clamp(min=1e-8)
        q = torch.round(wg / scale).clamp(-8, 7)
        w_q = q.view(e, n, k).to(torch.int8)
        w_deq = (q * scale).view(e, n, k)  # scale is still [e,n,g,1] here
        scale = scale.squeeze(-1)  # [e, n, groups]
        return w_q, scale, w_deq

    w1_q, scale_1, w1_deq = make_quant(E, N, K)  # up proj: [E, N, K]
    w2_q, scale_2, w2_deq = make_quant(E, K, N)  # down proj: [E, K, N]

    # Kernel-side packed weights: int4 pairs along K packed into int8 bytes.
    w1_q_packed = pack_int4_values_to_int8(w1_q.reshape(E, N, K)).view(E, N, K // 2)
    w2_q_packed = pack_int4_values_to_int8(w2_q.reshape(E, K, N)).view(E, K, N // 2)
    w1_scale_rt = interleave_scales(scale_1).to(torch.bfloat16)
    w2_scale_rt = interleave_scales(scale_2).to(torch.bfloat16)

    a = torch.randn(M, K, dtype=dtype, device=device)
    a1_scale = (a.abs().amax() / _FP8_MAX).float().clamp(min=1e-12).reshape(1)
    # Routing: every token picks `topk` distinct experts.
    scores = torch.randn(M, E, dtype=dtype, device=device)
    topk_ids = torch.argsort(scores, dim=-1, descending=True)[:, :topk].to(torch.int32)
    topk_weights = torch.rand(M, topk, dtype=torch.float32, device=device)
    topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

    # Static a2 scale calibrated from the true relu^2 amax (production
    # checkpoints calibrate this the same way; an arbitrary value saturates).
    a_q_pre = fp8_roundtrip(a.float(), a1_scale.item())
    h_amax = 0.0
    for t in range(M):
        for j in range(topk):
            e = int(topk_ids[t, j])
            c1 = (a_q_pre[t] @ w1_deq[e].T).to(torch.bfloat16).float()
            h_amax = max(h_amax, torch.clamp(c1, min=0.0).pow(2).amax().item())
    a2_scale = torch.full((1,), h_amax / _FP8_MAX, dtype=torch.float32, device=device)

    # Strides as W4AFp8MoEMethod.create_weights builds them for is_gated=False.
    a_strides1 = torch.full((E, 3), K, device=device, dtype=torch.int64)
    c_strides1 = torch.full((E, 3), N, device=device, dtype=torch.int64)
    a_strides2 = torch.full((E, 3), N, device=device, dtype=torch.int64)
    c_strides2 = torch.full((E, 3), K, device=device, dtype=torch.int64)
    b_strides1, s_strides13 = a_strides1, c_strides1
    b_strides2, s_strides2 = a_strides2, c_strides2

    expert_offsets = torch.empty((E + 1,), dtype=torch.int32, device=device)
    problem_sizes1 = torch.empty((E, 3), dtype=torch.int32, device=device)
    problem_sizes2 = torch.empty((E, 3), dtype=torch.int32, device=device)

    routes = cutlass_w4a8_moe_relu2_nocombine(
        a,
        w1_q_packed.contiguous(),
        w2_q_packed.contiguous(),
        w1_scale_rt,
        w2_scale_rt,
        topk_weights,
        topk_ids,
        a_strides1,
        b_strides1,
        c_strides1,
        a_strides2,
        b_strides2,
        c_strides2,
        s_strides13,
        s_strides2,
        expert_offsets,
        problem_sizes1,
        problem_sizes2,
        a1_scale,
        a2_scale,
    )
    assert routes.shape == (M, topk, K), routes.shape
    torch.cuda.synchronize()

    # Reference: per (token, route) expert output, unweighted (no_combine).
    a_q = fp8_roundtrip(a.float(), a1_scale.item())
    ref = torch.zeros(M, topk, K, dtype=torch.float32, device=device)
    for t in range(M):
        for j in range(topk):
            e = int(topk_ids[t, j])
            c1 = (a_q[t] @ w1_deq[e].T).to(torch.bfloat16).float()  # [N]
            h = torch.clamp(c1, min=0.0) ** 2
            h_q = fp8_roundtrip(h, a2_scale.item())
            ref[t, j] = h_q @ w2_deq[e].T  # [K]

    # INT4 weights + two FP8 activation round-trips, with relu^2's steep
    # derivative (2x, vs silu's <=1.1) amplifying rounding noise. With
    # millions of elements, individual tail outliers are expected; the
    # correctness gates are the relative norm and the outlier fraction.
    diff = (routes.float() - ref).abs()
    rel_norm = (routes.float() - ref).norm().item() / ref.norm().item()
    frac_bad = (diff > 0.5).float().mean().item()
    assert rel_norm < 0.08, f"relative norm error too high: {rel_norm:.4f}"
    assert frac_bad < 0.005, f"too many large-error elements: {frac_bad:.5f}"
    print(
        f"SUCCESS: relu2_nocombine route outputs match the reference "
        f"(rel-norm {rel_norm:.4f}, outliers {frac_bad:.5f}, "
        f"max abs {diff.max().item():.4f})."
    )


def test_gated_sanity(M=8, N=512, K=7168, E=8, topk=8, group_size=128):
    """Stock gated path through the same plumbing: validates the
    environment (image sgl_kernel vs our tree) before testing the
    non-gated variant."""
    torch.manual_seed(7)
    device = "cuda"

    def make_quant(e, n, k):
        w = torch.randn(e, n, k, dtype=torch.float32, device=device) * 0.02
        g = k // group_size
        wg = w.view(e, n, g, group_size)
        amax = wg.abs().amax(dim=-1, keepdim=True)
        scale = (amax / 7.0).clamp(min=1e-8)
        q = torch.round(wg / scale).clamp(-8, 7)
        w_q = q.view(e, n, k).to(torch.int8)
        w_deq = (q * scale).view(e, n, k)
        return w_q, scale.squeeze(-1), w_deq

    w1_q, s1, w1_deq = make_quant(E, 2 * N, K)
    w2_q, s2, w2_deq = make_quant(E, K, N)
    w1_packed = pack_int4_values_to_int8(w1_q.reshape(E, 2 * N, K)).view(E, 2 * N, K // 2)
    w2_packed = pack_int4_values_to_int8(w2_q.reshape(E, K, N)).view(E, K, N // 2)
    w1_scale = interleave_scales(s1).to(torch.bfloat16)
    w2_scale = interleave_scales(s2).to(torch.bfloat16)

    a = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    a1_scale = (a.abs().amax() / _FP8_MAX).float().clamp(min=1e-12).reshape(1)
    a2_scale = torch.full((1,), 0.05, dtype=torch.float32, device=device)

    a_strides1 = torch.full((E, 3), K, device=device, dtype=torch.int64)
    c_strides1 = torch.full((E, 3), 2 * N, device=device, dtype=torch.int64)
    a_strides2 = torch.full((E, 3), N, device=device, dtype=torch.int64)
    c_strides2 = torch.full((E, 3), K, device=device, dtype=torch.int64)
    expert_offsets = torch.empty((E + 1,), dtype=torch.int32, device=device)
    problem_sizes1 = torch.empty((E, 3), dtype=torch.int32, device=device)
    problem_sizes2 = torch.empty((E, 3), dtype=torch.int32, device=device)

    scores = torch.randn(M, E, dtype=torch.bfloat16, device=device)
    topk_ids = torch.argsort(scores, dim=-1, descending=True)[:, :topk].to(torch.int32)
    topk_weights = torch.rand(M, topk, dtype=torch.float32, device=device)
    topk_weights = topk_weights / topk_weights.sum(-1, keepdim=True)

    out = cutlass_w4a8_moe(
        a, w1_packed.contiguous(), w2_packed.contiguous(), w1_scale, w2_scale,
        topk_weights, topk_ids,
        a_strides1, a_strides1, c_strides1,
        a_strides2, a_strides2, c_strides2,
        c_strides1, c_strides2,
        expert_offsets, problem_sizes1, problem_sizes2,
        a1_scale, a2_scale,
        routed_scaling_factor=1.0,
    )
    torch.cuda.synchronize()
    # reference
    a_q = fp8_roundtrip(a.float(), a1_scale.item())
    ref = torch.zeros(M, K, dtype=torch.float32, device=device)
    for t in range(M):
        acc = torch.zeros(K, dtype=torch.float32, device=device)
        for j in range(topk):
            e = int(topk_ids[t, j])
            c1 = a_q[t] @ w1_deq[e].T
            gate, up = c1[:N], c1[N:]
            h = (gate / (1.0 + torch.exp(-gate))) * up
            h_q = fp8_roundtrip(h, a2_scale.item())
            acc += h_q @ w2_deq[e].T * float(topk_weights[t, j])
        ref[t] = acc
    torch.testing.assert_close(out.float(), ref, rtol=1e-2, atol=0.15)
    print("SUCCESS: gated sanity (stock kernel) matches reference.")


def debug_wrapper_gemm1(M=8, N=4096, K=8192, E=8, topk=8, group_size=128):
    """Replicate cutlass_w4a8_moe_relu2_nocombine up to GEMM1 with prints,
    then try GEMM1 with (A) prepare-produced + col0-fixup problem sizes and
    (B) hand-built [N, count, K] problem sizes, to isolate the culprit."""
    from sgl_kernel import cutlass_w4a8_moe_mm
    from sglang.kernels.ops.moe.cutlass_prepare_moe_input import (
        cutlass_prepare_moe_input,
    )
    from sglang.kernels.ops.moe.ep_moe_kernels import pre_reorder_for_cutlass_moe

    device = "cuda"
    torch.manual_seed(1234)

    def make_quant(e, n, k):
        w = torch.randn(e, n, k, dtype=torch.float32, device=device) * 0.02
        g = k // group_size
        wg = w.view(e, n, g, group_size)
        amax = wg.abs().amax(dim=-1, keepdim=True)
        scale = (amax / 7.0).clamp(min=1e-8)
        q = torch.round(wg / scale).clamp(-8, 7)
        return q.view(e, n, k).to(torch.int8), scale.squeeze(-1)

    w1_q, s1 = make_quant(E, N, K)
    w1_packed = pack_int4_values_to_int8(w1_q.reshape(E, N, K)).view(E, N, K // 2).contiguous()
    w1_scale = interleave_scales(s1).to(torch.bfloat16)

    a = torch.randn(M, K, dtype=torch.bfloat16, device=device)
    a1_scale = (a.abs().amax() / _FP8_MAX).float().clamp(min=1e-12).reshape(1)
    scores = torch.randn(M, E, dtype=torch.bfloat16, device=device)
    topk_ids = torch.argsort(scores, dim=-1, descending=True)[:, :topk].to(torch.int32)

    a_strides1 = torch.full((E, 3), K, device=device, dtype=torch.int64)
    c_strides1 = torch.full((E, 3), N, device=device, dtype=torch.int64)
    expert_offsets = torch.empty((E + 1,), dtype=torch.int32, device=device)
    problem_sizes1 = torch.empty((E, 3), dtype=torch.int32, device=device)
    problem_sizes2 = torch.empty((E, 3), dtype=torch.int32, device=device)
    a_map = torch.empty(topk_ids.numel(), dtype=torch.int32, device=device)
    c_map = torch.empty(topk_ids.numel(), dtype=torch.int32, device=device)

    cutlass_prepare_moe_input(
        topk_ids, expert_offsets, problem_sizes1, problem_sizes2,
        a_map, c_map, E, N, K, transpose_problem_sizes=True,
    )
    torch.cuda.synchronize()
    print("prepare: expert_offsets =", expert_offsets.tolist())
    print("prepare: problem_sizes1 (raw) =", problem_sizes1.tolist())
    print("prepare: problem_sizes2 (raw) =", problem_sizes2.tolist())

    gateup_input = torch.empty((M * topk, K), device=device, dtype=torch.float8_e4m3fn)
    pre_reorder_for_cutlass_moe(a, gateup_input, c_map, topk_ids, a1_scale, E, topk, M, K)
    torch.cuda.synchronize()

    def run_gemm(ps, tag):
        c1 = torch.empty((M * topk, N), device=device, dtype=torch.bfloat16)
        try:
            cutlass_w4a8_moe_mm(
                c1, gateup_input, w1_packed, a1_scale.float(), w1_scale,
                expert_offsets[:-1], ps,
                a_strides1, a_strides1, c_strides1, c_strides1,
                128, topk,
            )
            torch.cuda.synchronize()
            print(f"GEMM1 {tag}: LAUNCHED OK")
            return True
        except Exception as e:
            print(f"GEMM1 {tag}: FAILED - {str(e).splitlines()[0]}")
            return False

    ps_a = problem_sizes1.clone()
    ps_a[:, 0] = N
    print("variant A ps1 (col0 -> N):", ps_a.tolist())
    ok_a = run_gemm(ps_a, "A: prepare + col0 fixup")

    counts = torch.bincount(topk_ids.reshape(-1).long(), minlength=E).int()
    ps_b = torch.stack(
        [
            torch.full((E,), N, device=device, dtype=torch.int32),
            counts,
            torch.full((E,), K, device=device, dtype=torch.int32),
        ],
        dim=1,
    ).contiguous()
    print("variant B ps1 (hand-built [N, count, K]):", ps_b.tolist())
    ok_b = run_gemm(ps_b, "B: hand-built [N, count, K]")
    return ok_a, ok_b


if __name__ == "__main__":
    debug_wrapper_gemm1()
    test_gated_sanity()
    # Real Ergo GEMM shapes: GEMM1 (N=4096, K=8192), GEMM2 (N=8192, K=4096)
    # -> both take the kernel's generic dispatch path (k % 512 == 0).
    for m in (1, 8, 33):
        test_cutlass_w4a8_moe_relu2_nocombine(m, 4096, 8192, 8, 8, 128, torch.bfloat16)
    # Small generic-path case (k % 512 == 0, no hard-coded table entry).
    test_cutlass_w4a8_moe_relu2_nocombine(8, 512, 1024, 8, 8, 128, torch.bfloat16)
    print("ALL PASSED")
