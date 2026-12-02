# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl


# x * rsqrt(mean(x^2) + eps) * weight matches F.rms_norm rounding order.
@triton.jit
def _ergo_norm_residual_norm_kernel(
    res_out_ptr,
    next_ptr,
    branch_ptr,
    res_ptr,
    bn_w_ptr,
    bc_ptr,
    rc_ptr,
    nn_w_ptr,
    eps: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(axis=0).to(tl.int64) * hidden_dim
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < hidden_dim
    br = tl.load(branch_ptr + row + offs, mask=mask, other=0.0).to(tl.float32)
    bn_w = tl.load(bn_w_ptr + offs, mask=mask, other=0.0)
    normed = br * tl.rsqrt(tl.sum(br * br, axis=0) / hidden_dim + eps) * bn_w
    res = tl.load(res_ptr + row + offs, mask=mask, other=0.0)
    bc = tl.load(bc_ptr + offs, mask=mask, other=0.0)
    rc = tl.load(rc_ptr + offs, mask=mask, other=0.0)
    res = bc * normed + rc * res
    tl.store(res_out_ptr + row + offs, res, mask=mask)
    nn_w = tl.load(nn_w_ptr + offs, mask=mask, other=0.0)
    nxt = res * tl.rsqrt(tl.sum(res * res, axis=0) / hidden_dim + eps) * nn_w
    tl.store(next_ptr + row + offs, nxt, mask=mask)


def ergo_norm_residual_norm(
    branch: torch.Tensor,
    residual: torch.Tensor,
    *,
    branch_norm_weight: torch.Tensor,
    branch_coefficient: torch.Tensor,
    residual_coefficient: torch.Tensor,
    next_norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if branch.shape != residual.shape or branch.dim() != 2:
        raise ValueError(
            f"branch and residual must be equal-shaped 2D; got {tuple(branch.shape)} and {tuple(residual.shape)}"
        )
    fp32 = (
        residual,
        branch_norm_weight,
        branch_coefficient,
        residual_coefficient,
        next_norm_weight,
    )
    if any(t.dtype != torch.float32 for t in fp32):
        raise ValueError(
            f"residual/norm weights/coefficients must be fp32; got {[t.dtype for t in fp32]}"
        )
    num_rows, hidden_dim = branch.shape
    if any(t.shape != (hidden_dim,) for t in fp32[1:]):
        raise ValueError(f"norm weights/coefficients must be [{hidden_dim}]")
    res_out, next_in = torch.empty_like(residual), torch.empty_like(branch)
    _ergo_norm_residual_norm_kernel[(num_rows,)](
        res_out,
        next_in,
        branch.contiguous(),
        residual.contiguous(),
        branch_norm_weight,
        branch_coefficient,
        residual_coefficient,
        next_norm_weight,
        eps=eps,
        hidden_dim=hidden_dim,
        BLOCK_SIZE=triton.next_power_of_2(hidden_dim),
        num_warps=max(min(triton.next_power_of_2(triton.cdiv(hidden_dim, 256)), 32), 4),
    )
    return res_out, next_in
