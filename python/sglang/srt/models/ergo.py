# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import copy
import re
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.activation.activation import relu2
from sglang.kernels.ops.layernorm.ergo_norm_residual import ergo_norm_residual_norm
from sglang.kernels.ops.layernorm.fused_rmsnorm import fused_rmsnorm
from sglang.kernels.ops.moe.ep_moe_kernels import (
    expert_rmsnorm_masked_inplace,
    expert_rmsnorm_weighted_sum,
)
from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.layers.aux_hidden_states import AuxHiddenStates
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, LogitsProcessorOutput
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.token_dispatcher.base import (
    CombineInput,
    DispatchOutput,
    RoutewiseLayout,
)
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput
from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import mxfp8_group_quantize
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.layers.quantization.w4afp8 import W4AFp8MoEMethod
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_parallel


class ErgoModel(nn.Module):
    def __init__(
        self,
        c: ErgoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config, self.compute_dtype = c, torch.get_default_dtype()
        self.tok_embeddings = VocabParallelEmbedding(
            c.vocab_size,
            c.hidden_size,
            params_dtype=torch.float32,
            prefix=add_prefix("tok_embeddings", prefix),
            use_attn_tp_group=is_dp_attention_enabled(),
        )
        self.layers = nn.ModuleList(
            ErgoBlock(
                c,
                layer_id=i,
                quant_config=quant_config,
                prefix=add_prefix(f"layers.{i}", prefix),
            )
            for i in range(c.num_hidden_layers)
        )
        self.norm = ErgoRMSNorm(c.hidden_size, c.rms_norm_eps)
        self.aux_capture_layer_ids: tuple[int, ...] = ()

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[AuxHiddenStates]]:
        res = (
            self.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        ).float()
        hidden = self.layers[0].attention_norm(res).to(self.compute_dtype)
        next_norms = [layer.attention_norm for layer in self.layers[1:]] + [self.norm]
        aux = []
        for lid, layer in enumerate(self.layers):
            res, hidden = layer(
                res,
                hidden,
                next_norm=next_norms[lid],
                positions=positions,
                forward_batch=forward_batch,
            )
            if lid in self.aux_capture_layer_ids:
                aux.append(res.to(self.compute_dtype))
        return hidden, aux or None


class ErgoForCausalLM(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model = ErgoModel(config, quant_config, prefix)
        self.output = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            prefix=add_prefix("output", prefix),
            use_attn_tp_group=get_parallel().enable_dp_lm_head,
        )
        self.logits_processor, self._weights_loaded = LogitsProcessor(config), False

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
    ) -> LogitsProcessorOutput:
        hidden, aux = self.model(input_ids, positions, forward_batch, input_embeds)
        return self.logits_processor(
            input_ids, hidden, self.output, forward_batch, aux_hidden_states=aux
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        expected = _checkpoint_weight_names(self)
        loaded, local_experts = set(), {}
        for ckpt_name, weight in weights:
            name, first_id = _split_expert_slab_name(ckpt_name)
            name = name if name.startswith("output.") else f"model.{name}"
            if name not in expected:
                raise ValueError(
                    f"Unexpected Ergo checkpoint weight: {ckpt_name} (rank={get_parallel().tp_rank})"
                )
            mod_name, _, leaf = name.rpartition(".")
            mod = self.get_submodule(mod_name)
            if isinstance(mod, ErgoMoEFeedForward) and leaf in _expert_stack_params(
                mod
            ):
                local_experts.setdefault(name, set()).update(
                    _load_experts(
                        mod, leaf_name=leaf, experts=weight, first_expert_id=first_id
                    )
                )
            else:
                _load_checkpoint_weight(mod, leaf_name=leaf, weight=weight)
                loaded.add(name)
        if not self._weights_loaded:
            for name, covered in local_experts.items():
                n_local = self.get_submodule(
                    name.rpartition(".")[0]
                ).experts.num_local_experts
                if len(covered) != n_local:
                    raise ValueError(
                        f"Ergo checkpoint has {len(covered)} of this rank's {n_local} "
                        f"experts for {name} (ep_rank={get_parallel().moe_ep_rank})"
                    )
                loaded.add(name)
            missing = sorted(expected - loaded)
            if missing:
                raise ValueError(
                    f"Missing Ergo checkpoint weights (rank={get_parallel().tp_rank}): {missing[:10]}"
                )
        self.post_load_weights()
        self._weights_loaded = True

    def post_load_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, ErgoResidual):
                module.refresh_coefficients()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.tok_embeddings

    @property
    def lm_head(self) -> nn.Module:
        return self.output

    def get_embed_and_head(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.tok_embeddings.weight, self.output.weight

    def get_attention_sliding_window_size(self) -> int:
        return self.config.local_attention_window - 1

    @property
    def capture_aux_hidden_states(self) -> bool:
        return bool(self.model.aux_capture_layer_ids)

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if not all(0 <= lid < len(self.model.layers) for lid in layer_ids):
            raise ValueError(f"Capture layer ids out of range: {layer_ids}")
        self.model.aux_capture_layer_ids = tuple(layer_ids)


class ErgoBlock(nn.Module):
    def __init__(
        self,
        config: ErgoConfig,
        *,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        h, eps = config.hidden_size, config.rms_norm_eps
        self.compute_dtype = torch.get_default_dtype()
        self.attention_norm = ErgoRMSNorm(h, eps)
        self.attention = ErgoAttention(
            config, layer_id=layer_id, prefix=add_prefix("attention", prefix)
        )
        self.post_attention_norm, self.post_attention_residual = (
            ErgoRMSNorm(h, eps),
            ErgoResidual(h),
        )
        self.ffn_norm = ErgoRMSNorm(h, eps)
        self.feed_forward = _make_feed_forward(
            config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("feed_forward", prefix),
        )
        self.post_ffn_norm, self.post_ffn_residual = (
            ErgoRMSNorm(h, eps),
            ErgoResidual(h),
        )

    def forward(
        self,
        res: torch.Tensor,
        attn_in: torch.Tensor,
        *,
        next_norm: ErgoRMSNorm,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        res, ffn_in = _blend_branch(
            self.attention(attn_in, positions=positions, forward_batch=forward_batch),
            res,
            branch_norm=self.post_attention_norm,
            blend=self.post_attention_residual,
            next_norm=self.ffn_norm,
        )
        return _blend_branch(
            self.feed_forward(ffn_in, forward_batch),
            res,
            branch_norm=self.post_ffn_norm,
            blend=self.post_ffn_residual,
            next_norm=next_norm,
        )


class ErgoAttention(nn.Module):
    def __init__(self, c: ErgoConfig, *, layer_id: int, prefix: str) -> None:
        super().__init__()
        self.head_dim = c.head_dim
        is_local = (layer_id + 1) % c.global_attention_every_n_layers != 0
        self.wqkv = QKVParallelLinear(
            c.hidden_size,
            c.head_dim,
            c.num_attention_heads,
            c.num_key_value_heads,
            bias=False,
            prefix=add_prefix("wqkv", prefix),
            parallel_group="attn_tp",
        )
        self.wo = RowParallelLinear(
            c.num_attention_heads * c.head_dim,
            c.hidden_size,
            bias=False,
            prefix=add_prefix("wo", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )
        self.q_norm = ErgoRMSNorm(c.head_dim, c.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(c.head_dim, c.rms_norm_eps)
        self.rotary_emb = (
            get_rope(
                c.head_dim,
                rotary_dim=c.head_dim,
                max_position=c.max_position_embeddings,
                base=c.rope_theta,
                is_neox_style=False,
            )
            if is_local
            else None
        )
        scale = c.head_dim**-0.5 * (
            c.global_attention_scale
            if not is_local and c.global_attention_scale is not None
            else 1.0
        )
        self.attn = RadixAttention(
            self.wqkv.num_heads,
            c.head_dim,
            scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=c.local_attention_window - 1 if is_local else -1,
            prefix=add_prefix("attn", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        # Idle DP ranks run empty batches, which RoPE cannot reshape.
        if hidden_states.shape[0] == 0:
            return hidden_states
        qkv, _ = self.wqkv(hidden_states)
        q_size, kv_size = self.wqkv.q_proj_shard_size, self.wqkv.kv_proj_shard_size
        q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
        q = self._norm_heads(q, self.q_norm)
        k = self._norm_heads(k, self.k_norm)
        if self.rotary_emb is not None:
            q, k = self.rotary_emb(positions, q, k)
        output, _ = self.wo(self.attn(q, k, v, forward_batch))
        return output

    def _norm_heads(self, heads: torch.Tensor, norm: ErgoRMSNorm) -> torch.Tensor:
        rows = heads.contiguous().view(-1, self.head_dim)
        return _rms_norm_rows_(rows, norm.weight, norm.eps).view(heads.shape)


class ErgoSwiGLUFeedForward(nn.Module):
    def __init__(self, config: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        self.up_gate = MergedColumnParallelLinear(
            config.hidden_size,
            [config.intermediate_size] * 2,
            bias=False,
            prefix=add_prefix("up_gate", prefix),
            parallel_group="attn_tp",
        )
        self.down = RowParallelLinear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        up, gate = self.up_gate(hidden_states)[0].chunk(2, dim=-1)
        return self.down(up * F.silu(gate))[0]


class ErgoReluSquaredFeedForward(nn.Module):
    def __init__(self, config: ErgoConfig, *, prefix: str) -> None:
        super().__init__()
        self.up = ColumnParallelLinear(
            config.hidden_size,
            config.first_dense_intermediate_size,
            bias=False,
            prefix=add_prefix("up", prefix),
            parallel_group="attn_tp",
        )
        self.down = RowParallelLinear(
            config.first_dense_intermediate_size,
            config.hidden_size,
            bias=False,
            prefix=add_prefix("down", prefix),
            parallel_group="attn_tp",
            use_dp_attention_reduce=True,
        )

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        return self.down(relu2(self.up(hidden_states)[0], fast_math=False))[0]


class ErgoMoEFeedForward(nn.Module):
    def __init__(
        self,
        c: ErgoConfig,
        *,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        p = get_parallel()
        # Per-expert norm precedes route reduction, so experts cannot shard across TP.
        if p.moe_tp_size != 1:
            raise ValueError("Ergo MoE requires --ep-size equal to --tp-size")
        h, n_exp = c.hidden_size, c.num_experts
        self.rms_norm_eps, self.attn_tp_size, self.attn_tp_rank = (
            c.rms_norm_eps,
            p.attn_tp_size,
            p.attn_tp_rank,
        )
        num_local = n_exp // p.moe_ep_size
        self.first_local_expert_id = p.moe_ep_rank * num_local
        self.end_local_expert_id = self.first_local_expert_id + num_local
        self.gate_kernel = nn.Parameter(torch.empty(n_exp, h, dtype=torch.bfloat16))
        self.router_bias = nn.Parameter(torch.empty(n_exp, dtype=torch.float32))
        self.topk_router = TopK(
            top_k=c.num_experts_per_tok,
            layer_id=layer_id,
            renormalize=True,
            scoring_func="sigmoid",
            correction_bias=self.router_bias,
            routed_scaling_factor=c.moe_routed_scaling_factor,
            apply_routed_scaling_factor_on_output=True,
            output_format=TopKOutputFormat.STANDARD,
        )
        self.quantize_experts_on_load = _quantizes_experts_on_load(quant_config)
        self.experts = FusedMoE(
            num_experts=n_exp,
            top_k=c.num_experts_per_tok,
            hidden_size=h,
            intermediate_size=c.moe_intermediate_size,
            layer_id=layer_id,
            quant_config=_as_serialized_mxfp8(quant_config)
            if self.quantize_experts_on_load
            else quant_config,
            prefix=add_prefix("experts", prefix),
            activation="relu2",
            is_gated=False,
            inplace=False,
            no_combine=True,
        )
        self.expert_output_norm = ErgoNormScale((n_exp, h))
        shard_shared = p.enable_shared_experts_attn_tp and self.attn_tp_size > 1
        s_grp = "attn_tp" if shard_shared else "replicated"
        self.shared_up_proj = ColumnParallelLinear(
            h,
            c.shared_intermediate_size,
            bias=False,
            prefix=add_prefix("shared_up_proj", prefix),
            parallel_group=s_grp,
        )
        self.shared_down_proj = RowParallelLinear(
            c.shared_intermediate_size,
            h,
            bias=False,
            prefix=add_prefix("shared_down_proj", prefix),
            parallel_group=s_grp,
            use_dp_attention_reduce=shard_shared,
        )
        self.shared_expert_output_norm = ErgoNormScale((h,))

    def forward(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        shared, _ = self.shared_up_proj(hidden_states)
        shared, _ = self.shared_down_proj(relu2(shared, fast_math=False))
        if self.attn_tp_size == 1:
            routed = self._run_routed_experts(hidden_states)
        else:
            num_tokens = hidden_states.shape[0]
            q, rem = divmod(num_tokens, self.attn_tp_size)
            # Match tensor_split so DeepEP v2 shards differ by at most one row.
            routed_slice = self._run_routed_experts(
                hidden_states.tensor_split(self.attn_tp_size)[self.attn_tp_rank]
            )
            if num_tokens == 0:
                routed = routed_slice
            elif rem == 0:
                routed = get_parallel().attn_tp_group.all_gather(routed_slice, dim=0)
            else:
                slice_size, h = q + 1, routed_slice.shape[-1]
                if routed_slice.shape[0] == slice_size:
                    padded = routed_slice
                else:
                    padded = routed_slice.new_zeros((slice_size, h))
                    padded[: routed_slice.shape[0]] = routed_slice
                g = (
                    get_parallel()
                    .attn_tp_group.all_gather(padded, dim=0)
                    .view(self.attn_tp_size, slice_size, h)
                )
                head = g[:rem].reshape(-1, h)
                routed = (
                    head if q == 0 else torch.cat((head, g[rem:, :q].reshape(-1, h)), 0)
                )
        shared_normed = _rms_norm_rows_(
            shared, self.shared_expert_output_norm.scale, self.rms_norm_eps
        )
        return (routed.float() + shared_normed.float()).to(hidden_states.dtype)

    def _run_routed_experts(self, x: torch.Tensor) -> torch.Tensor:
        topk_out = self.topk_router(x, F.linear(x.float(), self.gate_kernel.float()))
        disp = self.experts.dispatcher
        d_out = disp.dispatch(hidden_states=x, topk_output=topk_out)
        routes = self.experts.run_moe_core(dispatch_output=d_out)
        return disp.combine(combine_input=self._finalize_routes(d_out, routes))

    def _finalize_routes(
        self, d_out: DispatchOutput, routes: CombineInput
    ) -> CombineInput:
        scales = self.expert_output_norm.scale[
            self.first_local_expert_id : self.end_local_expert_id
        ]
        if isinstance(routes, StandardCombineInput):
            tk = d_out.topk_output
            return StandardCombineInput(
                hidden_states=expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    tk.topk_ids.to(torch.int32),
                    tk.topk_weights.float(),
                    scales,
                    self.rms_norm_eps,
                )
            )
        assert isinstance(routes, DeepEPv2CombineInput)
        if routes.routewise_layout == RoutewiseLayout.TOKEN_TOPK:
            return DeepEPv2CombineInput(
                expert_rmsnorm_weighted_sum(
                    routes.hidden_states,
                    d_out.topk_ids.to(torch.int32),
                    routes.topk_weights.float(),
                    scales,
                    self.rms_norm_eps,
                ),
                routes.topk_weights,
            )
        expert_rmsnorm_masked_inplace(
            routes.hidden_states,
            d_out.psum_num_recv_tokens_per_expert,
            scales,
            self.rms_norm_eps,
            alignment=d_out.expert_alignment,
            token_programs=min(32, max(8, -(-d_out.expected_m // 32))),
            route_weights=routes.topk_weights.float(),
        )
        return DeepEPv2CombineInput(routes.hidden_states, None)


class ErgoRMSNorm(nn.Module):
    def __init__(self, normalized_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_size, dtype=torch.float32))
        self.eps = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(
            hidden_states.float(), self.weight.shape, self.weight, self.eps
        )


class ErgoNormScale(nn.Module):
    def __init__(self, shape: tuple[int, ...]) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(shape, dtype=torch.float32))


class ErgoResidual(nn.Module):
    _direct_weight_update_error = (
        "ErgoResidual caches derived coefficients and requires checkpoint-format "
        "weight updates to refresh them; load_format='direct' is not supported."
    )

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))
        for buf in ("branch_coefficient", "residual_coefficient"):
            self.register_buffer(
                buf, torch.empty(hidden_size, dtype=torch.float32), persistent=False
            )

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.branch_coefficient * branch + self.residual_coefficient * residual

    def refresh_coefficients(self) -> None:
        scale = self.scale.data
        sigmoid = torch.sigmoid(scale)
        # Update in place so captured CUDA graphs keep valid buffer addresses.
        self.branch_coefficient.copy_(sigmoid)
        # Rewritten sqrt(1 - sigmoid^2) avoids cancellation at large positive scales.
        self.residual_coefficient.copy_(
            torch.where(
                scale < 1.0,
                torch.sqrt(1.0 - sigmoid * sigmoid),
                sigmoid * torch.sqrt(2.0 * torch.exp(-scale) + torch.exp(-2.0 * scale)),
            )
        )


_SHARED_EXPERT_WEIGHT_SUFFIXES = (".shared_up_proj.weight", ".shared_down_proj.weight")


def _make_feed_forward(
    config: ErgoConfig,
    *,
    layer_id: int,
    quant_config: Optional[QuantizationConfig],
    prefix: str,
) -> nn.Module:
    if not config.num_experts:
        return ErgoSwiGLUFeedForward(config, prefix=prefix)
    if layer_id < config.num_dense_blocks:
        return ErgoReluSquaredFeedForward(config, prefix=prefix)
    return ErgoMoEFeedForward(
        config, layer_id=layer_id, quant_config=quant_config, prefix=prefix
    )


def _quantizes_experts_on_load(quant_config: Optional[QuantizationConfig]) -> bool:
    return (
        isinstance(quant_config, Fp8Config)
        and quant_config.use_mxfp8
        and not quant_config.is_checkpoint_fp8_serialized
        and get_moe_runner_backend().is_deep_gemm()
    )


def _as_serialized_mxfp8(quant_config: Fp8Config) -> Fp8Config:
    serialized = copy.copy(quant_config)
    serialized.is_checkpoint_fp8_serialized = True
    return serialized


def _blend_branch(
    branch: torch.Tensor,
    res: torch.Tensor,
    *,
    branch_norm: ErgoRMSNorm,
    blend: ErgoResidual,
    next_norm: ErgoRMSNorm,
) -> tuple[torch.Tensor, torch.Tensor]:
    if branch.shape[0] == 0:
        res = blend(branch_norm(branch), res)
        return res, next_norm(res).to(branch.dtype)
    return ergo_norm_residual_norm(
        branch,
        res,
        branch_norm_weight=branch_norm.weight,
        branch_coefficient=blend.branch_coefficient,
        residual_coefficient=blend.residual_coefficient,
        next_norm_weight=next_norm.weight,
        eps=branch_norm.eps,
    )


def _rms_norm_rows_(
    rows: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    return (
        rows if rows.shape[0] == 0 else fused_rmsnorm(rows, weight, eps, inplace=True)
    )


def _checkpoint_weight_names(model: nn.Module) -> set[str]:
    names = {
        n.removesuffix(".weight") if n.endswith(_SHARED_EXPERT_WEIGHT_SUFFIXES) else n
        for n, _ in model.named_parameters()
        if ".experts." not in n
    }
    for name, mod in model.named_modules():
        if isinstance(mod, ErgoMoEFeedForward):
            names |= {f"{name}.{leaf}" for leaf in _expert_stack_params(mod)}
    return names


def _expert_stack_params(mod: ErgoMoEFeedForward) -> dict[str, nn.Parameter]:
    ex = mod.experts
    params = {"up_proj": ex.w13_weight, "down_proj": ex.w2_weight}
    if not mod.quantize_experts_on_load and ex.w13_weight.element_size() == 1:
        if isinstance(ex.quant_method, Fp8MoEMethod):
            params |= {
                "up_proj_scale": ex.w13_weight_scale_inv,
                "down_proj_scale": ex.w2_weight_scale_inv,
            }
        elif isinstance(ex.quant_method, Mxfp4MoEMethod):
            params |= {
                "up_proj_scale": ex.w13_weight_scale,
                "down_proj_scale": ex.w2_weight_scale,
            }
        elif isinstance(ex.quant_method, W4AFp8MoEMethod):
            params |= {
                "up_proj_scale": ex.w13_weight_scale_inv,
                "down_proj_scale": ex.w2_weight_scale_inv,
                "up_proj_input_scale": ex.w13_input_scale,
                "down_proj_input_scale": ex.w2_input_scale,
            }
        else:
            raise ValueError(
                f"Unsupported Ergo expert quantization: {type(ex.quant_method).__name__}"
            )
    return params


def _load_checkpoint_weight(
    mod: nn.Module, *, leaf_name: str, weight: torch.Tensor
) -> None:
    if isinstance(mod, QKVParallelLinear):
        q, k, v = weight.split(
            [
                mod.total_num_heads * mod.head_size,
                mod.total_num_kv_heads * mod.head_size,
                mod.total_num_kv_heads * mod.head_size,
            ],
            dim=0,
        )
        for sid, shard in (("q", q), ("k", k), ("v", v)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(mod, MergedColumnParallelLinear):
        for sid, shard in enumerate(weight.chunk(2, dim=0)):
            mod.weight_loader(mod.weight, shard, sid)
    elif isinstance(
        mod, (ColumnParallelLinear, RowParallelLinear, VocabParallelEmbedding)
    ):
        mod.weight_loader(mod.weight, weight)
    elif leaf_name in ("shared_up_proj", "shared_down_proj"):
        lin = getattr(mod, leaf_name)
        lin.weight_loader(lin.weight, weight.t())
    elif leaf_name == "gate_kernel":
        mod.gate_kernel.data.copy_(weight.t().to(torch.bfloat16))
    else:
        param = getattr(mod, leaf_name)
        if param.shape != weight.shape:
            raise ValueError(
                f"Ergo weight {leaf_name}: got {tuple(weight.shape)}, expected {tuple(param.shape)}"
            )
        param.data.copy_(weight)


def _split_expert_slab_name(checkpoint_name: str) -> tuple[str, int]:
    slab = re.fullmatch(r"(.+)\[(\d+):\d+\]", checkpoint_name)
    return (slab.group(1), int(slab.group(2))) if slab else (checkpoint_name, 0)


def _load_experts(
    mod: ErgoMoEFeedForward,
    *,
    leaf_name: str,
    experts: torch.Tensor,
    first_expert_id: int,
) -> range:
    param = _expert_stack_params(mod)[leaf_name]
    if not mod.quantize_experts_on_load and experts.dtype != param.dtype:
        raise ValueError(
            f"Ergo expert stack {leaf_name} is {experts.dtype}, expected {param.dtype}"
        )
    first_id = max(first_expert_id, mod.first_local_expert_id)
    end_id = min(first_expert_id + experts.shape[0], mod.end_local_expert_id)
    if first_id >= end_id:
        return range(0)
    loc_sl = slice(
        first_id - mod.first_local_expert_id, end_id - mod.first_local_expert_id
    )
    loc = experts[first_id - first_expert_id : end_id - first_expert_id]
    # Packed weights and UE8M0 scales already store the input dim last.
    # Per-expert input scales are 1-D [E] slabs and must not be transposed.
    if (
        loc.ndim == 3
        and (mod.quantize_experts_on_load or param.element_size() != 1)
    ):
        loc = loc.transpose(1, 2)
    if not mod.quantize_experts_on_load:
        param.data[loc_sl].copy_(loc)
        return range(first_id, end_id)
    scale = (
        mod.experts.w13_weight_scale_inv
        if leaf_name == "up_proj"
        else mod.experts.w2_weight_scale_inv
    )
    loc = loc.to(param.device, mod.experts.params_dtype).contiguous()
    qw, su8 = mxfp8_group_quantize(loc.view(-1, loc.shape[-1]))
    param.data[loc_sl].copy_(qw.view(loc.shape))
    scale.data[loc_sl].copy_(su8.view(scale.data[loc_sl].shape))
    return range(first_id, end_id)


EntryClass = ErgoForCausalLM
