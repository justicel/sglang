#!/usr/bin/env python3
"""End-to-end CPU test of quantize_ergo_w4afp8 on a synthetic tiny Ergo.

Builds a miniature Ergo-bf16 checkpoint (2 layers: 1 dense + 1 MoE, 8
experts, small dims) in the exact HF layout, runs the quantizer with
--random-calib --device cpu, then checks the output against the loader
contract in sglang/srt/models/ergo.py.
"""
import importlib.util
import json
import struct
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

BASE = Path("/private/var/folders/91/gg5vq1l927xff4nk6qrw_w380000gp/T/opencode/ergo-e2e")
SRC = BASE / "Ergo-tiny-bf16"
OUT = BASE / "Ergo-tiny-w4afp8"

CFG = {
    "architectures": ["ErgoForCausalLM"],
    "hidden_size": 256,
    "intermediate_size": 128,
    "first_dense_intermediate_size": 256,
    "moe_intermediate_size": 128,
    "shared_intermediate_size": 256,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 2,
    "num_dense_blocks": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "local_attention_window": 16,
    "global_attention_every_n_layers": 2,
    "rope_theta": 10000.0,
    "moe_routed_scaling_factor": 2.828,
    "moe_expert_output_rms_norm": True,
    "rms_norm_eps": 1e-6,
    "vocab_size": 512,
    "max_position_embeddings": 4096,
    "torch_dtype": "bfloat16",
    "model_type": "ergo",
}


def build_src():
    SRC.mkdir(parents=True, exist_ok=True)
    (SRC / "config.json").write_text(json.dumps(CFG))
    H, I, E, V = 256, 128, 8, 512
    tensors = {
        "tok_embeddings.weight": torch.randn(V, H, dtype=torch.float32),
        "norm.weight": torch.ones(H, dtype=torch.float32),
        "output.weight": torch.randn(V, H, dtype=torch.bfloat16),
    }
    for lid in range(2):
        p = f"layers.{lid}"
        tensors[f"{p}.attention_norm.weight"] = torch.ones(H, dtype=torch.float32)
        tensors[f"{p}.attention.q_norm.weight"] = torch.ones(64, dtype=torch.float32)
        tensors[f"{p}.attention.k_norm.weight"] = torch.ones(64, dtype=torch.float32)
        tensors[f"{p}.attention.wqkv.weight"] = torch.randn((4 + 2 + 2) * 64, H, dtype=torch.bfloat16)
        tensors[f"{p}.attention.wo.weight"] = torch.randn(H, H, dtype=torch.bfloat16)
        tensors[f"{p}.post_attention_norm.weight"] = torch.ones(H, dtype=torch.float32)
        tensors[f"{p}.post_attention_residual.scale"] = torch.randn(H, dtype=torch.float32)
        tensors[f"{p}.ffn_norm.weight"] = torch.ones(H, dtype=torch.float32)
        tensors[f"{p}.post_ffn_norm.weight"] = torch.ones(H, dtype=torch.float32)
        tensors[f"{p}.post_ffn_residual.scale"] = torch.randn(H, dtype=torch.float32)
        if lid == 0:  # dense
            tensors[f"{p}.feed_forward.up.weight"] = torch.randn(256, H, dtype=torch.bfloat16)
            tensors[f"{p}.feed_forward.down.weight"] = torch.randn(H, 256, dtype=torch.bfloat16)
        else:  # MoE
            # HF layout: up_proj [E, K=H, N=I], down_proj [E, K=I, N=H]
            tensors[f"{p}.feed_forward.up_proj"] = torch.randn(E, H, I, dtype=torch.bfloat16)
            tensors[f"{p}.feed_forward.down_proj"] = torch.randn(E, I, H, dtype=torch.bfloat16)
            tensors[f"{p}.feed_forward.gate_kernel"] = torch.randn(H, E, dtype=torch.bfloat16)
            tensors[f"{p}.feed_forward.router_bias"] = torch.randn(E, dtype=torch.float32)
            tensors[f"{p}.feed_forward.shared_up_proj"] = torch.randn(H, 256, dtype=torch.bfloat16)
            tensors[f"{p}.feed_forward.shared_down_proj"] = torch.randn(256, H, dtype=torch.bfloat16)
            tensors[f"{p}.feed_forward.expert_output_norm.scale"] = torch.ones(E, H, dtype=torch.float32)
            tensors[f"{p}.feed_forward.shared_expert_output_norm.scale"] = torch.ones(H, dtype=torch.float32)
    save_file(tensors, str(SRC / "model-00001.safetensors"))
    (SRC / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "model-00001.safetensors" for k in tensors}})
    )


def run_quantizer():
    spec = importlib.util.spec_from_file_location(
        "q", Path(__file__).parent / "python/sglang/quantize_ergo_w4afp8.py"
    )
    q = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(q)
    sys.argv = [
        "quantize",
        "--src", str(SRC),
        "--out", str(OUT),
        "--device", "cpu",
        "--random-calib",
        "--num-calib-seqs", "2",
        "--calib-seq-len", "32",
        "--verify",
    ]
    q.main()


def check_output():
    idx = json.loads((OUT / "model.safetensors.index.json").read_text())["weight_map"]
    from safetensors import safe_open

    readers = {}
    def read(name):
        shard = idx[name]
        if shard not in readers:
            readers[shard] = safe_open(OUT / shard, framework="pt", device="cpu")
        return readers[shard].get_tensor(name)

    H, I, E, G = 256, 128, 8, 128
    p = "layers.1.feed_forward"
    checks = [
        (f"{p}.up_proj", torch.int8, (E, I, H // 2)),
        (f"{p}.down_proj", torch.int8, (E, H, I // 2)),
        (f"{p}.up_proj_scale", torch.float32, (E, H // G, I)),
        (f"{p}.down_proj_scale", torch.float32, (E, I // G, H)),
        (f"{p}.up_proj_input_scale", torch.bfloat16, (E, 1)),
        (f"{p}.down_proj_input_scale", torch.bfloat16, (E,)),
        (f"{p}.gate_kernel", torch.bfloat16, (H, E)),
        ("layers.0.feed_forward.up.weight", torch.bfloat16, (256, H)),
        ("layers.1.attention.wqkv.weight", torch.bfloat16, ((4 + 2 + 2) * 64, H)),
    ]
    for name, dt, shape in checks:
        t = read(name)
        assert t.dtype == dt, (name, t.dtype, dt)
        assert tuple(t.shape) == shape, (name, tuple(t.shape), shape)
        print(f"  OK {name}: {str(t.dtype).split('.')[-1]} {tuple(t.shape)}")

    # dequant audit: up_proj expert 0 vs the bf16 source
    from safetensors import safe_open as so

    src_r = so(SRC / "model-00001.safetensors", framework="pt", device="cpu")
    w_bf16 = src_r.get_tensor(f"{p}.up_proj")[0].T.float()  # [I, H] param layout
    packed = read(f"{p}.up_proj")[0]
    scales = read(f"{p}.up_proj_scale")[0].T.contiguous()  # [I, H//G] param layout
    spec2 = importlib.util.spec_from_file_location(
        "q2", Path(__file__).parent / "python/sglang/quantize_ergo_w4afp8.py"
    )
    q2 = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(q2)
    deq = q2.dequant_int4_group(packed, scales, G)
    rel = (w_bf16 - deq).norm() / w_bf16.norm()
    assert 0.02 < rel < 0.25, rel
    print(f"  OK dequant audit rel-RMS: {rel:.4f}")

    # quantization_config
    cfg = json.loads((OUT / "config.json").read_text())
    qc = cfg["quantization_config"]
    assert qc["quant_method"] == "w4afp8"
    assert qc["group_size"] == 128
    assert "wqkv" in qc["ignored_layers"]
    print("  OK config.json quantization_config:", qc)
    print("END-TO-END QUANT TEST PASSED")


if __name__ == "__main__":
    build_src()
    run_quantizer()
    check_output()
