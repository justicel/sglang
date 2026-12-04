# SPDX-License-Identifier: Apache-2.0
"""Offline W4AFP8 quantization for Amazon Ergo checkpoints.

Converts Amazon-FMR/Ergo-bf16 (BF16 master) into a W4AFP8 checkpoint that
SGLang serves on Hopper (SM90) with ``--quantization w4afp8``:

- routed experts (256 x 63 MoE layers): INT4 group-128 symmetric weights,
  FP8 activations with static per-expert input scales calibrated on
  coding-agent-style prompts (or ``--calib-file`` JSONL with {"text": ...});
- everything else (attention, layer-0 dense FFN, shared expert, router,
  norms, embeddings, lm_head): BF16 passthrough, declared via
  ``ignored_layers`` in ``quantization_config`` so the runtime keeps them
  unquantized.

Memory-frugal by construction: the BF16 master is streamed one layer at a
time (~36 GB peak on one GPU); nothing holds the whole 2.22 TB model.

Usage (on one H200):
    python -m sglang.quantize_ergo_w4afp8 \
        --src /data/Ergo-bf16 --out /data/Ergo-w4afp8 \
        --calib-seq-len 2048

Output format contract (see sglang/srt/models/ergo.py::_load_experts):
    layers.N.feed_forward.up_proj              int8  [256, I, H//2]
    layers.N.feed_forward.down_proj            int8  [256, H, I//2]
    layers.N.feed_forward.up_proj_scale        fp32  [256, H//128, I]
    layers.N.feed_forward.down_proj_scale      fp32  [256, I//128, H]
    layers.N.feed_forward.up_proj_input_scale  bf16  [256, 1]
    layers.N.feed_forward.down_proj_input_scale bf16 [256]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

FP8_MAX = torch.finfo(torch.float8_e4m3fn).max

_DTYPES = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "F64": torch.float64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "I32": torch.int32,
    "I64": torch.int64,
    "BOOL": torch.bool,
}

# Boundary-matched (see _module_path_match): keep every non-expert linear
# in BF16; only the routed expert stacks are quantized.
DEFAULT_IGNORED_LAYERS = [
    "wqkv",
    "wo",
    "up",  # layer-0 dense FFN (boundary match; never *_proj expert stacks)
    "down",
    "shared_up_proj",
    "shared_down_proj",
]

DEFAULT_CALIB_PROMPTS = [
    "You are a coding agent. Read the repository, find the root cause of the bug, "
    "and produce a minimal patch with tests.",
    "Refactor this module to remove global state. Keep the public API stable and "
    "update the affected call sites.",
    "Write a failing test that reproduces this race condition, then fix the "
    "scheduler so the test passes reliably.",
    "Review this diff for correctness, security, and performance. List concrete "
    "issues with file and line references.",
    "Implement the missing endpoint: validate the request against the schema, "
    "write to the database inside a transaction, and return the updated resource.",
    "The deployment rolls back with an OOM during weight loading. Analyze the "
    "memory profile and propose a fix with capacity math.",
    "Translate this SQL query into an efficient streaming implementation and "
    "explain the tradeoffs for large datasets.",
    "Given this stack trace and the source, identify the exact line where the "
    "invariant is broken and write a regression test.",
]


# ---------------------------------------------------------------------------
# Checkpoint introspection
# ---------------------------------------------------------------------------


def load_index(src: Path) -> dict:
    index_path = src / "model.safetensors.index.json"
    if index_path.exists():
        return json.loads(index_path.read_text())
    # single-shard checkpoint
    import struct

    with open(src / "model.safetensors", "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hlen))
    return {
        "weight_map": {
            k: "model.safetensors" for k in header if k != "__metadata__"
        }
    }


def group_by_layer(weight_map: dict, num_layers: int) -> dict:
    groups: dict = {i: [] for i in range(num_layers)}
    groups[None] = []
    for name in weight_map:
        if name.startswith("layers."):
            groups[int(name.split(".")[1])].append(name)
        else:
            groups[None].append(name)
    return groups


class ShardReader:
    def __init__(self, src: Path, weight_map: dict, cache: int = 4):
        self.src = src
        self.weight_map = weight_map
        self._open: dict = {}

    def read(self, name: str) -> torch.Tensor:
        shard = self.weight_map[name]
        if shard not in self._open:
            from safetensors import safe_open

            if len(self._open) >= 4:
                self._open.clear()
            self._open[shard] = safe_open(
                self.src / shard, framework="pt", device="cpu"
            )
        return self._open[shard].get_tensor(name)


class RemoteShardReader:
    """Reads safetensors tensors over HTTP range requests.

    Lets the quantizer stream the 2.22 TB Ergo-bf16 master from the
    Hugging Face hub without materializing it locally (the node's free
    NVMe is smaller than the checkpoint). ``base`` is either an
    https URL to the repo's resolve/main endpoint or a local path.
    """

    def __init__(self, base: str, weight_map: dict, token: str | None = None):
        self.base = base.rstrip("/")
        self.weight_map = weight_map
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._meta: dict = {}  # shard -> {name: (dtype, shape, [start, end])}

    def _shard_meta(self, shard: str) -> dict:
        if shard not in self._meta:
            import struct
            import urllib.request

            url = f"{self.base}/{shard}"
            req = urllib.request.Request(url, headers={**self.headers, "Range": "bytes=0-7"})
            with urllib.request.urlopen(req) as r:
                hlen = struct.unpack("<Q", r.read(8))[0]
            req = urllib.request.Request(
                url, headers={**self.headers, "Range": f"bytes=8-{8 + hlen - 1}"}
            )
            with urllib.request.urlopen(req) as r:
                header = json.loads(r.read(hlen))
            # data_offsets in the header are relative to the start of the
            # data section (after the 8-byte length prefix + header).
            data_base = 8 + hlen
            out = {}
            for k, v in header.items():
                if k == "__metadata__":
                    continue
                v = dict(v)
                v["data_offsets"] = [v["data_offsets"][0] + data_base, v["data_offsets"][1] + data_base]
                out[k] = v
            self._meta[shard] = out
        return self._meta[shard]

    def read(self, name: str) -> torch.Tensor:
        import concurrent.futures
        import urllib.request

        shard = self.weight_map[name]
        meta = self._shard_meta(shard)[name]
        dtype, shape, (start, end) = meta["dtype"], meta["shape"], meta["data_offsets"]
        url = f"{self.base}/{shard}"
        nbytes = end - start
        torch_dtype = _DTYPES.get(dtype)
        if torch_dtype is None:
            raise ValueError(f"unsupported safetensors dtype {dtype!r}")

        def fetch(lo: int, hi: int) -> bytes:
            req = urllib.request.Request(
                url, headers={**self.headers, "Range": f"bytes={lo}-{hi - 1}"}
            )
            with urllib.request.urlopen(req) as r:
                return r.read()

        # Parallel chunked fetch: a single range GET on one 8 GB expert slab
        # is TCP-throughput-bound (~60 MB/s); 8 concurrent chunks multiply
        # the effective rate against the HF CDN.
        if nbytes > 512 * 1024 * 1024:
            nchunks = min(16, max(2, nbytes // (256 * 1024 * 1024)))
            step = (nbytes + nchunks - 1) // nchunks
            bounds = [(start + i * step, min(start + (i + 1) * step, end)) for i in range(nchunks)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=nchunks) as ex:
                parts = list(ex.map(lambda b: fetch(b[0], b[1]), bounds))
            data = b"".join(parts)
        else:
            data = fetch(start, end)
        return torch.frombuffer(bytearray(data), dtype=torch_dtype).reshape(shape)


# ---------------------------------------------------------------------------
# BF16 reference forward (calibration only: statistically faithful, not
# bit-exact to the SGLang kernels)
# ---------------------------------------------------------------------------


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), weight.shape, weight.float(), eps)


def blend(branch: torch.Tensor, res: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    s = scale.float()
    sig = torch.sigmoid(s)
    comp = torch.where(
        s < 1.0,
        torch.sqrt((1.0 - sig * sig).clamp(min=0.0)),
        sig
        * torch.sqrt(
            (2.0 * torch.exp(-s) + torch.exp(-2 * s)).clamp(min=0.0)
        ),
    )
    return sig * branch.float() + comp * res.float()


class ErgoReference:
    def __init__(self, cfg: dict, device: str):
        self.c = cfg
        self.device = device
        self.eps = cfg["rms_norm_eps"]
        self.window = cfg["local_attention_window"]
        self.every_n = cfg["global_attention_every_n_layers"]
        self.theta = cfg["rope_theta"]
        self.head_dim = cfg["head_dim"]
        self.n_heads = cfg["num_attention_heads"]
        self.n_kv = cfg["num_key_value_heads"]

    def _rope_gptj(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        d = self.head_dim
        inv = 1.0 / (
            self.theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)
        )
        freqs = positions.float()[:, None] * inv[None, :]
        cos, sin = freqs.cos(), freqs.sin()
        x1 = x.float().view(*x.shape[:-1], d // 2, 2)
        r1, r2 = x1[..., 0], x1[..., 1]
        o1 = r1 * cos[:, None, :] - r2 * sin[:, None, :]
        o2 = r1 * sin[:, None, :] + r2 * cos[:, None, :]
        return torch.stack((o1, o2), dim=-1).view(*x.shape).to(x.dtype)

    def attention(self, t: dict, lid: int, x: torch.Tensor) -> torch.Tensor:
        """x: [T, H] for ONE sequence (no cross-sequence attention)."""
        T, D, Nh, Nkv = x.shape[0], self.head_dim, self.n_heads, self.n_kv
        qkv = x @ t["attention.wqkv.weight"].to(x.device, torch.bfloat16).T
        q = qkv[:, : Nh * D].view(T, Nh, D)
        k = qkv[:, Nh * D : Nh * D + Nkv * D].view(T, Nkv, D)
        v = qkv[:, Nh * D + Nkv * D :].view(T, Nkv, D)
        q = rms_norm_fp32(
            q.reshape(-1, D), t["attention.q_norm.weight"].to(x.device), self.eps
        ).view(T, Nh, D)
        k = rms_norm_fp32(
            k.reshape(-1, D), t["attention.k_norm.weight"].to(x.device), self.eps
        ).view(T, Nkv, D)
        idx = torch.arange(T, device=x.device)
        mask = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
        if (lid + 1) % self.every_n != 0:  # local layer: RoPE + SWA window
            q, k = self._rope_gptj(q, idx), self._rope_gptj(k, idx)
            mask &= (idx[None, :] - idx[:, None]) < self.window
        rep = Nh // Nkv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        att = torch.einsum("thd,shd->hts", q.float(), k.float()) / math.sqrt(D)
        att = att.masked_fill(~mask[None], float("-inf")).softmax(-1)
        o = torch.einsum("hts,shd->thd", att.to(v.dtype), v).reshape(T, Nh * D)
        return o @ t["attention.wo.weight"].to(x.device, torch.bfloat16).T

    def dense_ffn(self, t: dict, x: torch.Tensor) -> torch.Tensor:
        # HF Linear layout [out, in]
        up = x @ t["feed_forward.up.weight"].to(x.device, torch.bfloat16).T
        act = torch.clamp(up.float(), min=0.0) ** 2
        return act.to(torch.bfloat16) @ t["feed_forward.down.weight"].to(
            x.device, torch.bfloat16
        ).T

    def moe_forward(self, t: dict, x: torch.Tensor) -> tuple:
        """BF16 MoE forward; also returns per-expert amax of the layer input
        and the relu^2 intermediate for the static FP8 input scales."""
        c = self.c
        topk, E = c["num_experts_per_tok"], c["num_experts"]
        dev = x.device
        gate = t["feed_forward.gate_kernel"].to(dev, torch.bfloat16).float()
        logits = x.float() @ gate
        bias = t["feed_forward.router_bias"].to(dev).float()
        scores = torch.sigmoid(logits)
        top = (scores + bias[None, :]).topk(topk, dim=-1).indices  # [T, topk]
        w = scores.gather(-1, top)
        w = w / w.sum(-1, keepdim=True).clamp(min=1e-6)

        T = x.shape[0]
        up_w = t["feed_forward.up_proj"].to(dev, torch.bfloat16)  # [E, H, I]
        down_w = t["feed_forward.down_proj"].to(dev, torch.bfloat16)  # [E, I, H]

        flat_e = top.reshape(-1)  # [T*topk]
        rows_for_expert = [None] * E
        in_amax = torch.zeros(E, device=dev)
        mid_amax = torch.zeros(E, device=dev)
        y = torch.empty(T * topk, x.shape[1], device=dev, dtype=torch.float32)

        xs_all = x.repeat_interleave(topk, dim=0).float()  # [T*topk, H]
        in_amax.scatter_reduce_(
            0, flat_e, xs_all.abs().amax(-1), reduce="amax", include_self=True
        )

        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        boundaries = torch.searchsorted(
            sorted_e, torch.arange(E + 1, device=dev)
        )
        for e in range(E):
            lo, hi = int(boundaries[e]), int(boundaries[e + 1])
            if lo == hi:
                continue
            sel = order[lo:hi]
            xe = xs_all[sel].to(torch.bfloat16)
            # HF expert layout is (in, out): up_w[e] [H, I], down_w[e] [I, H]
            c1 = xe @ up_w[e]  # [n, I]
            h1 = torch.clamp(c1.float(), min=0.0) ** 2
            mid_amax[e] = h1.abs().amax()
            y[sel] = (h1.to(torch.bfloat16) @ down_w[e]).float()

        norm_scale = t["feed_forward.expert_output_norm.scale"].to(dev)  # [E, H]
        y3 = y.view(T, topk, -1)
        rms = y3 * torch.rsqrt((y3 * y3).mean(-1, keepdim=True) + self.eps)
        routed = (rms * norm_scale[top] * w[..., None]).sum(1)
        routed = routed * c["moe_routed_scaling_factor"]

        # shared expert: HF layout is (in, out) — no transpose
        sh_up = x @ t["feed_forward.shared_up_proj"].to(dev, torch.bfloat16)
        sh_act = torch.clamp(sh_up.float(), min=0.0) ** 2
        sh_out = sh_act.to(torch.bfloat16) @ t["feed_forward.shared_down_proj"].to(
            dev, torch.bfloat16
        )
        sh_norm = rms_norm_fp32(
            sh_out,
            t["feed_forward.shared_expert_output_norm.scale"].to(dev),
            self.eps,
        )
        return (routed + sh_norm).to(x.dtype), (in_amax, mid_amax)

    def layer_forward(
        self, t: dict, lid: int, res, hidden, next_norm_w, seq_len: int
    ):
        dev = hidden.device
        # Attention runs per sequence (no cross-sequence attention).
        attn_out = torch.empty_like(hidden, dtype=torch.bfloat16)
        for s in range(hidden.shape[0] // seq_len):
            xs = hidden[s * seq_len : (s + 1) * seq_len]
            attn_out[s * seq_len : (s + 1) * seq_len] = self.attention(t, lid, xs)
        branch = attn_out
        branch = rms_norm_fp32(branch, t["post_attention_norm.weight"].to(dev), self.eps)
        res = blend(branch, res, t["post_attention_residual.scale"].to(dev))
        ffn_in = rms_norm_fp32(res, t["ffn_norm.weight"].to(dev), self.eps).to(
            torch.bfloat16
        )
        if "feed_forward.up_proj" in t:
            ff_out, stats = self.moe_forward(t, ffn_in)
        else:
            ff_out, stats = self.dense_ffn(t, ffn_in), None
        branch2 = rms_norm_fp32(ff_out, t["post_ffn_norm.weight"].to(dev), self.eps)
        res = blend(branch2, res, t["post_ffn_residual.scale"].to(dev))
        next_hidden = rms_norm_fp32(res, next_norm_w.to(dev), self.eps).to(
            torch.bfloat16
        )
        return res, next_hidden, ffn_in, stats


# ---------------------------------------------------------------------------
# INT4 group quantization
# ---------------------------------------------------------------------------


def quant_int4_group(w: torch.Tensor, group_size: int = 128):
    """Symmetric INT4 along the last dim.

    w: [N, K] fp32 on GPU -> packed int8 [N, K//2], scales fp32 [N, K//g].
    """
    n, k = w.shape
    g = k // group_size
    wg = w.reshape(n, g, group_size)
    amax = wg.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 7.0).clamp(min=1e-8)
    q = torch.round(wg / scale).clamp_(-8, 7).to(torch.int8).reshape(n, k)
    packed = (q[:, 1::2] << 4) | (q[:, 0::2] & 0x0F)
    return packed.contiguous(), scale.reshape(n, g).float()


def dequant_int4_group(packed: torch.Tensor, scales: torch.Tensor, group_size=128):
    lo = (packed & 0x0F).to(torch.int8)
    lo = torch.where(lo > 7, lo - 16, lo)
    hi = (packed >> 4).to(torch.int8)
    hi = torch.where(hi > 7, hi - 16, hi)
    q = torch.stack((lo, hi), dim=-1).reshape(packed.shape[0], -1)
    g = q.shape[1] // group_size
    return (
        q.reshape(q.shape[0], g, group_size).float() * scales.unsqueeze(-1)
    ).reshape(q.shape)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def tokenize_calib(args, tok_src: str, vocab_size: int) -> torch.Tensor:
    if args.random_calib:
        g = torch.Generator().manual_seed(1234)
        return torch.randint(
            100,
            max(200, vocab_size),
            (args.num_calib_seqs, args.calib_seq_len),
            generator=g,
        ) % vocab_size
    from sglang.srt.hf_transformers.tokenizer import get_tokenizer

    tok = get_tokenizer(tok_src, tokenizer_mode="auto", trust_remote_code=True)
    texts = DEFAULT_CALIB_PROMPTS
    if args.calib_file:
        texts = [
            json.loads(line)["text"]
            for line in Path(args.calib_file).read_text().splitlines()
            if line.strip()
        ]
    # Concatenate every prompt's real tokens into one corpus, then chunk it
    # into calibration sequences of the requested length. Short prompts
    # encode to 18-27 tokens each, so per-prompt length gates are useless.
    corpus: list[int] = []
    for t in texts:
        enc = None
        for encoder in (
            lambda s: tok.encode(s),
            lambda s: tok(s)["input_ids"],
            lambda s: tok(s, add_special_tokens=True)["input_ids"],
        ):
            try:
                enc = encoder(t)
                if enc and len(enc) >= 8:
                    break
            except Exception:
                enc = None
        print(f"[calib] {len(enc) if enc else 0} tokens for {t[:48]!r}")
        if enc and len(enc) >= 8:
            corpus.extend(enc)
    need = args.num_calib_seqs * args.calib_seq_len
    if len(corpus) < need:
        if len(corpus) < 64:
            print(
                "[calib] WARNING: tokenizer produced too few tokens; falling "
                "back to RANDOM token ids. Fine for a first boot; rerun with "
                "--calib-file and a working tokenizer for quality calibration."
            )
            g = torch.Generator().manual_seed(1234)
            return torch.randint(
                100,
                max(200, vocab_size),
                (args.num_calib_seqs, args.calib_seq_len),
                generator=g,
            ) % vocab_size
        corpus = (corpus * (need // len(corpus) + 1))[:need]
    corpus = corpus[:need]
    return torch.tensor(corpus, dtype=torch.long).view(
        args.num_calib_seqs, args.calib_seq_len
    )


def main():
    ap = argparse.ArgumentParser(
        description="Quantize Amazon Ergo BF16 to W4AFP8 (SGLang / Hopper)."
    )
    ap.add_argument("--src", required=True, help="local checkpoint dir, or https://.../resolve/main URL of a remote safetensors checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None, help="tokenizer source (HF repo id or local dir); default: --src when local, Amazon-FMR/Ergo-bf16 when remote")
    ap.add_argument("--hf-token", default=None, help="HF access token for remote reads (or env HF_TOKEN)")
    ap.add_argument("--calib-file", default=None)
    ap.add_argument(
        "--random-calib",
        action="store_true",
        help="skip the tokenizer; use random token ids (smoke tests only)",
    )
    ap.add_argument("--num-calib-seqs", type=int, default=8)
    ap.add_argument("--calib-seq-len", type=int, default=2048)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--group-size", type=int, default=128)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = args.device
    remote = args.src.startswith("http")
    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    def fetch_json(url: str) -> dict:
        import urllib.request

        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {hf_token}"} if hf_token else {})
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    if remote:
        index = fetch_json(f"{args.src}/model.safetensors.index.json")
        cfg = fetch_json(f"{args.src}/config.json")
        reader = RemoteShardReader(args.src, index["weight_map"], token=hf_token)
        tok_src = args.tokenizer or "Amazon-FMR/Ergo-bf16"
    else:
        cfg = json.loads((src / "config.json").read_text())
        index = load_index(src)
        reader = ShardReader(src, index["weight_map"])
        tok_src = args.tokenizer or str(src)
    L = cfg["num_hidden_layers"]
    groups = group_by_layer(index["weight_map"], L)

    # --- non-tensor files + patched config
    if remote:
        # The hub API lists them; fetch each with the (optional) token.
        import urllib.request

        repo_api = args.src.split("/resolve/main")[0]
        # huggingface.co/<repo>/resolve/main -> huggingface.co/api/models/<repo>
        api_url = repo_api.replace("https://huggingface.co/", "https://huggingface.co/api/models/")
        siblings = fetch_json(api_url).get("siblings", [])
        small = [
            s2["rfilename"]
            for s2 in siblings
            if not s2["rfilename"].endswith(".safetensors")
            and "index" not in s2["rfilename"]
            and not s2["rfilename"].startswith("assets/")
        ]
        for rel in small:
            req = urllib.request.Request(
                f"{args.src}/{rel}",
                headers={"Authorization": f"Bearer {hf_token}"} if hf_token else {},
            )
            with urllib.request.urlopen(req) as r:
                (out / rel).write_bytes(r.read())
            print(f"  fetched {rel}")
    else:
        for f in src.iterdir():
            if f.suffix == ".safetensors" or f.name == "model.safetensors.index.json":
                continue
            if f.is_file():
                shutil.copy(f, out / f.name)
    out_cfg = dict(cfg)
    out_cfg["quantization_config"] = {
        "quant_method": "w4afp8",
        "group_size": args.group_size,
        "moe_activation_scheme": "static",
        "ignored_layers": DEFAULT_IGNORED_LAYERS,
    }
    (out / "config.json").write_text(json.dumps(out_cfg, indent=2))

    calib_ids = tokenize_calib(args, tok_src, cfg["vocab_size"])
    S, T = calib_ids.shape
    print(f"calibration: {S} sequences x {T} tokens")

    ref = ErgoReference(cfg, dev)
    weight_map_out: dict = {}
    total_bytes = 0
    shard_n = 0

    def write_shard(tensors: dict):
        nonlocal shard_n, total_bytes
        shard_n += 1
        name = f"model-{shard_n:05d}.safetensors"
        cpu = {k: (v.cpu() if v.is_cuda else v) for k, v in tensors.items()}
        save_file(cpu, str(out / name))
        weight_map_out.update({k: name for k in cpu})
        total_bytes += sum(v.numel() * v.element_size() for v in cpu.values())
        print(f"  wrote {name} ({len(cpu)} tensors)")

    # --- embeddings + final norm
    misc = {n: reader.read(n) for n in sorted(groups[None])}
    emb = misc.pop("tok_embeddings.weight").to(dev)  # [V, H] fp32
    res = emb[calib_ids.reshape(-1)].float()  # [S*T, H]
    final_norm_w = misc.pop("norm.weight").to(dev)
    # Initial hidden = layer 0's own attention_norm (ErgoModel.forward).
    hidden = rms_norm_fp32(
        res, reader.read("layers.0.attention_norm.weight").to(dev), cfg["rms_norm_eps"]
    ).to(torch.bfloat16)
    write_shard(
        {"tok_embeddings.weight": emb.cpu(), "norm.weight": final_norm_w.cpu()}
    )
    del emb
    for k, v in misc.items():  # output.weight etc.
        write_shard({k: v.contiguous()})

    # --- per-layer: calibrate (bf16 forward) -> quantize experts -> write
    next_norm_w = (
        reader.read("layers.1.attention_norm.weight").to(dev)
        if L > 1
        else final_norm_w
    )

    for lid in range(L):
        print(f"layer {lid}")
        t = {
            ".".join(n.split(".")[2:]): reader.read(n)
            for n in sorted(groups[lid])
        }  # layers.N.foo.bar -> foo.bar

        res, hidden, ffn_in, stats = ref.layer_forward(
            t, lid, res, hidden, next_norm_w, T
        )
        # prefetch next layer's attention_norm (final norm for the last layer)
        if lid + 1 < L:
            next_norm_w = reader.read(
                f"layers.{lid + 1}.attention_norm.weight"
            ).to(dev)
        else:
            next_norm_w = final_norm_w

        out_layer: dict = {}
        for k, v in t.items():
            if k.startswith("feed_forward.up_proj") or k.startswith(
                "feed_forward.down_proj"
            ):
                continue
            out_layer[f"layers.{lid}.{k}"] = v.contiguous()

        if "feed_forward.up_proj" in t:
            E, H, I = (
                cfg["num_experts"],
                cfg["hidden_size"],
                cfg["moe_intermediate_size"],
            )
            up_bf16 = t["feed_forward.up_proj"].to(dev, torch.bfloat16)  # [E, H, I]
            down_bf16 = t["feed_forward.down_proj"].to(dev, torch.bfloat16)  # [E, I, H]
            in_amax, mid_amax = stats

            # Per-expert quantization from the bf16 stacks keeps the GPU
            # peak near 2x34 GB (bf16) + one fp32 expert slice, instead of
            # ~136 GB for whole-stack fp32 upcasts (OOMed at 140 GB).
            packed_up, scale_up, packed_down, scale_down = [], [], [], []
            for e in range(E):
                # up: HF [H, I] -> param [N=I, K=H], groups along H
                p_up, s_up = quant_int4_group(up_bf16[e].T.float(), args.group_size)
                packed_up.append(p_up)
                scale_up.append(s_up)
                p_dn, s_dn = quant_int4_group(down_bf16[e].T.float(), args.group_size)
                packed_down.append(p_dn)
                scale_down.append(s_dn)
            out_layer[f"layers.{lid}.feed_forward.up_proj"] = torch.stack(
                packed_up
            ).contiguous()  # int8 [E, I, H//2]
            out_layer[f"layers.{lid}.feed_forward.down_proj"] = torch.stack(
                packed_down
            ).contiguous()  # int8 [E, H, I//2]
            # checkpoint slabs store the transposed (input-group-major) layout
            out_layer[f"layers.{lid}.feed_forward.up_proj_scale"] = torch.stack(
                scale_up
            ).transpose(1, 2).contiguous()  # fp32 [E, H//g, I]
            out_layer[f"layers.{lid}.feed_forward.down_proj_scale"] = torch.stack(
                scale_down
            ).transpose(1, 2).contiguous()  # fp32 [E, I//g, H]
            out_layer[
                f"layers.{lid}.feed_forward.up_proj_input_scale"
            ] = (in_amax / FP8_MAX).clamp(min=1e-12).reshape(E, 1).to(torch.bfloat16)
            out_layer[
                f"layers.{lid}.feed_forward.down_proj_input_scale"
            ] = (mid_amax / FP8_MAX).clamp(min=1e-12).to(torch.bfloat16)

            if args.verify:
                e = 0
                w_ref = up_bf16[e].T.float()
                w_deq = dequant_int4_group(packed_up[e], scale_up[e], args.group_size)
                rel = (w_ref - w_deq).norm() / w_ref.norm()
                print(f"  layer {lid} expert 0 up rel-RMS residual: {rel:.4f}")
            del up_bf16, down_bf16
        else:
            print("  dense layer (passthrough)")

        write_shard(out_layer)
        del t, out_layer
        torch.cuda.empty_cache()

    total = shard_n
    index_out = {
        "metadata": {"total_size": total_bytes},
        "weight_map": weight_map_out,
    }
    (out / "model.safetensors.index.json").write_text(json.dumps(index_out, indent=2))
    print(f"done: {shard_n} shards, {total_bytes / 1e9:.1f} GB -> {out}")


if __name__ == "__main__":
    main()
