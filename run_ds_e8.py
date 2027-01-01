"""
8x RTX A4000 Distributed Live Inference & Benchmark Runtime for DeepSeek-V4.1-Flash-1214 (E8 2-bit).

Loads the ~186 GB E8-compressed checkpoint (26.1 GB 1.0625-bit Engram + 148 GB E8S 2.125-bit MoE +
11.8 GB lossless FP8/BF16 backbone) across 8 GPUs via `torchrun --nproc_per_node=8`:
  - 48 local MoE experts per layer per GPU (25 layers permanently in VRAM = ~11.3 GB/GPU,
    15 layers in pinned CPU RAM = ~6.8 GB/GPU, streamed on-demand for only the ~0.75 active experts/tok!)
  - Shared OS page-cache mmap for 2x 13.06 GB 1.0625-bit Engram tables (0 GPU VRAM, <0.1 ms lookup!)
  - Exact lossless FP8/BF16 MLA + Sparse Indexer + Hyper-Connections + Shared Experts (~2.5 GB/GPU)
  - Zero TileLang dependency (pure PyTorch + fused Triton E8S 2-bit decode matvec kernel!)

Usage:
  torchrun --nproc_per_node=8 run_ds_e8.py --model-dir ~/deepseek_e8/dsv41_e8_2bit --mode demo
  torchrun --nproc_per_node=8 run_ds_e8.py --model-dir ~/deepseek_e8/dsv41_e8_2bit --mode ppl --ppl-tokens 4096
"""

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
from tokenizers import Tokenizer

from ds_e8_codec import build_e8s_tables, build_h8_codewords, dequant_mxfp8_block2d, fwht_block_last_dim
from ds_kernels import (
    act_quant,
    build_engram_e8_lut,
    e8s_1p5bit_linear_rot,
    e8s_2bit_linear_rot,
    fp4_act_quant,
    fp8_linear,
    hc_split_sinkhorn,
    sparse_attn,
)
from ds_nvrtc import CudaModule, DSE8CudaKernels
from ds_leech24_kernels import DSL24SCudaKernels
from ds_leech24_1p5_kernels import DSL24A38CudaKernels


# ---------------------------------------------------------------------------
# 1. Exact Tokenizer & Engram Hash State (verified against engram_compressed_vocab_size == 99092)
# ---------------------------------------------------------------------------

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    if n % 3 == 0:
        return n == 3
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if a >= n:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen: set[int]) -> int:
    c = start + 1
    while not _is_prime(c) or c in seen:
        c += 1
    return c


def load_compiled_tokenizer(path: Path):
    """Works across both tokenizers 0.21.x and tokenizers 1.0.x (`Tokenizer.compile()`)."""
    raw = Tokenizer.from_file(str(path))
    ctok = raw.compile() if hasattr(raw, "compile") else raw
    return raw, ctok


def tokenize_prompt_compat(prompt, raw_tok: Tokenizer, ctok) -> list[int]:
    """Exact equivalent of official `encoding.tokenize_prompt` compatible with tokenizers 0.21 & 1.0."""
    data = json.loads(raw_tok.to_str())
    special_ids = {t["content"]: t["id"] for t in data.get("added_tokens", [])}
    data["added_tokens"] = []
    data["padding"] = None
    data["truncation"] = None
    plain_raw = Tokenizer.from_str(json.dumps(data, ensure_ascii=False))
    plain = plain_raw.compile() if hasattr(plain_raw, "compile") else plain_raw

    spans = getattr(prompt, "special_spans", ())
    token_ids: list[int] = []
    cursor = 0
    for start, end in spans:
        if start > cursor:
            token_ids.extend(plain.encode(prompt[cursor:start], add_special_tokens=False).ids)
        tok_s = prompt[start:end]
        token_ids.append(special_ids[tok_s])
        cursor = end
    if cursor < len(prompt):
        token_ids.extend(plain.encode(prompt[cursor:], add_special_tokens=False).ids)
    return token_ids


def build_compressed_token_map(backend_tok) -> tuple[list[int], int]:
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    vocab_len = backend_tok.get_vocab_size(with_added_tokens=True)
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_len
    for tid in range(vocab_len):
        text = backend_tok.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend_tok.id_to_token(tid)
        else:
            normed = normalizer.normalize_str(text)
            key = normed if normed else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[tid] = nid
    return lookup, len(key_to_new)


def compute_hash_multipliers(layer_ids: tuple[int, ...], max_ngram_size: int, comp_vocab_size: int) -> torch.Tensor:
    max_long = np.iinfo(np.int64).max
    bound = max(1, (max_long // comp_vocab_size) // 2)
    rows = []
    for lid in layer_ids:
        gen = np.random.default_rng(10007 * lid)
        vals = gen.integers(low=0, high=bound, size=(max_ngram_size,), dtype=np.int64)
        rows.append(torch.tensor(vals * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_args(cls, args) -> "EngramLayout | None":
        layer_ids = tuple(args.engram_layer_ids)
        if not layer_ids:
            return None
        primes, seen = [], set()
        for _ in layer_ids:
            per_ng = []
            for _ in range(args.engram_max_ngram_size - 1):
                sizes, cur = [], args.engram_vocab_size - 1
                for _ in range(args.engram_n_heads):
                    cur = find_next_prime(cur, seen)
                    seen.add(cur)
                    sizes.append(cur)
                per_ng.append(tuple(sizes))
            primes.append(tuple(per_ng))
        return cls(
            max_ngram_size=args.engram_max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(args.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=args.engram_n_heads,
            head_dim=args.engram_head_dim,
        )


class NgramHashState(nn.Module):
    DEAD = -1

    def __init__(self, args, layout: EngramLayout, backend_tok: Tokenizer, cache_path: Path | None = None):
        super().__init__()
        self.layout = layout
        if cache_path is not None and cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            token_map, vocab_size = data["token_map"], data["vocab_size"]
        else:
            token_map, vocab_size = build_compressed_token_map(backend_tok)
            if cache_path is not None and (not dist.is_initialized() or dist.get_rank() == 0):
                try:
                    cache_path.write_text(json.dumps({"token_map": token_map, "vocab_size": vocab_size}), encoding="utf-8")
                except OSError:
                    pass
        assert vocab_size == args.engram_compressed_vocab_size, (vocab_size, args.engram_compressed_vocab_size)
        self.pad_id = token_map[args.engram_pad_id]
        flat = [[p for per_ng in layer for p in per_ng] for layer in layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        mults = compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)
        self.register_buffer("primes", torch.tensor(layout.primes, dtype=torch.int64), persistent=False)
        self.register_buffer("offsets", torch.tensor(np.array(offsets), dtype=torch.int64), persistent=False)
        self.register_buffer("multipliers", mults, persistent=False)
        self.register_buffer("token_map", torch.tensor(token_map, dtype=torch.int64), persistent=False)
        self.register_buffer(
            "cache", torch.empty(args.max_batch_size, args.max_seq_len, dtype=torch.int64), persistent=False
        )
        # Mirrored CPU arrays for zero-GPU-sync S=1 decode hashing!
        self.token_map_np = np.asarray(token_map, dtype=np.int64)
        self.primes_np = np.asarray(layout.primes, dtype=np.int64)        # [2, 3, 8]
        self.offsets_np = np.asarray(offsets, dtype=np.int64)             # [2, 24]
        self.mults_np = mults.numpy()                                     # [2, 4]
        self.cache_np = np.empty((args.max_batch_size, args.max_seq_len), dtype=np.int64)

    def hash_s1_cpu(self, token_id: int, start_pos: int) -> np.ndarray:
        """Zero-GPU-sync S=1 Engram n-gram hashing on CPU -> returns [n_engram_layers, 24] int64."""
        c = int(self.token_map_np[token_id])
        self.cache_np[0, start_pos] = c
        m = self.layout.max_ngram_size
        toks = np.empty((m,), dtype=np.int64)
        for shift in range(m):
            pos = start_pos - shift
            toks[shift] = self.pad_id if pos < 0 else self.cache_np[0, pos]
        # products: [n_layers, m]
        prods = toks[None, :] * self.mults_np
        rolling = prods[:, 0].copy()
        out = np.empty((len(self.layout.layer_ids), (m - 1) * self.layout.n_heads), dtype=np.int64)
        nh = self.layout.n_heads
        for i in range(1, m):
            np.bitwise_xor(rolling, prods[:, i], out=rolling)
            out[:, (i - 1) * nh : i * nh] = rolling[:, None] % self.primes_np[:, i - 1, :]
        out += self.offsets_np
        return out

    def hash_multi_cpu(self, token_ids: list[int], start_pos: int) -> np.ndarray:
        """Zero-GPU-sync multi-token (S=1..8) causal Engram n-gram hashing on CPU -> [n_layers, S, 24] int64."""
        S = len(token_ids)
        m = self.layout.max_ngram_size
        nh = self.layout.n_heads
        n_lay = len(self.layout.layer_ids)
        for s_i, tid in enumerate(token_ids):
            self.cache_np[0, start_pos + s_i] = int(self.token_map_np[tid])
        out = np.empty((n_lay, S, (m - 1) * nh), dtype=np.int64)
        toks = np.empty((m,), dtype=np.int64)
        for s_i in range(S):
            p = start_pos + s_i
            for shift in range(m):
                pos = p - shift
                toks[shift] = self.pad_id if pos < 0 else self.cache_np[0, pos]
            prods = toks[None, :] * self.mults_np
            rolling = prods[:, 0].copy()
            for i in range(1, m):
                np.bitwise_xor(rolling, prods[:, i], out=rolling)
                out[:, s_i, (i - 1) * nh : i * nh] = rolling[:, None] % self.primes_np[:, i - 1, :]
            out[:, s_i, :] += self.offsets_np
        return out

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int) -> torch.Tensor:
        bsz, seqlen = input_ids.shape
        ids_cpu = input_ids.cpu().numpy()
        self.cache_np[:bsz, start_pos : start_pos + seqlen] = self.token_map_np[ids_cpu]
        compressed = self.token_map[input_ids]
        self.cache[:bsz, start_pos : start_pos + seqlen] = compressed
        positions = torch.arange(start_pos, start_pos + seqlen, device=input_ids.device).expand(bsz, seqlen)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.layout.max_ngram_size):
            source = self.cache[:bsz].gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift) | (source == self.DEAD)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens = torch.stack(tokens, dim=-1)
        products = tokens.unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


# ---------------------------------------------------------------------------
# 2. ModelArgs & Distributed Globals
# ---------------------------------------------------------------------------

world_size = 1
rank = 0
use_shm_ar = False


@dataclass
class ModelArgs:
    max_batch_size: int = 1
    max_seq_len: int = 4096
    temperature: float = 0.0
    dtype: Literal["bf16", "fp8"] = "fp8"
    expert_dtype: Literal["fp4"] | None = "fp4"
    vocab_size: int = 129280
    dim: int = 5120
    moe_inter_dim: int = 2304
    n_layers: int = 40
    n_mtp_layers: int = 3
    n_heads: int = 64
    n_routed_experts: int = 384
    n_shared_experts: int = 1
    n_activated_experts: int = 6
    score_func: Literal["softmax", "sigmoid", "sqrtsoftplus"] = "sqrtsoftplus"
    gate_temp: float = 1.0
    norm_topk_prob: bool = True
    route_scale: float = 1.5
    swiglu_limit: float = 10.0
    q_lora_rank: int = 1280
    head_dim: int = 512
    rope_head_dim: int = 64
    norm_eps: float = 1e-20
    o_groups: int = 8
    o_lora_rank: int = 1024
    window_size: int = 128
    compress_ratios: tuple[int, ...] = ()
    kv_source_layers: tuple[int, ...] = (2, 8, 14, 20)
    index_source_layers: tuple[int, ...] = (2, 8, 14, 20, 24, 28, 32, 36)
    compress_rope_theta: float = 160000.0
    original_seq_len: int = 65536
    rope_theta: float = 10000.0
    rope_factor: float = 16
    beta_fast: int = 32
    beta_slow: int = 1
    index_n_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 512
    candidate_source_layer: int = 20
    candidate_topk_blocks: int = 2048
    candidate_block_size: int = 8
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    engram_layer_ids: tuple[int, ...] = (1, 14)
    engram_num_embeddings: tuple[int, ...] = (384006168, 384016682)
    engram_max_ngram_size: int = 4
    engram_vocab_size: int = 16000000
    engram_n_heads: int = 8
    engram_head_dim: int = 256
    engram_pad_id: int = 2
    engram_compressed_vocab_size: int = 99092
    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 295936
    vision_max_wh_ratio: int | None = None
    image_token_id: int = 129264
    dspark_block_size: int = 5
    dspark_noise_token_id: int = 128799
    dspark_target_layer_ids: tuple[int, ...] = (37, 38, 39)
    dspark_markov_rank: int = 256
    dspark_n_routed_experts: int = 128
    dspark_n_activated_experts: int = 3


# ---------------------------------------------------------------------------
# 3. Core Building Blocks (Bit-Faithful to Official DeepSeek-V4.1 model.py)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-20):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.bfloat16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
            return DSE8CudaKernels.get(x.device).rmsnorm(x, self.weight, self.eps)
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight.float() * xf).to(dt)


class FP8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, quantize_act: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.quantize_act = quantize_act
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float8_e4m3fn), requires_grad=False)
        self.scale = nn.Parameter(
            torch.empty((out_features + 31) // 32, (in_features + 31) // 32, dtype=torch.float8_e8m0fnu),
            requires_grad=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fp8_linear(x, self.weight, self.scale, quantize_act=self.quantize_act)


class RowParallelFP8Linear(FP8Linear):
    def __init__(self, in_features: int, out_features: int, quantize_act: bool = False):
        assert in_features % world_size == 0
        super().__init__(in_features // world_size, out_features, quantize_act=quantize_act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = super().forward(x)
        if world_size > 1:
            y = y.float()
            dist.all_reduce(y)
            return y.type_as(x)
        return y


class ParallelEmbedding(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        assert vocab_size % world_size == 0
        self.part_vocab_size = vocab_size // world_size
        self.vocab_start_idx = rank * self.part_vocab_size
        self.vocab_end_idx = self.vocab_start_idx + self.part_vocab_size
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, dim, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if world_size > 1:
            mask = (x < self.vocab_start_idx) | (x >= self.vocab_end_idx)
            x_loc = (x - self.vocab_start_idx).masked_fill(mask, 0)
        else:
            mask = None
            x_loc = x
        y = F.embedding(x_loc, self.weight)
        if world_size > 1:
            y = y.masked_fill(mask.unsqueeze(-1), 0)
            if use_shm_ar and x.numel() <= 8 and y.is_cuda and y.dtype == torch.bfloat16 and y.is_contiguous():
                return DSE8CudaKernels.get(y.device).shm_allreduce_bf16(y, in_bf16=y)
            dist.all_reduce(y)
        return y


class ParallelHead(nn.Module):
    def __init__(self, vocab_size: int, dim: int):
        super().__init__()
        assert vocab_size % world_size == 0
        self.part_vocab_size = vocab_size // world_size
        # BF16 head weight: saves 165 MB VRAM/GPU + 3x faster Tensor Core GEMM!
        self.weight = nn.Parameter(torch.empty(self.part_vocab_size, dim, dtype=torch.bfloat16), requires_grad=False)

    def forward(self, x: torch.Tensor, full_logits: bool = False) -> torch.Tensor:
        if not full_logits:
            x = x[:, -1]
        logits = F.linear(x.to(torch.bfloat16), self.weight)
        if world_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(world_size)]
            dist.all_gather(all_logits, logits)
            logits = torch.cat(all_logits, dim=-1)
        return logits


class E8EngramLayer(nn.Module):
    """1.0625-bit zero-LUT unit-sphere E8 Engram backed by shared read-only OS mmap."""

    def __init__(self, args: ModelArgs, layer_id: int, layout: EngramLayout, model_dir: Path, e8_lut: torch.Tensor, disable: bool = False):
        super().__init__()
        self.layer_id = layer_id
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.dim = args.dim
        self.hc_mult = args.hc_mult
        self.eps = args.norm_eps
        self.clamp_value = 1e-6
        self.e8_lut = e8_lut
        self.disable = disable

        total_rows = layout.num_embeddings[self.layer_hash_index]
        q_path = model_dir / f"engram_L{layer_id}_q.bin"
        d_path = model_dir / f"engram_L{layer_id}_d.bin"
        if not disable:
            self.q_mm = np.memmap(q_path, dtype=np.uint8, mode="r", shape=(total_rows, 32))
            self.d_mm = np.memmap(d_path, dtype=np.float16, mode="r", shape=(total_rows,))
            self._q_pin = torch.empty((8 * 24, 32), dtype=torch.uint8, pin_memory=True)
            self._d_pin = torch.empty((8 * 24,), dtype=torch.float16, pin_memory=True)
            self._q_pin_np = self._q_pin.numpy()
            self._d_pin_np = self._d_pin.numpy()
        else:
            self.q_mm = None
            self.d_mm = None

        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        full_in = n_hash_cols * layout.head_dim
        assert full_in % world_size == 0
        self.emb_part = full_in // world_size
        self.emb_st = rank * self.emb_part
        self.emb_en = self.emb_st + self.emb_part
        self.wkv = FP8Linear(self.emb_part, args.dim * (args.hc_mult + 1))
        self.q_weight = nn.Parameter(torch.ones(args.hc_mult, args.dim, dtype=torch.bfloat16), requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(args.hc_mult, args.dim, dtype=torch.bfloat16), requires_grad=False)
        self.register_buffer("qk_w_f32", torch.ones(args.hc_mult, args.dim, dtype=torch.float32), persistent=False)
        self.register_buffer("_emb_loc", torch.empty((8, self.emb_part), dtype=torch.bfloat16), persistent=False)

    def prepare_weights(self):
        self.qk_w_f32.copy_(self.q_weight.float() * self.k_weight.float())

    def _wkv_small_m(self, emb: torch.Tensor, cu: DSE8CudaKernels, S: int) -> torch.Tensor:
        if world_size == 1:
            if S == 1:
                return cu.fp8_matvec(emb.reshape(self.emb_part), self.wkv.weight, self.wkv.scale)
            return cu.fp8_gemm_small_m(emb.reshape(S, self.emb_part), self.wkv.weight, self.wkv.scale)
        if S == 1:
            e_loc = emb.reshape(-1)[self.emb_st : self.emb_en]
            kv = cu.fp8_matvec(e_loc, self.wkv.weight, self.wkv.scale)
            if use_shm_ar:
                return cu.shm_allreduce_bf16(kv, in_bf16=kv)
            kv_f = kv.float()
            dist.all_reduce(kv_f)
            return kv_f.to(torch.bfloat16)
        self._emb_loc[:S].copy_(emb.reshape(S, -1)[:, self.emb_st : self.emb_en])
        kv = cu.fp8_gemm_small_m(self._emb_loc[:S], self.wkv.weight, self.wkv.scale)
        if use_shm_ar:
            for s_i in range(S):
                cu.shm_allreduce_bf16(kv[s_i], in_bf16=kv[s_i])
            return kv
        kv_f = kv.float()
        dist.all_reduce(kv_f)
        return kv_f.to(torch.bfloat16)

    def lookup_e8(self, hash_ids: torch.Tensor) -> torch.Tensor:
        dev = hash_ids.device
        idx_np = hash_ids.cpu().numpy()
        q_u8 = torch.from_numpy(np.ascontiguousarray(self.q_mm[idx_np])).to(dev, non_blocking=True)
        d_f16 = torch.from_numpy(np.ascontiguousarray(self.d_mm[idx_np])).to(dev, non_blocking=True)
        x_rot = self.e8_lut[q_u8.long()].flatten(-2) * d_f16.float().unsqueeze(-1)
        x_dec = fwht_block_last_dim(x_rot, 256)
        return x_dec.to(torch.bfloat16)

    def forward_s1(self, x: torch.Tensor, idx_24_np: np.ndarray) -> torch.Tensor:
        if self.disable:
            return x
        cu = DSE8CudaKernels.get(x.device)
        np.take(self.q_mm, idx_24_np, axis=0, out=self._q_pin_np[:24])
        np.take(self.d_mm, idx_24_np, axis=0, out=self._d_pin_np[:24])
        emb = cu.engram_decode_s1(self._q_pin, self._d_pin, self.e8_lut, S=1)
        kv = self._wkv_small_m(emb, cu, S=1)
        return cu.engram_gate_inject_s1(x, kv, self.qk_w_f32, self.eps, S=1)

    def stage_to_gpu(self, idx_s_24_np: np.ndarray, dev: torch.device):
        """Pre-stage Engram mmap rows onto GPU BEFORE CUDA Graph replay!"""
        if self.disable:
            return
        cu = DSE8CudaKernels.get(dev)
        flat = idx_s_24_np.reshape(-1)
        nrows = flat.shape[0]
        np.take(self.q_mm, flat, axis=0, out=self._q_pin_np[:nrows])
        np.take(self.d_mm, flat, axis=0, out=self._d_pin_np[:nrows])
        cu._eng_q_layers[self.layer_hash_index, :nrows].copy_(self._q_pin[:nrows], non_blocking=True)
        cu._eng_d_layers[self.layer_hash_index, :nrows].copy_(self._d_pin[:nrows], non_blocking=True)

    def forward_prestaged(self, x: torch.Tensor, S: int) -> torch.Tensor:
        """100% CUDA-Graph-safe Engram forward reading pre-staged GPU rows!"""
        if self.disable:
            return x
        cu = DSE8CudaKernels.get(x.device)
        emb = cu.engram_decode_prestaged(self.layer_hash_index, self.e8_lut, S=S)
        kv = self._wkv_small_m(emb, cu, S=S)
        return cu.engram_gate_inject_s1(x, kv, self.qk_w_f32, self.eps, S=S)

    def forward_multi(self, x: torch.Tensor, idx_s_24_np: np.ndarray) -> torch.Tensor:
        if self.disable:
            return x
        S = idx_s_24_np.shape[0]
        if S == 1:
            return self.forward_s1(x, idx_s_24_np[0])
        cu = DSE8CudaKernels.get(x.device)
        flat = idx_s_24_np.reshape(-1)
        nrows = S * 24
        np.take(self.q_mm, flat, axis=0, out=self._q_pin_np[:nrows])
        np.take(self.d_mm, flat, axis=0, out=self._d_pin_np[:nrows])
        emb = cu.engram_decode_s1(self._q_pin, self._d_pin, self.e8_lut, S=S)
        kv = self._wkv_small_m(emb, cu, S=S)
        return cu.engram_gate_inject_s1(x, kv, self.qk_w_f32, self.eps, S=S)

    def forward(self, x: torch.Tensor, hash_ids: torch.Tensor) -> torch.Tensor:
        if self.disable:
            return x
        S = x.shape[1]
        weight = self.qk_w_f32
        eps = self.eps
        out = torch.empty_like(x)
        # Chunk long prefill sequences in 128-token slices (drops peak FP32 VRAM from ~580 MB to ~35 MB!)
        for st in range(0, S, 128):
            en = min(st + 128, S)
            emb = self.lookup_e8(hash_ids[:, st:en]).flatten(-2)
            if world_size > 1:
                emb = emb[..., self.emb_st : self.emb_en].contiguous()
            kv = self.wkv(emb)
            if world_size > 1:
                kv = kv.float()
                dist.all_reduce(kv)
                kv = kv.to(x.dtype)
            key, value = kv.split([self.hc_mult * self.dim, self.dim], dim=-1)
            key = key.float().unflatten(-1, (self.hc_mult, self.dim))
            h = x[:, st:en].float()
            rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
            dot = (h * weight * key).sum(-1) * rstd * (self.dim ** -0.5)
            gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(self.clamp_value).sqrt(), dot))
            out[:, st:en] = (h + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
            del emb, kv, key, value, h, rstd, dot, gate
        return out


# ---------------------------------------------------------------------------
# 4. RoPE, Sliding-Window + Compressed Latent Attention & Indexer
# ---------------------------------------------------------------------------

@lru_cache(4)
def precompute_freqs_cis(dim, seqlen, original_seq_len, base, factor, beta_fast, beta_slow) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if original_seq_len > 0:
        def corrected_dim(rotations):
            return dim * math.log(original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))
        low = max(math.floor(corrected_dim(beta_fast)), 0)
        high = min(math.ceil(corrected_dim(beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    y = x
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs_cis.conj() if inverse else freqs_cis
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    xr = torch.view_as_real(xc * fc).flatten(-2)
    y.copy_(xr)
    return y


def apply_rope_tail_fast(x: torch.Tensor, freqs_cis: torch.Tensor, rd: int = 64, inverse: bool = False) -> torch.Tensor:
    """Single-launch NVRTC RoPE tail rotation on S=1 decode; exact PyTorch fallback on prefill."""
    if freqs_cis.shape[0] == 1 and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
        # freqs_cis [1, 32] complex64 -> view_as_real [32, 2] float32 contiguous!
        f_real = torch.view_as_real(freqs_cis[0])
        return DSE8CudaKernels.get(x.device).rope_tail_inplace(x, f_real, rd=rd, inverse=inverse)
    apply_rotary_emb(x[..., -rd:], freqs_cis, inverse=inverse)
    return x


@lru_cache(4)
def get_window_topk_idxs(window_size: int, bsz: int, seqlen: int, start_pos: int, dev_idx: int):
    dev = torch.device(f"cuda:{dev_idx}")
    if start_pos == 0:
        end = torch.arange(seqlen, device=dev).unsqueeze(1)
        idxs = (end - window_size + 1).clamp(0) + torch.arange(min(seqlen, window_size), device=dev)
        idxs = torch.where(idxs > end, -1, idxs)
    else:
        oldest = start_pos % window_size + 1
        idxs = torch.cat([torch.arange(oldest, window_size, device=dev), torch.arange(oldest, device=dev)])
        idxs = torch.where(idxs > start_pos, -1, idxs)
    return idxs.int().unsqueeze(0).expand(bsz, -1, -1).contiguous()


def select_candidate_blocks(logits: torch.Tensor, compress_lens, topk_blocks: int, block_size: int) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks, device=logits.device) == last, torch.inf)
    top = scores.topk(min(topk_blocks, num_blocks), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


class SharedAttentionRuntime:
    def __init__(self):
        self.compress_kv: torch.Tensor | None = None
        self.index_k: torch.Tensor | None = None
        self.topk_idxs: torch.Tensor | None = None
        self.candidates: torch.Tensor | None = None


shared_attn = SharedAttentionRuntime()


class Compressor(nn.Module):
    def __init__(self, args: ModelArgs, layer_id: int):
        super().__init__()
        ratio = args.compress_ratios[layer_id]
        self.compress_ratio = ratio
        self.head_dim = args.head_dim
        self.norm = RMSNorm(args.head_dim, args.norm_eps)
        w_dt = torch.float32 if ratio > 1 else torch.bfloat16
        self.wkv = nn.Linear(args.dim, args.head_dim, bias=False, dtype=w_dt)
        if ratio > 1:
            self.wgate = nn.Linear(args.dim, args.head_dim, bias=False, dtype=torch.float32)
            st_shape = (args.max_batch_size, ratio, args.head_dim)
            self.register_buffer("kv_state", torch.zeros(st_shape, dtype=torch.float32), persistent=False)
            self.register_buffer("score_state", torch.full(st_shape, -torch.inf, dtype=torch.float32), persistent=False)
            self.register_buffer("pending_kv", torch.zeros(8, args.head_dim, dtype=torch.float32), persistent=False)
            self.register_buffer("pending_sc", torch.zeros(8, args.head_dim, dtype=torch.float32), persistent=False)
            self._pending_kv: torch.Tensor | None = None
            self._pending_sc: torch.Tensor | None = None
            self._pending_start: int = 0

    def reset_cache(self):
        if self.compress_ratio > 1:
            self.kv_state.zero_()
            self.score_state.fill_(-torch.inf)
            self._pending_kv = None
            self._pending_sc = None

    def forward_verify(self, x: torch.Tensor, start_pos: int) -> torch.Tensor | None:
        """Multi-token speculative verify (S=2..8, start_pos>0) without mutating kv_state until commit_verify()."""
        bsz, seqlen, _ = x.size()
        ratio, dt = self.compress_ratio, x.dtype
        if ratio == 1:
            return self.norm(self.wkv(x))
        xf = x.float()
        kv_new, sc_new = self.wkv(xf), self.wgate(xf)
        self._pending_kv = kv_new
        self._pending_sc = sc_new
        self._pending_start = start_pos
        rem = start_pos % ratio
        if rem > 0:
            kv_all = torch.cat([self.kv_state[:bsz, :rem], kv_new], dim=1)
            sc_all = torch.cat([self.score_state[:bsz, :rem], sc_new], dim=1)
        else:
            kv_all, sc_all = kv_new, sc_new
        n_pairs = kv_all.size(1) // ratio
        if n_pairs == 0:
            return None
        cutoff = n_pairs * ratio
        kv_p = kv_all[:, :cutoff].unflatten(1, (n_pairs, ratio))
        sc_p = sc_all[:, :cutoff].unflatten(1, (n_pairs, ratio))
        kv_out = (kv_p * sc_p.softmax(dim=2)).sum(dim=2)
        return self.norm(kv_out.to(dt))

    def commit_verify(self, acc: int):
        """Commit exact kv_state/score_state for `acc` accepted tokens (ratio == 2)."""
        if self.compress_ratio <= 1 or self._pending_kv is None:
            return
        ratio = self.compress_ratio
        new_pos = self._pending_start + acc
        rem = new_pos % ratio
        if rem > 0:
            # For ratio == 2, rem is always 1: single trailing accepted token at index acc - 1!
            self.kv_state[:1, 0] = self._pending_kv[:1, acc - 1]
            self.score_state[:1, 0] = self._pending_sc[:1, acc - 1]
        self._pending_kv = None
        self._pending_sc = None

    def forward(self, x: torch.Tensor, start_pos: int) -> torch.Tensor | None:
        bsz, seqlen, _ = x.size()
        ratio, dt = self.compress_ratio, x.dtype
        if ratio == 1:
            return self.norm(self.wkv(x))
        xf = x.float()
        kv, score = self.wkv(xf), self.wgate(xf)
        if start_pos == 0:
            should_compress = seqlen >= ratio
            rem = seqlen % ratio
            cutoff = seqlen - rem
            if rem:
                kv, self.kv_state[:bsz, :rem] = kv.split([cutoff, rem], dim=1)
                score, self.score_state[:bsz, :rem] = score.split([cutoff, rem], dim=1)
            kv = kv.unflatten(1, (-1, ratio))
            score = score.unflatten(1, (-1, ratio))
            kv = (kv * score.softmax(dim=2)).sum(dim=2)
        else:
            should_compress = (start_pos + 1) % ratio == 0
            slot = start_pos % ratio
            self.kv_state[:bsz, slot] = kv.squeeze(1)
            self.score_state[:bsz, slot] = score.squeeze(1)
            if should_compress:
                kv = (self.kv_state[:bsz] * self.score_state[:bsz].softmax(dim=1)).sum(dim=1, keepdim=True)
        if not should_compress:
            return None
        return self.norm(kv.to(dt))


class Indexer(nn.Module):
    def __init__(self, args: ModelArgs, layer_id: int):
        super().__init__()
        self.owns_k = layer_id in args.kv_source_layers
        self.compress_ratio = args.compress_ratios[layer_id]
        self.is_candidate_source = layer_id == args.candidate_source_layer
        self.uses_candidates = 0 <= args.candidate_source_layer < layer_id
        self.candidate_topk_blocks = args.candidate_topk_blocks
        self.candidate_block_size = args.candidate_block_size
        self.n_heads = args.index_n_heads
        self.n_local_heads = args.index_n_heads // world_size
        self.index_head_dim = args.index_head_dim
        self.rope_head_dim = args.rope_head_dim
        self.index_topk = args.index_topk
        self.softmax_scale = self.index_head_dim ** -0.5

        self.wq_b = FP8Linear(args.q_lora_rank, self.n_local_heads * self.index_head_dim)
        self.weights_proj = nn.Linear(args.dim, self.n_local_heads, bias=False, dtype=torch.bfloat16)
        self.freqs_cis: torch.Tensor | None = None
        if self.owns_k:
            self.wk = nn.Linear(args.head_dim, self.index_head_dim, bias=False, dtype=torch.bfloat16)
            self.k_norm = RMSNorm(self.index_head_dim, args.norm_eps)
            self.register_buffer(
                "k_cache",
                torch.zeros(args.max_batch_size, args.max_seq_len // self.compress_ratio, args.index_head_dim, dtype=torch.bfloat16),
                persistent=False,
            )

    def forward(self, x: torch.Tensor, qr: torch.Tensor, latent: torch.Tensor | None, start_pos: int, offset: int):
        bsz, seqlen, _ = x.size()
        ratio, rd, end_pos = self.compress_ratio, self.rope_head_dim, start_pos + seqlen
        if self.owns_k and latent is not None:
            freqs = (
                self.freqs_cis[: seqlen - seqlen % ratio : ratio]
                if start_pos == 0
                else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
            )
            k = self.k_norm(self.wk(latent))
            apply_rope_tail_fast(k, freqs, rd)
            fp4_act_quant(k, 32, True, scale_dtype=torch.float8_e8m0fnu)
            self.k_cache[:bsz, start_pos // ratio : start_pos // ratio + k.size(1)] = k
        if self.owns_k:
            shared_attn.index_k = self.k_cache

        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.index_head_dim))
        apply_rope_tail_fast(q, self.freqs_cis[start_pos:end_pos], rd)
        fp4_act_quant(q, 32, True, scale_dtype=torch.float8_e8m0fnu)

        index_k_f = shared_attn.index_k[:bsz, : end_pos // ratio].float()
        weights = self.weights_proj(x).float() * (self.softmax_scale * (self.n_heads ** -0.5))
        if seqlen > 256:
            index_score = torch.empty((bsz, seqlen, index_k_f.size(1)), dtype=torch.float32, device=x.device)
            for st in range(0, seqlen, 128):
                en = min(st + 128, seqlen)
                sc = torch.einsum("bshd,btd->bsht", q[:, st:en].float(), index_k_f)
                index_score[:, st:en] = (sc.relu_() * weights[:, st:en].unsqueeze(-1)).sum(dim=2)
                del sc
        else:
            index_score = torch.einsum("bshd,btd->bsht", q.float(), index_k_f)
            index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        del index_k_f
        if world_size > 1:
            dist.all_reduce(index_score)

        if start_pos == 0:
            compress_lens = (torch.arange(1, seqlen + 1, device=x.device) // ratio).unsqueeze(-1)
            index_score.masked_fill_(torch.arange(seqlen // ratio, device=x.device) >= compress_lens, -torch.inf)
        else:
            compress_lens = end_pos // ratio

        if self.is_candidate_source:
            shared_attn.candidates = select_candidate_blocks(
                index_score, compress_lens, self.candidate_topk_blocks, self.candidate_block_size
            )
        elif self.uses_candidates:
            index_score = index_score.masked_fill(~shared_attn.candidates, -torch.inf)

        topk = min(self.index_topk, end_pos // ratio)
        idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values
        return torch.where(idxs < compress_lens, idxs + offset, -1).int()


class Attention(nn.Module):
    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads // world_size
        self.q_lora_rank = args.q_lora_rank
        self.o_lora_rank = args.o_lora_rank
        self.head_dim = args.head_dim
        self.rope_head_dim = args.rope_head_dim
        self.n_groups = args.o_groups
        self.n_local_groups = self.n_groups // world_size
        self.window_size = args.window_size
        self.compress_ratio = args.compress_ratios[layer_id]
        self.index_topk = args.index_topk
        self.eps = args.norm_eps
        self.softmax_scale = self.head_dim ** -0.5

        self.attn_sink = nn.Parameter(torch.empty(self.n_local_heads, dtype=torch.float32), requires_grad=False)
        self.wq_a = FP8Linear(self.dim, self.q_lora_rank)
        self.q_norm = RMSNorm(self.q_lora_rank, args.norm_eps)
        self.wq_b = FP8Linear(self.q_lora_rank, self.n_local_heads * self.head_dim)
        self.wkv = FP8Linear(self.dim, self.head_dim)
        self.kv_norm = RMSNorm(self.head_dim, args.norm_eps)
        # Keep wo_a in native lossless MXFP8 (saves 180 MB VRAM/GPU + 2x faster decode bandwidth!)
        self.wo_a = FP8Linear(self.n_heads * self.head_dim // self.n_groups, self.n_local_groups * self.o_lora_rank)
        self.wo_b = RowParallelFP8Linear(self.n_groups * self.o_lora_rank, self.dim)

        is_backbone = layer_id < args.n_layers
        self.is_kv_source = is_backbone and (layer_id in args.kv_source_layers)
        self.is_index_source = is_backbone and (layer_id in args.index_source_layers)
        self.compressor = Compressor(args, layer_id) if self.is_kv_source else None
        self.indexer = Indexer(args, layer_id) if self.is_index_source else None

        self.register_buffer(
            "window_kv_cache",
            torch.zeros(args.max_batch_size, args.window_size, self.head_dim, dtype=torch.bfloat16),
            persistent=False,
        )
        self.register_buffer(
            "_staged_kv",
            torch.zeros(8, self.head_dim, dtype=torch.bfloat16),
            persistent=False,
        )
        if self.is_kv_source:
            self.register_buffer(
                "compress_kv_cache",
                torch.zeros(args.max_batch_size, args.max_seq_len // self.compress_ratio, self.head_dim, dtype=torch.bfloat16),
                persistent=False,
            )

        if self.compress_ratio:
            orig_len, theta = args.original_seq_len, args.compress_rope_theta
        else:
            orig_len, theta = 0, args.rope_theta
        freqs_cis = precompute_freqs_cis(
            self.rope_head_dim, args.max_seq_len, orig_len, theta, args.rope_factor, args.beta_fast, args.beta_slow
        )
        self.register_buffer("freqs_cis", freqs_cis, persistent=False)
        self.register_buffer("freqs_cis_real", torch.view_as_real(freqs_cis).contiguous(), persistent=False)

    def reset_cache(self):
        self.window_kv_cache.zero_()
        if self.is_kv_source:
            self.compress_kv_cache.zero_()
        if self.compressor is not None:
            self.compressor.reset_cache()
        if self.indexer is not None and self.indexer.owns_k:
            self.indexer.k_cache.zero_()

    def _window_kv(self, x: torch.Tensor, freqs_cis: torch.Tensor, start_pos: int):
        bsz, seqlen, _ = x.size()
        win = self.window_size
        kv = self.kv_norm(self.wkv(x))
        apply_rope_tail_fast(kv, freqs_cis, self.rope_head_dim)
        act_quant(kv, 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
        if start_pos == 0:
            if seqlen <= win:
                self.window_kv_cache[:bsz, :seqlen] = kv
            else:
                cutoff = seqlen % win
                self.window_kv_cache[:bsz, cutoff:win], self.window_kv_cache[:bsz, :cutoff] = kv[:, -win:].split(
                    [win - cutoff, cutoff], dim=1
                )
            window_kv = kv
        else:
            self.window_kv_cache[:bsz, start_pos % win] = kv.squeeze(1)
            window_kv = self.window_kv_cache[:bsz]
        return window_kv, get_window_topk_idxs(win, bsz, seqlen, start_pos, x.device.index)

    def _compress_kv(self, x, qr, start_pos, offset):
        bsz, seqlen, _ = x.size()
        ratio = self.compress_ratio
        compress_len = (start_pos + seqlen) // ratio
        latent = None
        if self.is_kv_source:
            latent = self.compressor(x, start_pos)
            shared_attn.compress_kv = self.compress_kv_cache

        if not self.is_index_source:
            idxs = shared_attn.topk_idxs
        else:
            if compress_len == 0:
                idxs = torch.empty(bsz, seqlen, 0, dtype=torch.int32, device=x.device)
            else:
                if self.indexer.freqs_cis is None:
                    self.indexer.freqs_cis = self.freqs_cis
                idxs = self.indexer(x, qr, latent, start_pos, offset)
            shared_attn.topk_idxs = idxs

        if latent is not None:
            freqs = (
                self.freqs_cis[: seqlen - seqlen % ratio : ratio]
                if start_pos == 0
                else self.freqs_cis[start_pos + 1 - ratio].unsqueeze(0)
            )
            apply_rope_tail_fast(latent, freqs, self.rope_head_dim)
            fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
            self.compress_kv_cache[:bsz, start_pos // ratio : start_pos // ratio + latent.size(1)] = latent
        return shared_attn.compress_kv[:bsz, :compress_len], idxs

    def _forward_s1(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Ultra-low-dispatch S=1 decode Attention: 9 fused NVRTC launches, ZERO torch.cat, exact Indexer short-circuit!"""
        cu = DSE8CudaKernels.get(x.device)
        freqs_1 = torch.view_as_real(self.freqs_cis[start_pos])
        rd = self.rope_head_dim

        # 1-4: Q path (wq_a -> q_norm -> wq_b -> rope)
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        cu.rope_tail_inplace(q, freqs_1, rd, False)

        # 5-6: Sliding window KV (wkv -> fused kv_norm + rope + act_quant + ring store!)
        kv_raw = self.wkv(x)
        cu.kv_norm_rope_aq_store(kv_raw, self.kv_norm.weight, freqs_1, self.window_kv_cache[0, start_pos % self.window_size], self.eps)
        n_win = min(start_pos + 1, self.window_size)

        # Optional compressed KV + Indexer
        cmp_kv = None
        cmp_idxs = None
        n_cmp = 0
        if self.compress_ratio:
            ratio = self.compress_ratio
            compress_len = (start_pos + 1) // ratio
            latent = None
            if self.is_kv_source:
                latent = self.compressor(x, start_pos)
                shared_attn.compress_kv = self.compress_kv_cache
                # Always keep indexer k_cache up to date when a compressed group finishes!
                if latent is not None and self.indexer is not None and self.indexer.owns_k:
                    f_k = torch.view_as_real(self.freqs_cis[start_pos + 1 - ratio])
                    k_idx = self.indexer.k_norm(self.indexer.wk(latent))
                    cu.rope_tail_inplace(k_idx, f_k, rd, False)
                    cu.fp4_act_quant_inplace(k_idx, 32, False)
                    self.indexer.k_cache[0, start_pos // ratio] = k_idx[0, 0]
                if self.indexer is not None and self.indexer.owns_k:
                    shared_attn.index_k = self.indexer.k_cache

            # Exact mathematical short-circuit: when compress_len <= index_topk (512), ALL positions 0..compress_len-1
            # are selected in sorted order -> skip redundant Indexer scoring & all_reduce (100% bit-exact!)
            if compress_len <= self.index_topk:
                n_cmp = compress_len
                cmp_idxs = None
                if self.is_index_source:
                    shared_attn.topk_idxs = None
            else:
                if self.is_index_source:
                    idxer = self.indexer
                    iq = idxer.wq_b(qr).unflatten(-1, (idxer.n_local_heads, idxer.index_head_dim))
                    cu.rope_tail_inplace(iq, freqs_1, rd, False)
                    cu.fp4_act_quant_inplace(iq, 32, False)
                    iw = (idxer.weights_proj(x).float() * (idxer.softmax_scale * (idxer.n_heads ** -0.5))).reshape(idxer.n_local_heads)
                    iscore = cu.indexer_score_decode(iq.reshape(idxer.n_local_heads, idxer.index_head_dim), shared_attn.index_k[0], iw, compress_len)
                    if world_size > 1:
                        dist.all_reduce(iscore)
                    if idxer.is_candidate_source:
                        shared_attn.candidates = select_candidate_blocks(
                            iscore.view(1, 1, -1), compress_len, idxer.candidate_topk_blocks, idxer.candidate_block_size
                        ).view(-1)
                    elif idxer.uses_candidates and shared_attn.candidates is not None:
                        iscore = iscore.masked_fill(~shared_attn.candidates[:compress_len], -torch.inf)
                    raw_idxs = iscore.topk(self.index_topk, dim=-1, sorted=False).indices.sort(dim=-1).values.int()
                    shared_attn.topk_idxs = raw_idxs
                cmp_idxs = shared_attn.topk_idxs
                n_cmp = self.index_topk

            if latent is not None:
                f_c = torch.view_as_real(self.freqs_cis[start_pos + 1 - ratio])
                cu.rope_tail_inplace(latent, f_c, rd, False)
                cu.fp4_act_quant_inplace(latent, 16, True)
                self.compress_kv_cache[0, start_pos // ratio] = latent[0, 0]
            cmp_kv = shared_attn.compress_kv[0]

        # 7: Dual-KV Sparse Attention + fused inverse-RoPE + fused 1x32 MXFP8 act_quant!
        o = cu.sparse_attn_dual_invrope_aq(q, self.window_kv_cache[0], cmp_kv, cmp_idxs, self.attn_sink, freqs_1, self.softmax_scale, n_win, n_cmp)

        # 8-9: wo_a (native lossless MXFP8) -> wo_b (MXFP8 into f32 + SHM/NCCL all_reduce -> bf16)
        if self.n_local_groups == 1:
            o_proj = cu.fp8_matvec(o.reshape(4096), self.wo_a.weight, self.wo_a.scale)
            y_f32 = cu.fp8_matvec(o_proj.reshape(1024), self.wo_b.weight, self.wo_b.scale, out_f32=cu._moe_y_f32[:1], accumulate=False)
            if world_size > 1:
                if use_shm_ar:
                    return cu.shm_allreduce_bf16(cu._ar_out_bf16[:1], in_f32=y_f32).view(1, 1, self.dim)
                dist.all_reduce(y_f32)
            return y_f32.to(torch.bfloat16).view(1, 1, self.dim)
        w_deq = dequant_mxfp8_block2d(self.wo_a.weight, self.wo_a.scale).to(o.dtype).view(self.n_local_groups, self.o_lora_rank, -1)
        o2 = torch.einsum("bsgd,grd->bsgr", o.view(1, 1, self.n_local_groups, -1), w_deq)
        return self.wo_b(o2.flatten(2))

    def _forward_verify(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        """Ultra-fast batched S=2..8 causal verify Attention: ZERO window overwrite until commit_verify()!"""
        _, S, _ = x.shape
        cu = DSE8CudaKernels.get(x.device)
        freqs_s = torch.view_as_real(self.freqs_cis[start_pos : start_pos + S]).contiguous()
        rd = self.rope_head_dim

        # 1-4: Q path (fp8_gemm_small_m -> rmsnorm -> fp8_gemm_small_m -> multi-tok rope)
        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        cu.rope_tail_inplace(q, freqs_s, rd, False, vecs_per_tok=self.n_local_heads)

        # 5-6: Stage new window KV without mutating window_kv_cache yet!
        kv_raw = self.wkv(x)
        cu.kv_norm_rope_aq_store(kv_raw, self.kv_norm.weight, freqs_s, self._staged_kv[:S], self.eps, S=S)

        # Optional compressed KV + Indexer
        cmp_kv = None
        cmp_idxs = None
        max_cmp = 0
        if self.compress_ratio:
            ratio = self.compress_ratio
            c_start = start_pos // ratio
            max_compress_len = (start_pos + S) // ratio
            latent = None
            if self.is_kv_source:
                latent = self.compressor.forward_verify(x, start_pos)
                shared_attn.compress_kv = self.compress_kv_cache
                if latent is not None and self.indexer is not None and self.indexer.owns_k:
                    n_lat = latent.size(1)
                    f_k = torch.view_as_real(self.freqs_cis[c_start * ratio : (c_start + n_lat) * ratio : ratio]).contiguous()
                    k_idx = self.indexer.k_norm(self.indexer.wk(latent))
                    cu.rope_tail_inplace(k_idx, f_k, rd, False, vecs_per_tok=1)
                    cu.fp4_act_quant_inplace(k_idx, 32, False)
                    self.indexer.k_cache[0, c_start : c_start + n_lat] = k_idx[0]
                if self.indexer is not None and self.indexer.owns_k:
                    shared_attn.index_k = self.indexer.k_cache

            if max_compress_len <= self.index_topk:
                cmp_idxs = None
                max_cmp = max_compress_len
                if self.is_index_source:
                    shared_attn.topk_idxs = None
            else:
                if self.is_index_source:
                    idxer = self.indexer
                    iq = idxer.wq_b(qr).unflatten(-1, (idxer.n_local_heads, idxer.index_head_dim))
                    cu.rope_tail_inplace(iq, freqs_s, rd, False, vecs_per_tok=idxer.n_local_heads)
                    cu.fp4_act_quant_inplace(iq, 32, False)
                    index_k = shared_attn.index_k[:1, :max_compress_len]
                    iw = idxer.weights_proj(x).float() * (idxer.softmax_scale * (idxer.n_heads ** -0.5))
                    iscore = torch.einsum("bshd,btd->bsht", iq.float(), index_k.float())
                    iscore = (iscore.relu_() * iw.unsqueeze(-1)).sum(dim=2)
                    if world_size > 1:
                        dist.all_reduce(iscore)
                    clens = ((start_pos + torch.arange(1, S + 1, device=x.device)) // ratio).unsqueeze(-1)
                    iscore.masked_fill_(torch.arange(max_compress_len, device=x.device) >= clens, -torch.inf)
                    if idxer.is_candidate_source:
                        shared_attn.candidates = select_candidate_blocks(
                            iscore, clens, idxer.candidate_topk_blocks, idxer.candidate_block_size
                        )
                    elif idxer.uses_candidates and shared_attn.candidates is not None:
                        iscore = iscore.masked_fill(~shared_attn.candidates, -torch.inf)
                    idxs = iscore.topk(self.index_topk, dim=-1, sorted=False).indices.sort(dim=-1).values
                    raw_idxs = torch.where(idxs < clens, idxs, -1).int()[0].contiguous()
                    shared_attn.topk_idxs = raw_idxs
                cmp_idxs = shared_attn.topk_idxs
                max_cmp = self.index_topk

            if latent is not None:
                n_lat = latent.size(1)
                f_c = torch.view_as_real(self.freqs_cis[c_start * ratio : (c_start + n_lat) * ratio : ratio]).contiguous()
                cu.rope_tail_inplace(latent, f_c, rd, False, vecs_per_tok=1)
                cu.fp4_act_quant_inplace(latent, 16, True)
                self.compress_kv_cache[0, c_start : c_start + n_lat] = latent[0]
            cmp_kv = shared_attn.compress_kv[0]

        # 7: Fused multi-query causal dual-KV attention + inverse-RoPE + 1x32 MXFP8 act_quant!
        o = cu.sparse_attn_multi_invrope_aq(
            q, self.window_kv_cache[0], self._staged_kv[:S], cmp_kv, cmp_idxs,
            self.attn_sink, freqs_s, self.softmax_scale, start_pos, is_causal=True,
            compress_ratio=self.compress_ratio, max_cmp=max_cmp,
        )

        # 8-9: wo_a (native MXFP8 fp8_gemm_small_m) -> wo_b (fp8_gemm_small_m into f32 + SHM/NCCL AR -> bf16)
        if self.n_local_groups == 1:
            o_proj = cu.fp8_gemm_small_m(o.reshape(S, 4096), self.wo_a.weight, self.wo_a.scale)
            y_f32 = cu.fp8_gemm_small_m(o_proj, self.wo_b.weight, self.wo_b.scale, out_f32=cu._moe_y_f32[:S], accumulate=False)
            if world_size > 1:
                if use_shm_ar:
                    return cu.shm_allreduce_bf16(cu._ar_out_bf16[:S], in_f32=y_f32).view(1, S, self.dim)
                dist.all_reduce(y_f32)
            return y_f32.to(torch.bfloat16).view(1, S, self.dim)
        w_deq = dequant_mxfp8_block2d(self.wo_a.weight, self.wo_a.scale).to(o.dtype).view(self.n_local_groups, self.o_lora_rank, -1)
        o2 = torch.einsum("bsgd,grd->bsgr", o.view(1, S, self.n_local_groups, -1), w_deq)
        return self.wo_b(o2.flatten(2))

    def _forward_verify_dyn(self, x: torch.Tensor, d_pos: torch.Tensor) -> torch.Tensor:
        """100% CUDA-Graph-safe batched causal verify Attention (valid for start_pos + S <= index_topk = 512)."""
        _, S, _ = x.shape
        cu = DSE8CudaKernels.get(x.device)
        rd = self.rope_head_dim

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        cu.rope_tail_inplace_dyn(q, self.freqs_cis_real, d_pos, rd=rd, inverse=False, vecs_per_tok=self.n_local_heads)

        kv_raw = self.wkv(x)
        cu.kv_norm_rope_aq_store_dyn(kv_raw, self.kv_norm.weight, self.freqs_cis_real, d_pos, self._staged_kv[:S], self.eps, S=S)

        cmp_kv = None
        if self.compress_ratio:
            ratio = self.compress_ratio
            if self.is_kv_source:
                shared_attn.compress_kv = self.compress_kv_cache
                if ratio == 2:
                    xf = x[0].float()
                    torch.mm(xf, self.compressor.wkv.weight.t(), out=self.compressor.pending_kv[:S])
                    torch.mm(xf, self.compressor.wgate.weight.t(), out=self.compressor.pending_sc[:S])
                    latent_pre = cu.compressor_r2_pool_store_dyn(
                        self.compressor.pending_kv[:S], self.compressor.pending_sc[:S],
                        self.compressor.kv_state[0, 0], self.compressor.score_state[0, 0],
                        self.compressor.norm.weight, self.freqs_cis_real, d_pos,
                        self.compress_kv_cache[0], S, self.compressor.norm.eps,
                    )
                    if self.indexer is not None and self.indexer.owns_k:
                        k_in = self.indexer.k_norm(self.indexer.wk(latent_pre))
                        cu.store_k_cache_dyn(k_in[0], self.freqs_cis_real, d_pos, self.indexer.k_cache[0], S, ratio=2)
                        shared_attn.index_k = self.indexer.k_cache
                else:
                    latent_pre = self.compressor.norm(self.compressor.wkv(x))
                    cu.store_cmp_r1_dyn(latent_pre[0], self.freqs_cis_real, d_pos, self.compress_kv_cache[0], S)
                    if self.indexer is not None and self.indexer.owns_k:
                        k_in = self.indexer.k_norm(self.indexer.wk(latent_pre))
                        cu.store_k_cache_dyn(k_in[0], self.freqs_cis_real, d_pos, self.indexer.k_cache[0], S, ratio=1)
                        shared_attn.index_k = self.indexer.k_cache
            cmp_kv = shared_attn.compress_kv[0]

        o = cu.sparse_attn_multi_dyn(
            q, self.window_kv_cache[0], self._staged_kv[:S], cmp_kv,
            self.attn_sink, self.freqs_cis_real, d_pos, self.softmax_scale,
            is_causal=True, compress_ratio=self.compress_ratio, max_cmp_smem=self.index_topk,
        )
        o_proj = cu.fp8_gemm_small_m(o.reshape(S, 4096), self.wo_a.weight, self.wo_a.scale)
        y_f32 = cu.fp8_gemm_small_m(o_proj, self.wo_b.weight, self.wo_b.scale, out_f32=cu._moe_y_f32[:S], accumulate=False)
        if world_size > 1:
            return cu.shm_allreduce_bf16(cu._ar_out_bf16[:S], in_f32=y_f32).view(1, S, self.dim)
        return y_f32.to(torch.bfloat16).view(1, S, self.dim)

    def commit_verify(self, start_pos: int, acc: int):
        """Commit `acc` accepted staged KV vectors into window_kv_cache ring buffer & Compressor."""
        win = self.window_size
        st = start_pos % win
        if st + acc <= win:
            self.window_kv_cache[0, st : st + acc] = self._staged_kv[:acc]
        else:
            first = win - st
            self.window_kv_cache[0, st:win] = self._staged_kv[:first]
            self.window_kv_cache[0, : acc - first] = self._staged_kv[first:acc]
        if self.compressor is not None:
            self.compressor.commit_verify(acc)

    def forward(self, x: torch.Tensor, start_pos: int) -> torch.Tensor:
        bsz, seqlen, _ = x.size()
        if bsz == 1 and start_pos > 0 and x.is_cuda:
            if seqlen == 1:
                return self._forward_s1(x, start_pos)
            if seqlen <= 8:
                return self._forward_verify(x, start_pos)
        freqs_cis = self.freqs_cis[start_pos : start_pos + seqlen]
        rd = self.rope_head_dim

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        apply_rope_tail_fast(q, freqs_cis, rd)

        kv, topk_idxs = self._window_kv(x, freqs_cis, start_pos)
        if self.compress_ratio:
            compress_kv, compress_idxs = self._compress_kv(x, qr, start_pos, kv.size(1))
            kv = torch.cat([kv, compress_kv], dim=1)
            topk_idxs = torch.cat([topk_idxs, compress_idxs], dim=-1)

        o = sparse_attn(q, kv, self.attn_sink, topk_idxs, self.softmax_scale)
        apply_rope_tail_fast(o, freqs_cis, rd, inverse=True)

        o = o.view(bsz, seqlen, self.n_local_groups, -1)
        act_quant(o, 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
        if self.n_local_groups == 1:
            o = self.wo_a(o.squeeze(2))
            return self.wo_b(o)
        w_deq = dequant_mxfp8_block2d(self.wo_a.weight, self.wo_a.scale).to(o.dtype).view(self.n_local_groups, self.o_lora_rank, -1)
        o = torch.einsum("bsgd,grd->bsgr", o, w_deq)
        return self.wo_b(o.flatten(2))


# ---------------------------------------------------------------------------
# 5. MoE Gate + Lossless FP8 Shared Expert + E8S 2.125-bit Routed Experts
# ---------------------------------------------------------------------------

class Gate(nn.Module):
    def __init__(self, args: ModelArgs, n_routed_experts: int | None = None, n_activated_experts: int | None = None):
        super().__init__()
        self.n_routed_experts = args.n_routed_experts if n_routed_experts is None else n_routed_experts
        self.topk = args.n_activated_experts if n_activated_experts is None else n_activated_experts
        self.score_func = args.score_func
        self.gate_temp = args.gate_temp
        self.norm_topk_prob = args.norm_topk_prob
        self.route_scale = args.route_scale
        self.weight = nn.Parameter(torch.empty(self.n_routed_experts, args.dim, dtype=torch.bfloat16), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(self.n_routed_experts, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if 1 <= x.shape[0] <= 8 and x.is_cuda and x.dtype == torch.bfloat16 and self.score_func == "sqrtsoftplus" and self.norm_topk_prob:
            if x.shape[0] == 1:
                w, idx = DSE8CudaKernels.get(x.device).gate_bf16_topk(
                    x[0], self.weight, self.bias, self.topk, 1.0 / self.gate_temp, self.route_scale
                )
                return w.unsqueeze(0), idx.unsqueeze(0)
            return DSE8CudaKernels.get(x.device).gate_bf16_topk(
                x, self.weight, self.bias, self.topk, 1.0 / self.gate_temp, self.route_scale
            )
        scores = F.linear(x.float(), self.weight.float()) / self.gate_temp
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1)
        elif self.score_func == "sigmoid":
            scores = scores.sigmoid()
        else:
            scores = F.softplus(scores).sqrt()
        indices = (scores + self.bias).topk(self.topk, dim=-1)[1]
        weights = scores.gather(1, indices)
        if self.norm_topk_prob and self.topk > 1:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.route_scale
        return weights, indices


class SharedExpertFP8(nn.Module):
    """8-way TP-sharded lossless FP8 shared expert (8x faster, -1.24 GB VRAM/GPU, fused into MoE all_reduce!)."""

    def __init__(self, dim: int, inter_dim: int, swiglu_limit: float = 10.0):
        super().__init__()
        assert inter_dim % world_size == 0
        part_inter = inter_dim // world_size
        self.w1 = FP8Linear(dim, part_inter)
        self.w3 = FP8Linear(dim, part_inter)
        self.w2 = FP8Linear(part_inter, dim)
        self.swiglu_limit = swiglu_limit

    def forward_s1_into_f32(self, x1d: torch.Tensor, out_f32: torch.Tensor, cu: DSE8CudaKernels):
        gate = cu.fp8_matvec(x1d, self.w1.weight, self.w1.scale)
        up = cu.fp8_matvec(x1d, self.w3.weight, self.w3.scale)
        h = cu.swiglu_clamp_bf16(gate, up, self.swiglu_limit)
        cu.fp8_matvec(h.reshape(-1), self.w2.weight, self.w2.scale, out_f32=out_f32, accumulate=False)

    def forward_small_m_into_f32(self, x2d: torch.Tensor, out_f32: torch.Tensor, cu: DSE8CudaKernels):
        gate = cu.fp8_gemm_small_m(x2d, self.w1.weight, self.w1.scale)
        up = cu.fp8_gemm_small_m(x2d, self.w3.weight, self.w3.scale)
        h = cu.swiglu_clamp_bf16(gate, up, self.swiglu_limit)
        cu.fp8_gemm_small_m(h, self.w2.weight, self.w2.scale, out_f32=out_f32, accumulate=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        gate = self.w1(x).float()
        up = self.w3(x).float()
        if self.swiglu_limit > 0:
            up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
            gate = gate.clamp(max=self.swiglu_limit)
        return self.w2((F.silu(gate) * up).to(dt))


class E8MoE(nn.Module):
    """
    Holds local E8S 2.125-bit experts on each GPU (VRAM or Zero-Copy PCIe DMA)
    plus 8-way TP-sharded lossless FP8 shared expert!
    Supports main layers (384 experts, top-6) AND DSpark/MTP layers (128 experts, top-3),
    plus fused small-M (S=1..8) batched verification & drafting with 1x weight reads!
    """

    def __init__(
        self,
        layer_id: int,
        args: ModelArgs,
        cb_inv_bf16: torch.Tensor,
        in_vram: bool,
        use_triton: bool = True,
        n_routed_experts: int | None = None,
        n_activated_experts: int | None = None,
        file_prefix: str | None = None,
        moe_bits: float = 2.0,
        shapes_1p5_bf16: torch.Tensor | None = None,
        moe_mode: str = "e8_2bit",
    ):
        super().__init__()
        self.layer_id = layer_id
        self.dim = args.dim
        self.swiglu_limit = args.swiglu_limit
        self.n_routed_experts = args.n_routed_experts if n_routed_experts is None else n_routed_experts
        self.n_activated_experts = args.n_activated_experts if n_activated_experts is None else n_activated_experts
        self.file_prefix = f"layer_{layer_id:02d}" if file_prefix is None else file_prefix
        self.n_local_experts = self.n_routed_experts // world_size
        self.experts_start_idx = rank * self.n_local_experts
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.cb_inv_bf16 = cb_inv_bf16
        self.in_vram = in_vram
        self.use_triton = use_triton
        self.moe_bits = moe_bits
        self.moe_mode = moe_mode
        self.shapes_1p5_bf16 = shapes_1p5_bf16

        self.gate = Gate(args, n_routed_experts=self.n_routed_experts, n_activated_experts=self.n_activated_experts)
        self.shared_experts = SharedExpertFP8(args.dim, args.moe_inter_dim, swiglu_limit=args.swiglu_limit)
        self.e8_c1: dict[str, torch.Tensor] = {}
        self.e8_sc: dict[str, torch.Tensor] = {}
        self.e8_sg: dict[str, list[float]] = {}
        self.e8_zc_c1: dict[str, tuple[int, int, int]] = {}
        self.e8_zc_sc: dict[str, tuple[int, int]] = {}
        self.d_c1: dict[str, torch.Tensor] = {}
        self.d_sc: dict[str, torch.Tensor] = {}
        self.d_sg: dict[str, torch.Tensor] = {}
        # 24D Algebraic Leech (L24S 2.250 bpp & L24A-38 1.583 bpp) storage & GPU pointer tables
        self.l24_lo: dict[str, torch.Tensor] = {}
        self.l24_hi: dict[str, torch.Tensor] = {}
        self.l24_g6: dict[str, torch.Tensor] = {}
        self.l24_gb: dict[str, torch.Tensor] = {}
        self.d_lo: dict[str, torch.Tensor] = {}
        self.d_hi: dict[str, torch.Tensor] = {}
        self.d_g6: dict[str, torch.Tensor] = {}
        self.d_gb: dict[str, torch.Tensor] = {}
        self.l24a_lo: dict[str, torch.Tensor] = {}
        self.l24a_hi6: dict[str, torch.Tensor] = {}
        self.l24a_rsc: dict[str, torch.Tensor] = {}
        self.l24a_glut: dict[str, torch.Tensor] = {}
        self.d_hi6: dict[str, torch.Tensor] = {}
        self.d_rsc: dict[str, torch.Tensor] = {}
        self.d_glut: dict[str, torch.Tensor] = {}
        self._gpu_driven_ok: bool = False
        self._stage_slots: dict[str, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        self._stage_idx: dict[str, int] = {"w1": 0, "w3": 0, "w2": 0}

    def load_e8_moe(self, moe_dir: Path, device: torch.device, shared_stage: dict | None = None):
        st, en = self.experts_start_idx, self.experts_end_idx
        gpu_ok = True
        if self.moe_mode == "leech24":
            for proj in ("w1", "w3", "w2"):
                f = moe_dir / f"{self.file_prefix}_{proj}.safetensors"
                with safe_open(str(f), framework="pt", device="cpu") as sf:
                    lo = sf.get_slice("codes_lo")[st:en].contiguous()
                    hi = sf.get_slice("codes_hi")[st:en].contiguous()
                    g6 = sf.get_slice("gains_6b")[st:en].contiguous()
                    gb = sf.get_slice("g_bounds")[st:en].contiguous()
                # Always place tiny g_bounds [n_local, 2] fp16 (<= 192 B!) directly in VRAM!
                gb_gpu = gb.to(device, non_blocking=True)
                self.l24_gb[proj] = gb_gpu
                gb_ptrs = [gb_gpu[i].data_ptr() for i in range(self.n_local_experts)]
                if self.in_vram:
                    lo_g = lo.to(device, non_blocking=True)
                    hi_g = hi.to(device, non_blocking=True)
                    g6_g = g6.to(device, non_blocking=True)
                    self.l24_lo[proj] = lo_g
                    self.l24_hi[proj] = hi_g
                    self.l24_g6[proj] = g6_g
                    lo_ptrs = [lo_g[i].data_ptr() for i in range(self.n_local_experts)]
                    hi_ptrs = [hi_g[i].data_ptr() for i in range(self.n_local_experts)]
                    g6_ptrs = [g6_g[i].data_ptr() for i in range(self.n_local_experts)]
                else:
                    self.l24_lo[proj] = lo
                    self.l24_hi[proj] = hi
                    self.l24_g6[proj] = g6
                    d_lo = CudaModule.register_zero_copy(lo)
                    d_hi = CudaModule.register_zero_copy(hi)
                    d_g6 = CudaModule.register_zero_copy(g6)
                    if d_lo is not None and d_hi is not None and d_g6 is not None:
                        st_lo = lo[0].numel() * lo.element_size()
                        st_hi = hi[0].numel() * hi.element_size()
                        st_g6 = g6[0].numel() * g6.element_size()
                        lo_ptrs = [d_lo + i * st_lo for i in range(self.n_local_experts)]
                        hi_ptrs = [d_hi + i * st_hi for i in range(self.n_local_experts)]
                        g6_ptrs = [d_g6 + i * st_g6 for i in range(self.n_local_experts)]
                    else:
                        gpu_ok = False
                        lo_ptrs = hi_ptrs = g6_ptrs = []
                if lo_ptrs:
                    self.d_lo[proj] = torch.from_numpy(np.asarray(lo_ptrs, dtype=np.uint64).view(np.int64)).to(device)
                    self.d_hi[proj] = torch.from_numpy(np.asarray(hi_ptrs, dtype=np.uint64).view(np.int64)).to(device)
                    self.d_g6[proj] = torch.from_numpy(np.asarray(g6_ptrs, dtype=np.uint64).view(np.int64)).to(device)
                    self.d_gb[proj] = torch.from_numpy(np.asarray(gb_ptrs, dtype=np.uint64).view(np.int64)).to(device)
            self._gpu_driven_ok = gpu_ok and (self.n_local_experts <= 48)
            return
        if self.moe_mode == "leech24_1p5bit":
            for proj in ("w1", "w3", "w2"):
                f = moe_dir / f"{self.file_prefix}_{proj}.safetensors"
                with safe_open(str(f), framework="pt", device="cpu") as sf:
                    lo = sf.get_slice("codes_lo")[st:en].contiguous()
                    hi6 = sf.get_slice("codes_hi6")[st:en].contiguous()
                    rsc = sf.get_slice("row_sc")[st:en].contiguous()
                    glut = sf.get_slice("g_lut")[st:en].contiguous()
                glut_g = glut.to(device, non_blocking=True)
                self.l24a_glut[proj] = glut_g
                glut_ptrs = [glut_g[i].data_ptr() for i in range(self.n_local_experts)]
                if self.in_vram:
                    lo_g = lo.to(device, non_blocking=True)
                    hi6_g = hi6.to(device, non_blocking=True)
                    rsc_g = rsc.to(device, non_blocking=True)
                    self.l24a_lo[proj] = lo_g
                    self.l24a_hi6[proj] = hi6_g
                    self.l24a_rsc[proj] = rsc_g
                    lo_ptrs = [lo_g[i].data_ptr() for i in range(self.n_local_experts)]
                    hi6_ptrs = [hi6_g[i].data_ptr() for i in range(self.n_local_experts)]
                    rsc_ptrs = [rsc_g[i].data_ptr() for i in range(self.n_local_experts)]
                else:
                    self.l24a_lo[proj] = lo
                    self.l24a_hi6[proj] = hi6
                    self.l24a_rsc[proj] = rsc
                    d_lo = CudaModule.register_zero_copy(lo)
                    d_hi6 = CudaModule.register_zero_copy(hi6)
                    d_rsc = CudaModule.register_zero_copy(rsc)
                    if d_lo is not None and d_hi6 is not None and d_rsc is not None:
                        st_lo = lo[0].numel() * lo.element_size()
                        st_hi6 = hi6[0].numel() * hi6.element_size()
                        st_rsc = rsc[0].numel() * rsc.element_size()
                        lo_ptrs = [d_lo + i * st_lo for i in range(self.n_local_experts)]
                        hi6_ptrs = [d_hi6 + i * st_hi6 for i in range(self.n_local_experts)]
                        rsc_ptrs = [d_rsc + i * st_rsc for i in range(self.n_local_experts)]
                    else:
                        gpu_ok = False
                        lo_ptrs = hi6_ptrs = rsc_ptrs = []
                if lo_ptrs:
                    self.d_lo[proj] = torch.from_numpy(np.asarray(lo_ptrs, dtype=np.uint64).view(np.int64)).to(device)
                    self.d_hi6[proj] = torch.from_numpy(np.asarray(hi6_ptrs, dtype=np.uint64).view(np.int64)).to(device)
                    self.d_rsc[proj] = torch.from_numpy(np.asarray(rsc_ptrs, dtype=np.uint64).view(np.int64)).to(device)
                    self.d_glut[proj] = torch.from_numpy(np.asarray(glut_ptrs, dtype=np.uint64).view(np.int64)).to(device)
            self._gpu_driven_ok = gpu_ok and (self.n_local_experts <= 48)
            return
        code_key = "c12" if self.moe_bits == 1.5 else "c1"
        for proj in ("w1", "w3", "w2"):
            f = moe_dir / f"{self.file_prefix}_{proj}.safetensors"
            with safe_open(str(f), framework="pt", device="cpu") as sf:
                c1 = sf.get_slice(code_key)[st:en].contiguous()
                sc = sf.get_slice("scales")[st:en].contiguous()
                sg = sf.get_slice("s_global")[st:en].tolist()
            if self.in_vram:
                self.e8_c1[proj] = c1.to(device, non_blocking=True)
                self.e8_sc[proj] = sc.to(device, non_blocking=True)
                c1_ptrs = [self.e8_c1[proj][i].data_ptr() for i in range(self.n_local_experts)]
                sc_ptrs = [self.e8_sc[proj][i].data_ptr() for i in range(self.n_local_experts)]
            else:
                self.e8_c1[proj] = c1
                self.e8_sc[proj] = sc
                d_c1 = CudaModule.register_zero_copy(c1)
                d_sc = CudaModule.register_zero_copy(sc)
                if d_c1 is not None and d_sc is not None:
                    st_c1 = c1[0].numel() * c1.element_size()
                    st_sc = sc[0].numel() * sc.element_size()
                    self.e8_zc_c1[proj] = (d_c1, st_c1, int(c1.shape[1]))
                    self.e8_zc_sc[proj] = (d_sc, st_sc)
                    c1_ptrs = [d_c1 + i * st_c1 for i in range(self.n_local_experts)]
                    sc_ptrs = [d_sc + i * st_sc for i in range(self.n_local_experts)]
                else:
                    gpu_ok = False
                    c1_ptrs = []
                    sc_ptrs = []
                    if shared_stage is not None:
                        if proj not in shared_stage:
                            shared_stage[proj] = [
                                (
                                    torch.empty(c1.shape[1:], dtype=c1.dtype, pin_memory=True),
                                    torch.empty(sc.shape[1:], dtype=sc.dtype, pin_memory=True),
                                    torch.empty(c1.shape[1:], dtype=c1.dtype, device=device),
                                    torch.empty(sc.shape[1:], dtype=sc.dtype, device=device),
                                )
                                for _ in range(4)
                            ]
                        self._stage_slots[proj] = shared_stage[proj]
            self.e8_sg[proj] = [float(v) for v in sg]
            if c1_ptrs:
                self.d_c1[proj] = torch.from_numpy(np.asarray(c1_ptrs, dtype=np.uint64).view(np.int64)).to(device)
                self.d_sc[proj] = torch.from_numpy(np.asarray(sc_ptrs, dtype=np.uint64).view(np.int64)).to(device)
                self.d_sg[proj] = torch.tensor(self.e8_sg[proj], dtype=torch.float32, device=device)
        self._gpu_driven_ok = gpu_ok and (self.n_local_experts <= 48)

    def _get_e8_ptrs(self, proj: str, loc_i: int, dev: torch.device) -> tuple[int, int, int, float]:
        if self.in_vram:
            c1 = self.e8_c1[proj][loc_i]
            sc = self.e8_sc[proj][loc_i]
            return c1.data_ptr(), sc.data_ptr(), int(c1.shape[0]), self.e8_sg[proj][loc_i]
        zc = self.e8_zc_c1.get(proj)
        if zc is not None:
            b_c1, st_c1, M = zc
            b_sc, st_sc = self.e8_zc_sc[proj]
            return b_c1 + loc_i * st_c1, b_sc + loc_i * st_sc, M, self.e8_sg[proj][loc_i]
        c1, sc, sg = self._get_mat(proj, loc_i, dev)
        return c1.data_ptr(), sc.data_ptr(), int(c1.shape[0]), sg

    def _run_e8_s1(
        self, cu: DSE8CudaKernels, x_rot: torch.Tensor, proj: str, loc_i: int, dev: torch.device,
        out_f32: torch.Tensor | None = None, accumulate: bool = False,
    ) -> torch.Tensor:
        c1_p, sc_p, M, sg = self._get_e8_ptrs(proj, loc_i, dev)
        return cu.e8s_matvec_ptr(x_rot, c1_p, sc_p, M, sg, out_f32, accumulate)

    def _run_e8_small_m(
        self, cu: DSE8CudaKernels, x_rot: torch.Tensor, proj: str, loc_i: int, dev: torch.device, B_tok: int,
        out_f32: torch.Tensor | None = None, accumulate: bool = False,
        in_idx_packed: int = 0xFFFFFFFF, out_idx_packed: int = 0xFFFFFFFF,
    ) -> torch.Tensor:
        c1_p, sc_p, M, sg = self._get_e8_ptrs(proj, loc_i, dev)
        return cu.e8s_gemm_small_m_ptr(
            x_rot, c1_p, sc_p, M, sg, B_tok, out_f32, accumulate, in_idx_packed, out_idx_packed
        )

    def _get_l24_mat(self, proj: str, loc_i: int, device: torch.device):
        if self.in_vram:
            return self.l24_lo[proj][loc_i], self.l24_hi[proj][loc_i], self.l24_g6[proj][loc_i], self.l24_gb[proj][loc_i]
        return (
            self.l24_lo[proj][loc_i].to(device, non_blocking=True),
            self.l24_hi[proj][loc_i].to(device, non_blocking=True),
            self.l24_g6[proj][loc_i].to(device, non_blocking=True),
            self.l24_gb[proj][loc_i],
        )

    def _get_l24a_mat(self, proj: str, loc_i: int, device: torch.device):
        if self.in_vram:
            return self.l24a_lo[proj][loc_i], self.l24a_hi6[proj][loc_i], self.l24a_rsc[proj][loc_i], self.l24a_glut[proj][loc_i]
        return (
            self.l24a_lo[proj][loc_i].to(device, non_blocking=True),
            self.l24a_hi6[proj][loc_i].to(device, non_blocking=True),
            self.l24a_rsc[proj][loc_i].to(device, non_blocking=True),
            self.l24a_glut[proj][loc_i],
        )

    def _get_mat(self, proj: str, loc_i: int, device: torch.device):
        if self.in_vram:
            return self.e8_c1[proj][loc_i], self.e8_sc[proj][loc_i], self.e8_sg[proj][loc_i]
        if proj not in self._stage_slots:
            return (
                self.e8_c1[proj][loc_i].to(device, non_blocking=True),
                self.e8_sc[proj][loc_i].to(device, non_blocking=True),
                self.e8_sg[proj][loc_i],
            )
        sl = self._stage_idx[proj]
        self._stage_idx[proj] = (sl + 1) & 3
        sc1, ssc, gc1, gsc = self._stage_slots[proj][sl]
        sc1.copy_(self.e8_c1[proj][loc_i])
        ssc.copy_(self.e8_sc[proj][loc_i])
        gc1.copy_(sc1, non_blocking=True)
        gsc.copy_(ssc, non_blocking=True)
        return gc1, gsc, self.e8_sg[proj][loc_i]

    def forward(self, x: torch.Tensor, prof: dict | None = None) -> torch.Tensor:
        shape = x.size()
        x2d = x.view(-1, self.dim)
        S = x2d.shape[0]
        dev = x2d.device
        cu = DSE8CudaKernels.get(dev)
        t0 = time.perf_counter() if prof is not None else 0.0
        weights, indices = self.gate(x2d)

        if 1 <= S <= 8 and self._gpu_driven_ok:
            # v8 Zero-Sync GPU-Driven Fused 3-Kernel E8S MoE (0 .tolist(), 0 Python loops, 100% CUDA Graph safe!)
            x_rot = cu.fwht256(x2d)
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_gate"] += time.perf_counter() - t0
                t2 = time.perf_counter()
            y = cu._moe_y_f32[:S]
            if S == 1:
                self.shared_experts.forward_s1_into_f32(x2d[0], y, cu)
            else:
                self.shared_experts.forward_small_m_into_f32(x2d, y, cu)
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_shared"] += time.perf_counter() - t2
                t1 = time.perf_counter()
            if self.moe_mode == "leech24":
                DSL24SCudaKernels.get(dev).moe_l24s_gpu_driven(
                    cu, x_rot, indices, weights,
                    self.d_lo["w1"], self.d_hi["w1"], self.d_g6["w1"], self.d_gb["w1"],
                    self.d_lo["w3"], self.d_hi["w3"], self.d_g6["w3"], self.d_gb["w3"],
                    self.d_lo["w2"], self.d_hi["w2"], self.d_g6["w2"], self.d_gb["w2"],
                    y, S, self.n_activated_experts, self.experts_start_idx, self.experts_end_idx, self.swiglu_limit,
                )
            elif self.moe_mode == "leech24_1p5bit":
                DSL24A38CudaKernels.get(dev).moe_l24a38_gpu_driven(
                    cu, DSL24SCudaKernels.get(dev), x_rot, indices, weights,
                    self.d_lo["w1"], self.d_hi6["w1"], self.d_rsc["w1"], self.d_glut["w1"],
                    self.d_lo["w3"], self.d_hi6["w3"], self.d_rsc["w3"], self.d_glut["w3"],
                    self.d_lo["w2"], self.d_hi6["w2"], self.d_rsc["w2"], self.d_glut["w2"],
                    y, S, self.n_activated_experts, self.experts_start_idx, self.experts_end_idx, self.swiglu_limit,
                )
            elif self.moe_bits == 1.5:
                cu.moe_e8s_1p5bit_gpu_driven(
                    x_rot, indices, weights,
                    self.d_c1["w1"], self.d_sc["w1"], self.d_sg["w1"],
                    self.d_c1["w3"], self.d_sc["w3"], self.d_sg["w3"],
                    self.d_c1["w2"], self.d_sc["w2"], self.d_sg["w2"],
                    self.shapes_1p5_bf16,
                    y, S, self.n_activated_experts, self.experts_start_idx, self.experts_end_idx, self.swiglu_limit,
                )
            else:
                cu.moe_e8s_2bit_gpu_driven(
                    x_rot, indices, weights,
                    self.d_c1["w1"], self.d_sc["w1"], self.d_sg["w1"],
                    self.d_c1["w3"], self.d_sc["w3"], self.d_sg["w3"],
                    self.d_c1["w2"], self.d_sc["w2"], self.d_sg["w2"],
                    y, S, self.n_activated_experts, self.experts_start_idx, self.experts_end_idx, self.swiglu_limit,
                )
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_exp_vram" if self.in_vram else "moe_exp_cpu"] += time.perf_counter() - t1
                t3 = time.perf_counter()
            if world_size > 1:
                if use_shm_ar:
                    out_bf16 = cu.shm_allreduce_bf16(cu._ar_out_bf16[:S], in_f32=y)
                    if prof is not None:
                        torch.cuda.synchronize(dev)
                        prof["moe_ar"] += time.perf_counter() - t3
                    return out_bf16.view(shape)
                dist.all_reduce(y)
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_ar"] += time.perf_counter() - t3
            return y.to(torch.bfloat16).view(shape)
        elif S == 1:
            x_rot = cu.fwht256(x2d)
            act_ids = indices[0].tolist()
            w_row = weights[0]
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_gate"] += time.perf_counter() - t0
                t2 = time.perf_counter()
            y = cu._moe_y_f32[:1]
            self.shared_experts.forward_s1_into_f32(x2d[0], y, cu)
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_shared"] += time.perf_counter() - t2
                t1 = time.perf_counter()
            for top_k, global_i in enumerate(act_ids):
                if not (self.experts_start_idx <= global_i < self.experts_end_idx):
                    continue
                loc_i = global_i - self.experts_start_idx
                gate = self._run_e8_s1(cu, x_rot[0], "w1", loc_i, dev)
                up = self._run_e8_s1(cu, x_rot[0], "w3", loc_i, dev)
                h_rot = cu.swiglu_clamp_fwht256_f32(gate, up, w_row[top_k : top_k + 1], self.swiglu_limit, do_fwht=True)
                self._run_e8_s1(cu, h_rot[0], "w2", loc_i, dev, out_f32=y[0], accumulate=True)
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_exp_vram" if self.in_vram else "moe_exp_cpu"] += time.perf_counter() - t1
                t3 = time.perf_counter()
            if world_size > 1:
                dist.all_reduce(y)
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_ar"] += time.perf_counter() - t3
            return y.to(torch.bfloat16).view(shape)
        elif S <= 8:
            # Batched S=2..8 fast path (DSpark draft S=5 & Main verify S=6!): 1x weight read, ZERO H2D weight race!
            x_rot = cu.fwht256(x2d)
            idx_list = indices.tolist()
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_gate"] += time.perf_counter() - t0
                t2 = time.perf_counter()
            y = cu._moe_y_f32[:S]
            self.shared_experts.forward_small_m_into_f32(x2d, y, cu)
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_shared"] += time.perf_counter() - t2
                t1 = time.perf_counter()

            topk = self.n_activated_experts
            local_hits: dict[int, list[tuple[int, int]]] = {}
            st_e, en_e = self.experts_start_idx, self.experts_end_idx
            for t_i in range(S):
                row_ids = idx_list[t_i]
                for k_i in range(topk):
                    gid = row_ids[k_i]
                    if st_e <= gid < en_e:
                        loc_i = gid - st_e
                        lst = local_hits.get(loc_i)
                        if lst is None:
                            local_hits[loc_i] = [(t_i, k_i)]
                        else:
                            lst.append((t_i, k_i))

            for loc_i, hits in local_hits.items():
                n_act = len(hits)
                if n_act == 1:
                    t0_i, k0_i = hits[0]
                    w_packed = (t0_i * topk + k0_i) & 0xFF
                    gate = self._run_e8_s1(cu, x_rot[t0_i], "w1", loc_i, dev)
                    up = self._run_e8_s1(cu, x_rot[t0_i], "w3", loc_i, dev)
                    h_rot = cu.swiglu_clamp_fwht256_f32(gate, up, weights, self.swiglu_limit, do_fwht=True, w_idx_packed=w_packed)
                    self._run_e8_s1(cu, h_rot[0], "w2", loc_i, dev, out_f32=y[t0_i], accumulate=True)
                else:
                    packed = 0
                    w_packed = 0
                    for m_i, (t_i, k_i) in enumerate(hits):
                        packed |= (t_i & 0xF) << (m_i * 4)
                        w_packed |= ((t_i * topk + k_i) & 0xFF) << (m_i * 8)
                    gate = self._run_e8_small_m(cu, x_rot, "w1", loc_i, dev, n_act, in_idx_packed=packed)
                    up = self._run_e8_small_m(cu, x_rot, "w3", loc_i, dev, n_act, in_idx_packed=packed)
                    h_rot = cu.swiglu_clamp_fwht256_f32(gate, up, weights, self.swiglu_limit, do_fwht=True, w_idx_packed=w_packed)
                    self._run_e8_small_m(cu, h_rot, "w2", loc_i, dev, n_act, out_f32=y, accumulate=True, out_idx_packed=packed)

            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_exp_vram" if self.in_vram else "moe_exp_cpu"] += time.perf_counter() - t1
                t3 = time.perf_counter()
            if world_size > 1:
                dist.all_reduce(y)
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_ar"] += time.perf_counter() - t3
            return y.to(torch.bfloat16).view(shape)
        elif self._gpu_driven_ok:
            # Fast zero-extra-VRAM chunked GPU-driven prefill: 2.4-14x faster & saves ~80 MB vs dense BF16 decode!
            y_all = torch.empty((S, self.dim), dtype=torch.float32, device=dev)
            idx_i32 = indices.to(torch.int32).contiguous()
            w_f32 = weights.float().contiguous()
            for st_c in range(0, S, 6):
                en_c = min(st_c + 6, S)
                cs = en_c - st_c
                xc = x2d[st_c:en_c].contiguous()
                wc = w_f32[st_c:en_c]
                ic = idx_i32[st_c:en_c]
                xc_rot = cu.fwht256(xc)
                yc = cu._moe_y_f32[:cs]
                if cs == 1:
                    self.shared_experts.forward_s1_into_f32(xc[0], yc, cu)
                else:
                    self.shared_experts.forward_small_m_into_f32(xc, yc, cu)
                if self.moe_mode == "leech24":
                    DSL24SCudaKernels.get(dev).moe_l24s_gpu_driven(
                        cu, xc_rot, ic, wc,
                        self.d_lo["w1"], self.d_hi["w1"], self.d_g6["w1"], self.d_gb["w1"],
                        self.d_lo["w3"], self.d_hi["w3"], self.d_g6["w3"], self.d_gb["w3"],
                        self.d_lo["w2"], self.d_hi["w2"], self.d_g6["w2"], self.d_gb["w2"],
                        yc, cs, self.n_activated_experts, self.experts_start_idx, self.experts_end_idx, self.swiglu_limit,
                    )
                elif self.moe_mode == "leech24_1p5bit":
                    DSL24A38CudaKernels.get(dev).moe_l24a38_gpu_driven(
                        cu, DSL24SCudaKernels.get(dev), xc_rot, ic, wc,
                        self.d_lo["w1"], self.d_hi6["w1"], self.d_rsc["w1"], self.d_glut["w1"],
                        self.d_lo["w3"], self.d_hi6["w3"], self.d_rsc["w3"], self.d_glut["w3"],
                        self.d_lo["w2"], self.d_hi6["w2"], self.d_rsc["w2"], self.d_glut["w2"],
                        yc, cs, self.n_activated_experts, self.experts_start_idx, self.experts_end_idx, self.swiglu_limit,
                    )
                elif self.moe_bits == 1.5:
                    cu.moe_e8s_1p5bit_gpu_driven(
                        xc_rot, ic, wc,
                        self.d_c1["w1"], self.d_sc["w1"], self.d_sg["w1"],
                        self.d_c1["w3"], self.d_sc["w3"], self.d_sg["w3"],
                        self.d_c1["w2"], self.d_sc["w2"], self.d_sg["w2"],
                        self.shapes_1p5_bf16,
                        yc, cs, self.n_activated_experts, self.experts_start_idx, self.experts_end_idx, self.swiglu_limit,
                    )
                else:
                    cu.moe_e8s_2bit_gpu_driven(
                        xc_rot, ic, wc,
                        self.d_c1["w1"], self.d_sc["w1"], self.d_sg["w1"],
                        self.d_c1["w3"], self.d_sc["w3"], self.d_sg["w3"],
                        self.d_c1["w2"], self.d_sc["w2"], self.d_sg["w2"],
                        yc, cs, self.n_activated_experts, self.experts_start_idx, self.experts_end_idx, self.swiglu_limit,
                    )
                y_all[st_c:en_c].copy_(yc)
            if world_size > 1:
                dist.all_reduce(y_all)
            return y_all.to(torch.bfloat16).view(shape)
        else:
            y = torch.zeros_like(x2d, dtype=torch.float32)
            x_rot = fwht_block_last_dim(x2d.float(), 256).to(torch.bfloat16)
            counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
            if prof is not None:
                torch.cuda.synchronize(dev)
                prof["moe_gate"] += time.perf_counter() - t0
                t1 = time.perf_counter()
            lker = DSL24SCudaKernels.get(dev) if self.moe_mode in ("leech24", "leech24_1p5bit") else None
            lker38 = DSL24A38CudaKernels.get(dev) if self.moe_mode == "leech24_1p5bit" else None
            for global_i in range(self.experts_start_idx, self.experts_end_idx):
                if counts[global_i] == 0:
                    continue
                loc_i = global_i - self.experts_start_idx
                idx, top = torch.where(indices == global_i)
                xr = x_rot[idx]
                w = weights[idx, top, None]

                if self.moe_mode == "leech24":
                    lo1, hi1, g61, gb1 = self._get_l24_mat("w1", loc_i, dev)
                    W1_bf = lker.decode_matrix_bf16(lo1, hi1, g61, gb1, M=2304)
                    gate = F.linear(xr, W1_bf).float()
                    lo3, hi3, g63, gb3 = self._get_l24_mat("w3", loc_i, dev)
                    W3_bf = lker.decode_matrix_bf16(lo3, hi3, g63, gb3, M=2304)
                    up = F.linear(xr, W3_bf).float()
                    if self.swiglu_limit > 0:
                        up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
                        gate = gate.clamp(max=self.swiglu_limit)
                    h = (F.silu(gate) * up) * w
                    h_rot = fwht_block_last_dim(h, 256).to(torch.bfloat16)
                    lo2, hi2, g62, gb2 = self._get_l24_mat("w2", loc_i, dev)
                    W2_bf = lker.decode_matrix_bf16(lo2, hi2, g62, gb2, M=5120)
                    y[idx] += F.linear(h_rot, W2_bf).float()
                    continue
                if self.moe_mode == "leech24_1p5bit":
                    lo1, hi1, rs1, gl1 = self._get_l24a_mat("w1", loc_i, dev)
                    W1_bf = lker38.decode_matrix_bf16(lker, lo1, hi1, rs1, gl1, M=2304)
                    gate = F.linear(xr, W1_bf).float()
                    lo3, hi3, rs3, gl3 = self._get_l24a_mat("w3", loc_i, dev)
                    W3_bf = lker38.decode_matrix_bf16(lker, lo3, hi3, rs3, gl3, M=2304)
                    up = F.linear(xr, W3_bf).float()
                    if self.swiglu_limit > 0:
                        up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
                        gate = gate.clamp(max=self.swiglu_limit)
                    h = (F.silu(gate) * up) * w
                    h_rot = fwht_block_last_dim(h, 256).to(torch.bfloat16)
                    lo2, hi2, rs2, gl2 = self._get_l24a_mat("w2", loc_i, dev)
                    W2_bf = lker38.decode_matrix_bf16(lker, lo2, hi2, rs2, gl2, M=5120)
                    y[idx] += F.linear(h_rot, W2_bf).float()
                    continue

                tc0 = time.perf_counter() if prof is not None else 0.0
                c1_1, sc_1, sg_1 = self._get_mat("w1", loc_i, dev)
                if self.moe_bits == 1.5:
                    gate = e8s_1p5bit_linear_rot(xr, c1_1, sc_1, sg_1, self.cb_inv_bf16)
                else:
                    gate = e8s_2bit_linear_rot(xr, c1_1, sc_1, sg_1, self.cb_inv_bf16, use_triton=self.use_triton)
                c1_3, sc_3, sg_3 = self._get_mat("w3", loc_i, dev)
                if prof is not None and not self.in_vram:
                    torch.cuda.synchronize(dev)
                    prof["moe_h2d"] += time.perf_counter() - tc0
                if self.moe_bits == 1.5:
                    up = e8s_1p5bit_linear_rot(xr, c1_3, sc_3, sg_3, self.cb_inv_bf16)
                else:
                    up = e8s_2bit_linear_rot(xr, c1_3, sc_3, sg_3, self.cb_inv_bf16, use_triton=self.use_triton)
                if self.swiglu_limit > 0:
                    up = up.clamp(-self.swiglu_limit, self.swiglu_limit)
                    gate = gate.clamp(max=self.swiglu_limit)
                h = (F.silu(gate) * up) * w
                h_rot = fwht_block_last_dim(h, 256).to(torch.bfloat16)

                tc1 = time.perf_counter() if prof is not None else 0.0
                c1_2, sc_2, sg_2 = self._get_mat("w2", loc_i, dev)
                if prof is not None and not self.in_vram:
                    torch.cuda.synchronize(dev)
                    prof["moe_h2d"] += time.perf_counter() - tc1
                if self.moe_bits == 1.5:
                    out = e8s_1p5bit_linear_rot(h_rot, c1_2, sc_2, sg_2, self.cb_inv_bf16)
                else:
                    out = e8s_2bit_linear_rot(h_rot, c1_2, sc_2, sg_2, self.cb_inv_bf16, use_triton=self.use_triton)
                y[idx] += out
            y += self.shared_experts(x2d).float()
            if world_size > 1:
                dist.all_reduce(y)
            return y.type_as(x).view(shape)


# ---------------------------------------------------------------------------
# 6. Hyper-Connections Block & Full Transformer
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(
        self,
        layer_id: int,
        args: ModelArgs,
        engram_layout: EngramLayout | None,
        model_dir: Path,
        cb_inv_bf16: torch.Tensor,
        e8_engram_lut: torch.Tensor,
        in_vram: bool,
        use_triton: bool = True,
        disable_engram: bool = False,
        moe_bits: float = 2.0,
        shapes_1p5_bf16: torch.Tensor | None = None,
        moe_mode: str = "e8_2bit",
    ):
        super().__init__()
        self.layer_id = layer_id
        self.norm_eps = args.norm_eps
        self.hc_mult = hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps

        self.attn = Attention(layer_id, args)
        self.ffn = E8MoE(
            layer_id, args, cb_inv_bf16, in_vram=in_vram, use_triton=use_triton,
            moe_bits=moe_bits, shapes_1p5_bf16=shapes_1p5_bf16, moe_mode=moe_mode,
        )
        self.engram = (
            E8EngramLayer(args, layer_id, engram_layout, model_dir, e8_engram_lut, disable=disable_engram)
            if (engram_layout is not None and layer_id in engram_layout.layer_ids)
            else None
        )
        self.attn_norm = RMSNorm(args.dim, self.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, self.norm_eps)

        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * args.dim
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)

    def hc_mixes(self, x, hc_fn, hc_scale, hc_base):
        if x.shape[0] == 1 and 1 <= x.shape[1] <= 8 and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
            return DSE8CudaKernels.get(x.device).hc_mixes_fused(
                x, hc_fn, hc_scale, hc_base, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps
            )
        S = x.shape[1]
        if S > 64:
            mixes = torch.empty((x.shape[0], S, hc_fn.shape[0]), dtype=torch.float32, device=x.device)
            for st in range(0, S, 64):
                en = min(st + 64, S)
                xf = x[:, st:en].flatten(2).float()
                rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
                mixes[:, st:en] = F.linear(xf, hc_fn) * rsqrt
                del xf, rsqrt
        else:
            xf = x.flatten(2).float()
            rsqrt = torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.norm_eps)
            mixes = F.linear(xf, hc_fn) * rsqrt
        return hc_split_sinkhorn(mixes, hc_scale, hc_base, self.hc_mult, self.hc_sinkhorn_iters, self.hc_eps)

    def hc_pre(self, x, pre_mix):
        return torch.sum(pre_mix.unsqueeze(-1) * x.float(), dim=2).to(x.dtype)

    def hc_post(self, x, residual, post, comb):
        y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)
        return y.type_as(x)

    def forward(self, x: torch.Tensor, start_pos: int, pre_mix: torch.Tensor, prof: dict | None = None):
        dev = x.device
        cu = DSE8CudaKernels.get(dev)
        t0 = time.perf_counter() if prof is not None else 0.0
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x_in = cu.hc_pre_rmsnorm(x, pre_mix, self.attn_norm.weight, self.norm_eps)
        if prof is not None:
            torch.cuda.synchronize(dev)
            prof["hc"] += time.perf_counter() - t0
            t1 = time.perf_counter()
        x = self.attn(x_in, start_pos)
        if prof is not None:
            torch.cuda.synchronize(dev)
            prof["attn"] += time.perf_counter() - t1
            t2 = time.perf_counter()
        x = cu.hc_post(x, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x_ffn_in = cu.hc_pre_rmsnorm(x, attn_pre, self.ffn_norm.weight, self.norm_eps)
        if prof is not None:
            torch.cuda.synchronize(dev)
            prof["hc"] += time.perf_counter() - t2
        x = self.ffn(x_ffn_in, prof=prof)
        t3 = time.perf_counter() if prof is not None else 0.0
        x = cu.hc_post(x, residual, ffn_post, ffn_comb)
        if prof is not None:
            torch.cuda.synchronize(dev)
            prof["hc"] += time.perf_counter() - t3
        return x, ffn_pre

    def forward_dyn(self, x: torch.Tensor, d_pos: torch.Tensor, pre_mix: torch.Tensor):
        """100% CUDA-Graph-safe Block forward reading GPU-side d_pos."""
        cu = DSE8CudaKernels.get(x.device)
        residual = x
        attn_pre, attn_post, attn_comb = self.hc_mixes(x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        x_in = cu.hc_pre_rmsnorm(x, pre_mix, self.attn_norm.weight, self.norm_eps)
        x = self.attn._forward_verify_dyn(x_in, d_pos)
        x = cu.hc_post(x, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = self.hc_mixes(x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x_ffn_in = cu.hc_pre_rmsnorm(x, attn_pre, self.ffn_norm.weight, self.norm_eps)
        x = self.ffn(x_ffn_in)
        x = cu.hc_post(x, residual, ffn_post, ffn_comb)
        return x, ffn_pre


# ---------------------------------------------------------------------------
# 6b. Native 3-Layer DSpark / MTP Speculative Drafting Modules (mtp.0..2)
# ---------------------------------------------------------------------------

class DSparkAttention(Attention):
    """Exact bit-faithful DSpark sliding-window + bidirectional 5-token draft block attention."""

    def __init__(self, layer_id: int, args: ModelArgs):
        super().__init__(layer_id, args)
        assert self.compress_ratio == 0
        self.register_buffer("_draft_kv", torch.zeros(8, self.head_dim, dtype=torch.bfloat16), persistent=False)

    def forward(self, x: torch.Tensor, start_pos: int, main_x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, _ = main_x.size()
        win = self.window_size
        rd = self.rope_head_dim

        if start_pos == 0:
            main_freqs = self.freqs_cis[:seqlen]
            main_kv = self.kv_norm(self.wkv(main_x))
            apply_rope_tail_fast(main_kv, main_freqs, rd)
            act_quant(main_kv, 32, "ue8m0", torch.float8_e8m0fnu, inplace=True)
            if seqlen <= win:
                self.window_kv_cache[:bsz, :seqlen] = main_kv
            else:
                cutoff = seqlen % win
                self.window_kv_cache[:bsz, cutoff:win], self.window_kv_cache[:bsz, :cutoff] = main_kv[:, -win:].split(
                    [win - cutoff, cutoff], dim=1
                )
            return x

        # Decode / Draft step: store `seqlen` (acc in 1..6) accepted main_kv tokens, then run bidirectional S=5 draft!
        cu = DSE8CudaKernels.get(main_x.device)
        main_freqs_f32 = torch.view_as_real(self.freqs_cis[start_pos : start_pos + seqlen]).contiguous()
        main_kv_raw = self.wkv(main_x)
        cu.kv_norm_rope_aq_store(main_kv_raw, self.kv_norm.weight, main_freqs_f32, self._staged_kv[:seqlen], self.eps, S=seqlen)
        st = start_pos % win
        if st + seqlen <= win:
            self.window_kv_cache[0, st : st + seqlen] = self._staged_kv[:seqlen]
        else:
            first = win - st
            self.window_kv_cache[0, st:win] = self._staged_kv[:first]
            self.window_kv_cache[0, : seqlen - first] = self._staged_kv[first:seqlen]

        new_pos = start_pos + seqlen
        block_size = x.size(1)
        draft_freqs_f32 = torch.view_as_real(self.freqs_cis[new_pos : new_pos + block_size]).contiguous()

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        cu.rope_tail_inplace(q, draft_freqs_f32, rd, False, vecs_per_tok=self.n_local_heads)

        draft_kv_raw = self.wkv(x)
        cu.kv_norm_rope_aq_store(draft_kv_raw, self.kv_norm.weight, draft_freqs_f32, self._draft_kv[:block_size], self.eps, S=block_size)

        o = cu.sparse_attn_multi_invrope_aq(
            q, self.window_kv_cache[0], self._draft_kv[:block_size], None, None,
            self.attn_sink, draft_freqs_f32, self.softmax_scale, new_pos,
            is_causal=False, compress_ratio=0, max_cmp=0,
        )
        if self.n_local_groups == 1:
            o_proj = cu.fp8_gemm_small_m(o.reshape(block_size, 4096), self.wo_a.weight, self.wo_a.scale)
            y_f32 = cu.fp8_gemm_small_m(o_proj, self.wo_b.weight, self.wo_b.scale, out_f32=cu._moe_y_f32[:block_size], accumulate=False)
            if world_size > 1:
                if use_shm_ar:
                    return cu.shm_allreduce_bf16(cu._ar_out_bf16[:block_size], in_f32=y_f32).view(1, block_size, self.dim)
                dist.all_reduce(y_f32)
            return y_f32.to(torch.bfloat16).view(1, block_size, self.dim)
        w_deq = dequant_mxfp8_block2d(self.wo_a.weight, self.wo_a.scale).to(o.dtype).view(self.n_local_groups, self.o_lora_rank, -1)
        o2 = torch.einsum("bsgd,grd->bsgr", o.view(1, block_size, self.n_local_groups, -1), w_deq)
        return self.wo_b(o2.flatten(2))

    def forward_dyn(self, x: torch.Tensor, d_pos: torch.Tensor, d_acc: torch.Tensor, main_x_full: torch.Tensor) -> torch.Tensor:
        """100% CUDA-Graph-safe DSpark bidirectional 5-token draft attention with GPU-side d_pos & d_acc."""
        cu = DSE8CudaKernels.get(x.device)
        rd = self.rope_head_dim
        block_size = x.size(1)
        max_acc = main_x_full.size(1)

        main_kv_raw = self.wkv(main_x_full)
        cu.kv_norm_rope_aq_store_dyn(
            main_kv_raw, self.kv_norm.weight, self.freqs_cis_real, d_pos,
            self.window_kv_cache[0], self.eps, S=max_acc,
            d_pos_add=None, d_limit_cnt=d_acc, ring_cap=self.window_size,
        )

        qr = self.q_norm(self.wq_a(x))
        q = self.wq_b(qr).unflatten(-1, (self.n_local_heads, self.head_dim))
        cu.rope_tail_inplace_dyn(q, self.freqs_cis_real, d_pos, d_pos_add=d_acc, rd=rd, inverse=False, vecs_per_tok=self.n_local_heads)

        draft_kv_raw = self.wkv(x)
        cu.kv_norm_rope_aq_store_dyn(
            draft_kv_raw, self.kv_norm.weight, self.freqs_cis_real, d_pos,
            self._draft_kv[:block_size], self.eps, S=block_size,
            d_pos_add=d_acc, d_limit_cnt=None, ring_cap=0,
        )

        o = cu.sparse_attn_multi_dyn(
            q, self.window_kv_cache[0], self._draft_kv[:block_size], None,
            self.attn_sink, self.freqs_cis_real, d_pos, self.softmax_scale,
            is_causal=False, compress_ratio=0, d_pos_add=d_acc,
        )
        o_proj = cu.fp8_gemm_small_m(o.reshape(block_size, 4096), self.wo_a.weight, self.wo_a.scale)
        y_f32 = cu.fp8_gemm_small_m(o_proj, self.wo_b.weight, self.wo_b.scale, out_f32=cu._moe_y_f32[:block_size], accumulate=False)
        if world_size > 1:
            return cu.shm_allreduce_bf16(cu._ar_out_bf16[:block_size], in_f32=y_f32).view(1, block_size, self.dim)
        return y_f32.to(torch.bfloat16).view(1, block_size, self.dim)


class DSparkMarkovHead(nn.Module):
    def __init__(self, vocab_size: int, dspark_markov_rank: int):
        super().__init__()
        # Replicate tiny 66 MB BF16 embed across ranks -> 0 NCCL all_reduce inside 5-step Markov loop!
        self.embed = nn.Embedding(vocab_size, dspark_markov_rank, dtype=torch.bfloat16)
        self.embed.weight.requires_grad_(False)
        self.head = ParallelHead(vocab_size, dspark_markov_rank)


class DSparkConfidenceHead(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, 1, bias=False, dtype=torch.float32)


class DSparkBlock(nn.Module):
    """DSpark speculative stage stored under `mtp.{0,1,2}.*` (128 experts, top-3, 100% VRAM)."""

    def __init__(
        self,
        stage_id: int,
        args: ModelArgs,
        cb_inv_bf16: torch.Tensor,
        use_triton: bool = True,
        mtp_moe_mode: str = "e8_2bit",
    ):
        super().__init__()
        layer_id = args.n_layers + stage_id
        self.stage_id = stage_id
        self.layer_id = layer_id
        self.block_size = args.dspark_block_size
        self.noise_token_id = args.dspark_noise_token_id
        self.norm_eps = args.norm_eps
        self.hc_mult = hc_mult = args.hc_mult
        self.hc_sinkhorn_iters = args.hc_sinkhorn_iters
        self.hc_eps = args.hc_eps

        self.attn = DSparkAttention(layer_id, args)
        self.ffn = E8MoE(
            layer_id,
            args,
            cb_inv_bf16,
            in_vram=True,
            use_triton=use_triton,
            n_routed_experts=args.dspark_n_routed_experts,
            n_activated_experts=args.dspark_n_activated_experts,
            file_prefix=f"mtp_{stage_id}",
            moe_mode=mtp_moe_mode,
        )
        self.attn_norm = RMSNorm(args.dim, self.norm_eps)
        self.ffn_norm = RMSNorm(args.dim, self.norm_eps)

        mix_hc = (2 + hc_mult) * hc_mult
        hc_dim = hc_mult * args.dim
        self.hc_attn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_fn = nn.Parameter(torch.empty(mix_hc, hc_dim, dtype=torch.float32), requires_grad=False)
        self.hc_attn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_base = nn.Parameter(torch.empty(mix_hc, dtype=torch.float32), requires_grad=False)
        self.hc_attn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)
        self.hc_ffn_scale = nn.Parameter(torch.empty(3, dtype=torch.float32), requires_grad=False)

        if stage_id == 0:
            full_mp = args.dim * len(args.dspark_target_layer_ids)
            assert full_mp % world_size == 0
            self.mp_part = full_mp // world_size
            self.mp_st = rank * self.mp_part
            self.mp_en = self.mp_st + self.mp_part
            self.main_proj = FP8Linear(self.mp_part, args.dim)
            self.main_norm = RMSNorm(args.dim, self.norm_eps)
            self.register_buffer("_mp_loc", torch.empty((8, self.mp_part), dtype=torch.bfloat16), persistent=False)
        if stage_id == args.n_mtp_layers - 1:
            self.norm = RMSNorm(args.dim, self.norm_eps)
            self.markov_head = DSparkMarkovHead(args.vocab_size, args.dspark_markov_rank)
            self.confidence_head = DSparkConfidenceHead(args.dim + args.dspark_markov_rank)

    def project_main_hidden(self, main_hidden: torch.Tensor) -> torch.Tensor:
        """Row-Parallel FP8 projection of [1, S, 15360] -> [1, S, 5120] (saves 68.8 MB/GPU, CUDA-Graph safe!)."""
        S = main_hidden.shape[1]
        if world_size == 1:
            return self.main_norm(self.main_proj(main_hidden))
        if S <= 8 and main_hidden.is_cuda:
            cu = DSE8CudaKernels.get(main_hidden.device)
            self._mp_loc[:S].copy_(main_hidden[0, :, self.mp_st : self.mp_en])
            y_f32 = cu.fp8_gemm_small_m(
                self._mp_loc[:S], self.main_proj.weight, self.main_proj.scale,
                out_f32=cu._moe_y_f32[:S], accumulate=False,
            )
            if use_shm_ar:
                y_bf = cu.shm_allreduce_bf16(cu._ar_out_bf16[:S], in_f32=y_f32).view(1, S, -1)
            else:
                dist.all_reduce(y_f32)
                y_bf = y_f32.to(torch.bfloat16).view(1, S, -1)
            return self.main_norm(y_bf)
        loc = main_hidden[..., self.mp_st : self.mp_en].contiguous()
        y = self.main_proj(loc).float()
        dist.all_reduce(y)
        return self.main_norm(y.to(main_hidden.dtype))

    def forward(self, x: torch.Tensor, start_pos: int, pre_mix: torch.Tensor, main_x: torch.Tensor):
        if start_pos == 0:
            self.attn(x, start_pos, main_x)
            return x, pre_mix
        cu = DSE8CudaKernels.get(x.device)
        residual = x
        attn_pre, attn_post, attn_comb = cu.hc_mixes_fused(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps
        )
        x_in = cu.hc_pre_rmsnorm(x, pre_mix, self.attn_norm.weight, self.norm_eps)
        x = self.attn(x_in, start_pos, main_x)
        x = cu.hc_post(x, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = cu.hc_mixes_fused(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps
        )
        x_ffn_in = cu.hc_pre_rmsnorm(x, attn_pre, self.ffn_norm.weight, self.norm_eps)
        x = self.ffn(x_ffn_in)
        x = cu.hc_post(x, residual, ffn_post, ffn_comb)
        return x, ffn_pre

    def forward_dyn(self, x: torch.Tensor, d_pos: torch.Tensor, d_acc: torch.Tensor, pre_mix: torch.Tensor, main_x_full: torch.Tensor):
        cu = DSE8CudaKernels.get(x.device)
        residual = x
        attn_pre, attn_post, attn_comb = cu.hc_mixes_fused(
            x, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps
        )
        x_in = cu.hc_pre_rmsnorm(x, pre_mix, self.attn_norm.weight, self.norm_eps)
        x = self.attn.forward_dyn(x_in, d_pos, d_acc, main_x_full)
        x = cu.hc_post(x, residual, attn_post, attn_comb)

        residual = x
        ffn_pre, ffn_post, ffn_comb = cu.hc_mixes_fused(
            x, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, self.hc_sinkhorn_iters, self.norm_eps, self.hc_eps
        )
        x_ffn_in = cu.hc_pre_rmsnorm(x, attn_pre, self.ffn_norm.weight, self.norm_eps)
        x = self.ffn(x_ffn_in)
        x = cu.hc_post(x, residual, ffn_post, ffn_comb)
        return x, ffn_pre


class DeepSeekV41E8Transformer(nn.Module):
    def __init__(
        self,
        args: ModelArgs,
        model_dir: Path,
        backend_tok: Tokenizer,
        device: torch.device,
        vram_moe_layers: int = 24,
        use_triton: bool = True,
        disable_engram: bool = False,
        enable_mtp: bool = False,
        moe_bits: float = 2.0,
        moe_mode: str = "e8_2bit",
    ):
        super().__init__()
        self.args = args
        self.device = device
        self.hc_mult = args.hc_mult
        self.enable_mtp = enable_mtp
        self.moe_bits = moe_bits
        self.moe_mode = moe_mode
        self.mtp_moe_mode = (
            "leech24"
            if (moe_mode in ("leech24", "leech24_1p5bit") and (model_dir / "moe_leech24_2bit" / "mtp_0_w1.safetensors").exists())
            else "e8_2bit"
        )
        self.target_layer_ids = set(args.dspark_target_layer_ids)

        _, _, _, _, _, full_cb_inv = build_e8s_tables(4096)
        self.cb_inv_bf16 = torch.from_numpy(full_cb_inv).to(device=device, dtype=torch.bfloat16)
        self.shapes_1p5_bf16: torch.Tensor | None = None
        if moe_mode == "e8_1p5bit":
            cb_p = model_dir / "moe_e8_1p5bit" / "codebook_256x8.safetensors"
            self.shapes_1p5_bf16 = load_file(str(cb_p))["shapes_bf16"].to(device=device, dtype=torch.bfloat16).contiguous()
            h8_sgn = torch.from_numpy(np.where(build_h8_codewords() == 1, 1.0, -1.0).astype(np.float32)).to(device)
            main_cb_bf16 = (self.shapes_1p5_bf16.float()[:, None, :] * h8_sgn[None, :, :]).reshape(4096, 8).to(torch.bfloat16).contiguous()
        else:
            main_cb_bf16 = self.cb_inv_bf16
        self.e8_engram_lut = build_engram_e8_lut(device)

        self.engram_layout = EngramLayout.from_args(args)
        self.engram_hash = (
            NgramHashState(args, self.engram_layout, backend_tok, cache_path=model_dir / "engram_token_map.json")
            if (self.engram_layout is not None and not disable_engram)
            else None
        )
        self.embed = ParallelEmbedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList(
            [
                Block(
                    layer_id=i,
                    args=args,
                    engram_layout=self.engram_layout,
                    model_dir=model_dir,
                    cb_inv_bf16=main_cb_bf16,
                    e8_engram_lut=self.e8_engram_lut,
                    in_vram=(i < vram_moe_layers),
                    use_triton=use_triton,
                    disable_engram=disable_engram,
                    moe_bits=moe_bits,
                    shapes_1p5_bf16=self.shapes_1p5_bf16,
                    moe_mode=moe_mode,
                )
                for i in range(args.n_layers)
            ]
        )
        self.norm = RMSNorm(args.dim, args.norm_eps)
        self.head = ParallelHead(args.vocab_size, args.dim)
        self.mtp = nn.ModuleList(
            [DSparkBlock(s, args, self.cb_inv_bf16, use_triton=use_triton, mtp_moe_mode=self.mtp_moe_mode) for s in range(args.n_mtp_layers)]
            if enable_mtp and args.dspark_block_size > 0
            else []
        )
        # Preallocated static buffers for sharded argmax & CUDA Graph verify(S=6) + draft(S=5)
        bs = args.dspark_block_size
        self._ag_pair_in = torch.empty((1, 2), dtype=torch.float32, device=device)
        self._ag_pair_out = torch.empty((world_size, 2), dtype=torch.float32, device=device)
        self._drafts_gpu = torch.empty((bs,), dtype=torch.long, device=device)
        self._draft_in_buf = torch.full((1, bs), args.dspark_noise_token_id, dtype=torch.long, device=device)
        self._markov_tok_buf = torch.zeros((1,), dtype=torch.long, device=device)
        self._g_d_pos = torch.zeros((1,), dtype=torch.int32, device=device)
        self._g_d_acc = torch.ones((1,), dtype=torch.int32, device=device)
        self._g_v_ids = torch.zeros((1, bs + 1), dtype=torch.long, device=device)
        self._g_v_preds = torch.zeros((bs + 1,), dtype=torch.long, device=device)
        self._g_mh_v = torch.zeros((1, bs + 1, len(args.dspark_target_layer_ids) * args.dim), dtype=torch.bfloat16, device=device)
        self._g_draft_in = torch.full((1, bs), args.dspark_noise_token_id, dtype=torch.long, device=device)
        self._g_drafts_out = torch.zeros((bs,), dtype=torch.long, device=device)
        self._g_markov_tok = torch.zeros((1,), dtype=torch.long, device=device)
        self._g_pre_mix_v = torch.zeros((1, bs + 1, self.hc_mult), dtype=torch.float32, device=device)
        self._g_pre_mix_v[:, :, 0] = 1.0
        self._g_pre_mix_d = torch.zeros((1, bs, self.hc_mult), dtype=torch.float32, device=device)
        self._g_pre_mix_d[:, :, 0] = 1.0
        self._pin_pos = torch.zeros((1,), dtype=torch.int32, pin_memory=True)
        self._pin_acc = torch.ones((1,), dtype=torch.int32, pin_memory=True)
        self._pin_v_ids = torch.zeros((bs + 1,), dtype=torch.long, pin_memory=True)
        self._pin_tok1 = torch.zeros((1,), dtype=torch.long, pin_memory=True)
        self._verify_graph: torch.cuda.CUDAGraph | None = None
        self._draft_graph: torch.cuda.CUDAGraph | None = None
        self._d_win_caches: torch.Tensor | None = None
        self._d_staged_kvs: torch.Tensor | None = None
        self._d_kv_states: torch.Tensor | None = None
        self._d_sc_states: torch.Tensor | None = None
        self._d_pend_kvs: torch.Tensor | None = None
        self._d_pend_scs: torch.Tensor | None = None
        self.to(device)

    def reset_caches(self):
        for layer in self.layers:
            layer.attn.reset_cache()
        for m in self.mtp:
            m.attn.reset_cache()

    def commit_verify(self, start_pos: int, acc: int):
        for layer in self.layers:
            layer.attn.commit_verify(start_pos, acc)

    def load_weights(self, model_dir: Path):
        t0 = time.perf_counter()
        shard_files = sorted((model_dir / "backbone_parts").glob("shard_*.safetensors"))
        for lid in self.args.engram_layer_ids:
            ef = model_dir / f"engram_L{lid}_dense.safetensors"
            if ef.exists():
                shard_files.append(ef)

        shard_dim_map = {
            "embed": 0,
            "head": 0,
            "wq_b": 0,
            "wo_a": 0,
            "wo_b": 1,
            "attn_sink": 0,
            "weights_proj": 0,
        }
        params = dict(self.named_parameters())
        loaded = set()

        for sf_path in shard_files:
            with safe_open(str(sf_path), framework="pt", device="cpu") as sf:
                keys = list(sf.keys())
                for k in keys:
                    if k.startswith("image_") or k.endswith(".bias_vl"):
                        continue
                    if k.startswith("mtp.") and not self.enable_mtp:
                        continue
                    if k not in params:
                        continue
                    t = sf.get_tensor(k)
                    parts = k.split(".")
                    leaf = parts[-1]
                    if ".shared_experts.w1." in k or ".shared_experts.w3." in k:
                        sdim = 0
                    elif ".shared_experts.w2." in k or ".engram.wkv." in k or ".main_proj." in k:
                        sdim = 1
                    elif ".markov_head.embed." in k:
                        sdim = None
                    else:
                        key_mod = leaf if leaf in ("attn_sink", "hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale") else parts[-2]
                        sdim = shard_dim_map.get(key_mod, None)
                    if sdim is not None and world_size > 1:
                        t = t.chunk(world_size, dim=sdim)[rank].contiguous()
                    p = params[k]
                    if p.dtype != t.dtype:
                        t = t.to(p.dtype)
                    p.data.copy_(t.to(self.device, non_blocking=True))
                    loaded.add(k)

        for layer in self.layers:
            if layer.engram is not None:
                layer.engram.prepare_weights()

        missing = sorted(set(params.keys()) - loaded)
        if missing and rank == 0:
            print(f"[WARNING] Missing {len(missing)} backbone params: {missing[:10]}", flush=True)
        elif rank == 0:
            print(f"Loaded all {len(loaded)} lossless backbone{'+MTP' if self.enable_mtp else ''} params in {time.perf_counter()-t0:.1f}s!", flush=True)

        t1 = time.perf_counter()
        if self.moe_mode == "leech24":
            moe_dir = model_dir / "moe_leech24_2bit"
            bits_lbl = "Leech-24D L24S (2.25b)"
        elif self.moe_mode == "leech24_1p5bit":
            moe_dir = model_dir / "moe_leech24_1p5bit"
            bits_lbl = "Leech-24D L24A-38 (1.58b)"
        elif self.moe_mode == "e8_1p5bit":
            moe_dir = model_dir / "moe_e8_1p5bit"
            bits_lbl = "E8S-1.56b"
        else:
            moe_dir = model_dir / "moe_e8_2bit"
            bits_lbl = "E8S-2bit"
        mtp_dir = model_dir / ("moe_leech24_2bit" if self.mtp_moe_mode == "leech24" else "moe_e8_2bit")
        shared_stage: dict = {}
        for i, layer in enumerate(self.layers):
            layer.ffn.load_e8_moe(moe_dir, self.device, shared_stage=shared_stage)
        for m in self.mtp:
            m.ffn.load_e8_moe(mtp_dir, self.device)
        torch.cuda.synchronize(self.device)
        if rank == 0:
            alloc_gb = torch.cuda.memory_allocated(self.device) / 1e9
            mtp_lbl = "L24S VRAM" if self.mtp_moe_mode == "leech24" else "2-bit VRAM"
            mtp_str = f" + 3L x {self.args.dspark_n_routed_experts // world_size} MTP experts ({mtp_lbl})" if self.enable_mtp else ""
            print(
                f"Loaded 40L x {self.args.n_routed_experts // world_size} local {bits_lbl} experts/GPU{mtp_str} "
                f"in {time.perf_counter()-t1:.1f}s | GPU0 VRAM = {alloc_gb:.2f} GB",
                flush=True,
            )

        # Build GPU pointer tables for 1-launch 40-layer commit_verify_all_dyn!
        def _ptrs(vals):
            return torch.from_numpy(np.asarray(vals, dtype=np.uint64).view(np.int64)).to(self.device)
        self._d_win_caches = _ptrs([l.attn.window_kv_cache.data_ptr() for l in self.layers])
        self._d_staged_kvs = _ptrs([l.attn._staged_kv.data_ptr() for l in self.layers])
        self._d_kv_states = _ptrs([l.attn.compressor.kv_state.data_ptr() if (l.attn.compressor is not None and l.attn.compressor.compress_ratio > 1) else 0 for l in self.layers])
        self._d_sc_states = _ptrs([l.attn.compressor.score_state.data_ptr() if (l.attn.compressor is not None and l.attn.compressor.compress_ratio > 1) else 0 for l in self.layers])
        self._d_pend_kvs = _ptrs([l.attn.compressor.pending_kv.data_ptr() if (l.attn.compressor is not None and l.attn.compressor.compress_ratio > 1) else 0 for l in self.layers])
        self._d_pend_scs = _ptrs([l.attn.compressor.pending_sc.data_ptr() if (l.attn.compressor is not None and l.attn.compressor.compress_ratio > 1) else 0 for l in self.layers])

    def _verify_graph_body(self):
        cu = DSE8CudaKernels.get(self.device)
        S = self.args.dspark_block_size + 1
        h = self.embed(self._g_v_ids)
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = self._g_pre_mix_v
        tgt_order = sorted(self.target_layer_ids)
        tgt_off = {lid: idx * self.args.dim for idx, lid in enumerate(tgt_order)}
        for i, layer in enumerate(self.layers):
            if layer.engram is not None:
                h = layer.engram.forward_prestaged(h, S=S)
            off = tgt_off.get(i)
            if off is not None:
                self._g_mh_v[:, :, off : off + self.args.dim].copy_(h.mean(dim=2))
            h, pre_mix = layer.forward_dyn(h, self._g_d_pos, pre_mix)
        h_norm = cu.hc_pre_rmsnorm(h, pre_mix, self.norm.weight, self.args.norm_eps)
        loc_logits = F.linear(h_norm[0], self.head.weight)  # [6, 16160] bf16
        cu.shm_argmax_bf16(loc_logits, rank * self.head.part_vocab_size, self._g_v_preds)

    def _draft_graph_body(self):
        cu = DSE8CudaKernels.get(self.device)
        bs = self.args.dspark_block_size
        # 1. Commit all 40 layers' staged KV & ratio=2 Compressor states in ONE 15-us launch!
        cu.commit_verify_all_dyn(
            self._d_win_caches, self._d_staged_kvs, self._d_kv_states,
            self._d_sc_states, self._d_pend_kvs, self._d_pend_scs,
            self._g_d_pos, self._g_d_acc, n_layers=len(self.layers), win_cap=self.args.window_size,
        )
        # 2. Project all 6 main_hidden slots (DSparkAttention.forward_dyn stores only first *d_acc!)
        m0 = self.mtp[0]
        main_x_full = m0.project_main_hidden(self._g_mh_v)
        h = self.embed(self._g_draft_in)
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = self._g_pre_mix_d
        for layer in self.mtp:
            h, pre_mix = layer.forward_dyn(h, self._g_d_pos, self._g_d_acc, pre_mix, main_x_full)
        mlast = self.mtp[-1]
        h_norm = cu.hc_pre_rmsnorm(h, pre_mix, mlast.norm.weight, self.args.norm_eps)
        loc_logits = F.linear(h_norm[0], self.head.weight)  # [5, 16160] bf16
        v_off = rank * self.head.part_vocab_size
        for i in range(bs):
            m_emb = mlast.markov_head.embed(self._g_markov_tok)
            loc_bias = F.linear(m_emb, mlast.markov_head.head.weight)[0]
            cu.shm_argmax_bf16(
                loc_logits[i : i + 1], v_off, self._g_drafts_out,
                logits_b=loc_bias, mirror_id=self._g_markov_tok, out_offset=i,
            )

    @torch.inference_mode()
    def capture_graphs(self, compute_stream: torch.cuda.Stream):
        """Capture full 40L verify(S=6) and 3L MTP+Markov draft(S=5) CUDA Graphs with zero host dispatch!"""
        assert self.enable_mtp and len(self.mtp) == 3 and use_shm_ar
        t0 = time.perf_counter()
        self.reset_caches()
        self._g_d_pos.fill_(20)
        self._g_d_acc.fill_(2)
        self._g_v_ids.fill_(100)
        self._g_draft_in.fill_(self.args.dspark_noise_token_id)
        self._g_draft_in[0, 0] = 100
        self._g_markov_tok.fill_(100)

        # Warmup 2 full cycles on compute_stream so cuBLAS workspaces & NVRTC buffers are initialized!
        for _ in range(2):
            self._verify_graph_body()
            self._draft_graph_body()
        torch.cuda.synchronize(self.device)
        if world_size > 1:
            dist.barrier()

        self._verify_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._verify_graph, stream=compute_stream):
            self._verify_graph_body()

        self._draft_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._draft_graph, pool=self._verify_graph.pool(), stream=compute_stream):
            self._draft_graph_body()

        torch.cuda.synchronize(self.device)
        self.reset_caches()
        torch.cuda.empty_cache()
        if world_size > 1:
            dist.barrier()
        if rank == 0:
            alloc_gb = torch.cuda.memory_allocated(self.device) / 1e9
            print(f"Captured 40L Verify(S=6) + 3L MTP Draft(S=5) CUDA Graphs in {time.perf_counter()-t0:.2f}s | GPU0 VRAM = {alloc_gb:.2f} GB", flush=True)

    def _sharded_greedy_argmax(self, h_norm: torch.Tensor) -> list[int]:
        """Exact sharded greedy argmax across 8 GPUs (BF16 Tensor Core GEMM + SHM/NCCL reduce)."""
        S = h_norm.shape[1]
        loc_logits = F.linear(h_norm[0], self.head.weight)  # [S, 16160] bf16
        if world_size > 1 and use_shm_ar and S <= 8:
            out_ids = self._g_v_preds[:S]
            DSE8CudaKernels.get(h_norm.device).shm_argmax_bf16(loc_logits, rank * self.head.part_vocab_size, out_ids)
            return out_ids.tolist()
        loc_vals, loc_idxs = loc_logits.float().max(dim=-1)
        loc_idxs = loc_idxs + rank * self.head.part_vocab_size
        if world_size == 1:
            return loc_idxs.tolist()
        all_vals = torch.empty((world_size, S), dtype=torch.float32, device=h_norm.device)
        all_idxs = torch.empty((world_size, S), dtype=torch.int64, device=h_norm.device)
        dist.all_gather_into_tensor(all_vals, loc_vals)
        dist.all_gather_into_tensor(all_idxs, loc_idxs)
        best_r = all_vals.argmax(dim=0)
        winners = all_idxs[best_r, torch.arange(S, device=h_norm.device)]
        return winners.tolist()

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        full_logits: bool = False,
        prof: dict | None = None,
        token_id_cpu: int | None = None,
        token_ids_cpu: list[int] | None = None,
        return_main_hidden: bool = False,
        greedy_ids_only: bool = False,
    ):
        dev = input_ids.device
        S = input_ids.shape[1]
        t0 = time.perf_counter() if prof is not None else 0.0
        is_s1_fast = (start_pos > 0 and S == 1 and token_id_cpu is not None)
        is_multi_fast = (start_pos > 0 and 2 <= S <= 8 and token_ids_cpu is not None)
        engram_hashes_cpu = None
        engram_hashes = None
        if self.engram_hash is not None:
            if is_s1_fast:
                engram_hashes_cpu = self.engram_hash.hash_s1_cpu(token_id_cpu, start_pos)
            elif is_multi_fast:
                engram_hashes_cpu = self.engram_hash.hash_multi_cpu(token_ids_cpu, start_pos)
            else:
                engram_hashes = self.engram_hash(input_ids, start_pos)

        h = self.embed(input_ids)
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = h.new_zeros(h.size(0), h.size(1), self.hc_mult, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0
        if prof is not None:
            torch.cuda.synchronize(dev)
            prof["embed"] += time.perf_counter() - t0
        main_hiddens = []
        for i, layer in enumerate(self.layers):
            if layer.engram is not None:
                te = time.perf_counter() if prof is not None else 0.0
                if is_s1_fast and engram_hashes_cpu is not None:
                    h = layer.engram.forward_s1(h, engram_hashes_cpu[layer.engram.layer_hash_index])
                elif is_multi_fast and engram_hashes_cpu is not None:
                    h = layer.engram.forward_multi(h, engram_hashes_cpu[layer.engram.layer_hash_index])
                elif engram_hashes is not None:
                    h = layer.engram(h, engram_hashes[:, :, layer.engram.layer_hash_index, :])
                if prof is not None:
                    torch.cuda.synchronize(dev)
                    prof["engram"] += time.perf_counter() - te
            if return_main_hidden and (i in self.target_layer_ids):
                main_hiddens.append(h.mean(dim=2))
            h, pre_mix = layer(h, start_pos, pre_mix, prof=prof)
        th = time.perf_counter() if prof is not None else 0.0
        if is_s1_fast or is_multi_fast:
            h_norm = DSE8CudaKernels.get(dev).hc_pre_rmsnorm(h, pre_mix, self.norm.weight, self.args.norm_eps)
            if greedy_ids_only:
                out = self._sharded_greedy_argmax(h_norm)
            else:
                out = self.head(h_norm, full_logits=full_logits)
        else:
            if not full_logits:
                h_norm = DSE8CudaKernels.get(dev).hc_pre_rmsnorm(
                    h[:, -1:].contiguous(), pre_mix[:, -1:].contiguous(), self.norm.weight, self.args.norm_eps
                )
            else:
                h_norm = DSE8CudaKernels.get(dev).hc_pre_rmsnorm(h, pre_mix, self.norm.weight, self.args.norm_eps)
            out = self.head(h_norm, full_logits=full_logits)
        if prof is not None:
            torch.cuda.synchronize(dev)
            prof["head"] += time.perf_counter() - th
        if return_main_hidden:
            mh = torch.cat(main_hiddens, dim=-1)
            return out, mh
        return out

    @torch.inference_mode()
    def forward_spec(self, next_tok_id: int, main_hidden: torch.Tensor, start_pos: int = 0) -> list[int] | None:
        """
        Native 3-layer DSpark speculative drafting:
          - start_pos == 0: seeds mtp.{0,1,2} window KV caches from prompt main_hidden, returns None.
          - start_pos > 0:  stores accepted main_hidden (len acc in 1..6) at start_pos..start_pos+acc-1,
                            drafts 5 tokens [d_1..d_5] with Markov bigram head using sharded argmax!
        """
        dev = self.device
        cu = DSE8CudaKernels.get(dev)
        m0 = self.mtp[0]
        main_x = m0.project_main_hidden(main_hidden)
        if start_pos == 0:
            dummy = main_x[:, :1]
            for layer in self.mtp:
                layer(dummy, 0, None, main_x)
            return None

        self._draft_in_buf[0, 0] = next_tok_id
        h = self.embed(self._draft_in_buf)  # [1, 5, 5120]
        h = h.unsqueeze(2).repeat(1, 1, self.hc_mult, 1)
        pre_mix = h.new_zeros(1, self.args.dspark_block_size, self.hc_mult, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0
        for layer in self.mtp:
            h, pre_mix = layer(h, start_pos, pre_mix, main_x)

        # Sharded exact greedy Markov head: BF16 GEMM + SHM/NCCL argmax & 1 single D2H sync at the end!
        mlast = self.mtp[-1]
        h_norm = cu.hc_pre_rmsnorm(h, pre_mix, mlast.norm.weight, self.args.norm_eps)  # [1, 5, 5120]
        loc_logits = F.linear(h_norm[0], self.head.weight)                            # [5, 16160] bf16
        part_v = self.head.part_vocab_size
        v_off_i = rank * part_v
        v_off = float(v_off_i)

        self._markov_tok_buf[0] = next_tok_id
        for i in range(self.args.dspark_block_size):
            m_emb = mlast.markov_head.embed(self._markov_tok_buf)                     # [1, 256] bf16
            loc_bias = F.linear(m_emb, mlast.markov_head.head.weight)[0]              # [16160] bf16
            if world_size > 1 and use_shm_ar:
                cu.shm_argmax_bf16(
                    loc_logits[i : i + 1], v_off_i, self._drafts_gpu,
                    logits_b=loc_bias, mirror_id=self._markov_tok_buf, out_offset=i,
                )
            else:
                loc_l = loc_logits[i].float() + loc_bias.float()
                lv, li = loc_l.max(dim=-1)
                if world_size > 1:
                    self._ag_pair_in[0, 0] = lv
                    self._ag_pair_in[0, 1] = li.float() + v_off
                    dist.all_gather_into_tensor(self._ag_pair_out, self._ag_pair_in)
                    best_r = self._ag_pair_out[:, 0].argmax()
                    nxt = self._ag_pair_out[best_r, 1].long()
                else:
                    nxt = li
                self._markov_tok_buf[0] = nxt
                self._drafts_gpu[i] = nxt
        return self._drafts_gpu.tolist()


# ---------------------------------------------------------------------------
# 7. Generation (Standard + Native DSpark Speculative) & WikiText-2 PPL
# ---------------------------------------------------------------------------

@torch.inference_mode()
def generate_text(
    model: DeepSeekV41E8Transformer,
    tok: Tokenizer,
    prompt_ids: list[int],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    eos_ids: set[int] = frozenset({1}),
):
    model.reset_caches()
    dev = model.device
    ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)

    t0 = time.perf_counter()
    logits = model(ids_t, start_pos=0, full_logits=False)
    torch.cuda.synchronize(dev)
    t_prefill = time.perf_counter() - t0

    def pick(lg):
        if temperature <= 0.0:
            return int(lg.argmax(dim=-1).item())
        probs = torch.softmax(lg.float() / temperature, dim=-1)
        return int(torch.multinomial(probs, 1).item())

    next_id = pick(logits[0])
    out_ids = [next_id]
    cur_pos = len(prompt_ids)

    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if next_id in eos_ids:
            break
        inp = torch.tensor([[next_id]], dtype=torch.long, device=dev)
        if temperature <= 0.0:
            next_id = model(inp, start_pos=cur_pos, token_id_cpu=next_id, greedy_ids_only=True)[0]
        else:
            logits = model(inp, start_pos=cur_pos, full_logits=False, token_id_cpu=next_id)
            next_id = pick(logits[0])
        out_ids.append(next_id)
        cur_pos += 1
    torch.cuda.synchronize(dev)
    t_dec = time.perf_counter() - t_dec0

    n_gen = len(out_ids)
    tok_s = max(n_gen - 1, 1) / max(t_dec, 1e-6)
    return tok.decode(out_ids, skip_special_tokens=False), out_ids, n_gen, t_prefill, tok_s


@torch.inference_mode()
def generate_text_spec(
    model: DeepSeekV41E8Transformer,
    tok: Tokenizer,
    prompt_ids: list[int],
    max_new_tokens: int = 128,
    eos_ids: set[int] = frozenset({1}),
):
    """Exact greedy speculative decoding with native 3-layer DSpark/MTP (100% token-for-token identical!)."""
    assert model.enable_mtp and len(model.mtp) == 3
    model.reset_caches()
    dev = model.device
    ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)

    t0 = time.perf_counter()
    logits, mh_pre = model(ids_t, start_pos=0, full_logits=False, return_main_hidden=True)
    next_id = int(logits[0].argmax(dim=-1).item())
    model.forward_spec(next_id, mh_pre, start_pos=0)
    torch.cuda.synchronize(dev)
    t_prefill = time.perf_counter() - t0

    out_ids = [next_id]
    cur_pos = len(prompt_ids)
    if next_id in eos_ids or max_new_tokens <= 1:
        return tok.decode(out_ids, skip_special_tokens=False), out_ids, len(out_ids), t_prefill, 0.0, 0.0, 0.0, 0.0

    t_dec0 = time.perf_counter()
    # Step 1 (S=1): process token at pos=L to produce mh_L and seed first 5 DSpark drafts!
    inp1 = torch.tensor([[next_id]], dtype=torch.long, device=dev)
    pred1_list, mh_1 = model(inp1, start_pos=cur_pos, token_id_cpu=next_id, return_main_hidden=True, greedy_ids_only=True)
    cur_tok = pred1_list[0]
    out_ids.append(cur_tok)

    n_spec_steps = 0
    total_acc = 0
    t_draft_tot = 0.0
    t_verify_tot = 0.0
    bs = model.args.dspark_block_size
    verify_buf = torch.empty((1, bs + 1), dtype=torch.long, device=dev)

    if cur_tok not in eos_ids and len(out_ids) < max_new_tokens:
        td0 = time.perf_counter()
        drafts = model.forward_spec(cur_tok, mh_1, start_pos=cur_pos)
        t_draft_tot += time.perf_counter() - td0
        cur_pos += 1

        max_graph_pos = min(model.args.max_seq_len, model.args.index_topk) - (bs + 1)
        engram_layers = [l.engram for l in model.layers if l.engram is not None]
        while len(out_ids) < max_new_tokens and cur_tok not in eos_ids:
            v_ids = [cur_tok] + drafts
            use_graph = (model._verify_graph is not None and model._draft_graph is not None and cur_pos <= max_graph_pos)

            tv0 = time.perf_counter()
            if use_graph:
                if model.engram_hash is not None:
                    eh_cpu = model.engram_hash.hash_multi_cpu(v_ids, cur_pos)
                    for el in engram_layers:
                        el.stage_to_gpu(eh_cpu[el.layer_hash_index], dev)
                model._pin_pos[0] = cur_pos
                model._g_d_pos.copy_(model._pin_pos, non_blocking=True)
                for j_i, tid in enumerate(v_ids):
                    model._pin_v_ids[j_i] = tid
                model._g_v_ids[0].copy_(model._pin_v_ids, non_blocking=True)
                model._verify_graph.replay()
                preds = model._g_v_preds.tolist()
            else:
                verify_buf[0] = torch.tensor(v_ids, dtype=torch.long, device=dev)
                preds, mh_v = model(
                    verify_buf,
                    start_pos=cur_pos,
                    token_ids_cpu=v_ids,
                    return_main_hidden=True,
                    greedy_ids_only=True,
                )

            a = 0
            while a < bs and drafts[a] == preds[a]:
                a += 1
            acc = a + 1
            if not use_graph:
                model.commit_verify(cur_pos, acc)
            t_verify_tot += time.perf_counter() - tv0

            n_spec_steps += 1
            total_acc += acc

            emitted = drafts[:a] + [preds[a]]
            hit_eos = False
            for tid in emitted:
                out_ids.append(tid)
                if tid in eos_ids or len(out_ids) >= max_new_tokens:
                    hit_eos = True
                    break
            if hit_eos:
                break

            next_tok = preds[a]
            td0 = time.perf_counter()
            if use_graph:
                model._pin_acc[0] = acc
                model._g_d_acc.copy_(model._pin_acc, non_blocking=True)
                model._pin_tok1[0] = next_tok
                model._g_draft_in[0, :1].copy_(model._pin_tok1, non_blocking=True)
                model._g_markov_tok.copy_(model._pin_tok1, non_blocking=True)
                model._draft_graph.replay()
                drafts = model._g_drafts_out.tolist()
            else:
                drafts = model.forward_spec(next_tok, mh_v[:, :acc], start_pos=cur_pos)
            t_draft_tot += time.perf_counter() - td0
            cur_pos += acc
            cur_tok = next_tok

    torch.cuda.synchronize(dev)
    t_dec = time.perf_counter() - t_dec0
    n_gen = len(out_ids)
    tok_s = max(n_gen - 1, 1) / max(t_dec, 1e-6)
    avg_acc = total_acc / max(n_spec_steps, 1)
    ms_draft = (t_draft_tot * 1000.0) / max(n_spec_steps, 1)
    ms_verify = (t_verify_tot * 1000.0) / max(n_spec_steps, 1)
    return tok.decode(out_ids, skip_special_tokens=False), out_ids, n_gen, t_prefill, tok_s, avg_acc, ms_draft, ms_verify


@torch.inference_mode()
def eval_ppl(model: DeepSeekV41E8Transformer, tok: Tokenizer, text: str, seq_len: int = 512, max_tokens: int = 4096):
    ids = tok.encode(text, add_special_tokens=False).ids[:max_tokens]
    n_chunks = len(ids) // seq_len
    dev = model.device
    total_nll = 0.0
    total_tok = 0
    t0 = time.perf_counter()
    for ci in range(n_chunks):
        chunk = ids[ci * seq_len : (ci + 1) * seq_len]
        model.reset_caches()
        x = torch.tensor([chunk], dtype=torch.long, device=dev)
        logits = model(x, start_pos=0, full_logits=True)  # [1, seq_len, V]
        loss = F.cross_entropy(logits[0, :-1].float(), x[0, 1:], reduction="sum")
        total_nll += float(loss.item())
        total_tok += seq_len - 1
        if rank == 0:
            cur_ppl = math.exp(total_nll / total_tok)
            print(f"  [PPL] chunk {ci+1}/{n_chunks} ({total_tok} tok) | running PPL = {cur_ppl:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)
    return math.exp(total_nll / max(total_tok, 1)), total_tok


def main():
    global world_size, rank, use_shm_ar
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(Path.home() / "deepseek_e8" / "dsv41_e8_2bit"))
    p.add_argument("--config", type=str, default="", help="Path to inference_config.json (auto-discovered if omitted)")
    p.add_argument("--mode", type=str, default="demo", choices=["demo", "ppl", "all", "profile", "spec_check"])
    p.add_argument("--vram-moe-layers", type=int, default=-1, help="MoE layers resident in VRAM (-1 = auto: 27 leech24, 40 leech24_1p5bit, 28 e8_2bit, 40 e8_1p5bit)")
    p.add_argument("--moe-mode", type=str, default="auto", choices=["auto", "leech24", "leech24_1p5bit", "e8_2bit", "e8_1p5bit"], help="MoE lattice codec mode")
    p.add_argument("--moe-bits", type=float, default=2.0, choices=[2.0, 1.5], help="Legacy bitwidth flag (maps 1.5 -> leech24_1p5bit/e8_1p5bit if --moe-mode=auto)")
    p.add_argument("--prompt", type=str, default="", help="Custom user prompt (overrides built-in 4 demo prompts)")
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--spec", action="store_true", help="Enable native 3-layer DSpark/MTP speculative decoding")
    p.add_argument("--no-shm-ar", action="store_true", help="Disable mapped-SHM BF16 AllReduce (use NCCL instead)")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graphs for verify/draft")
    p.add_argument("--no-triton", action="store_true")
    p.add_argument("--disable-engram", action="store_true")
    p.add_argument("--ppl-file", type=str, default="")
    p.add_argument("--ppl-seq-len", type=int, default=512)
    p.add_argument("--ppl-tokens", type=int, default=4096)
    args_cli = p.parse_args()
    model_dir_probe = Path(args_cli.model_dir)
    if args_cli.moe_mode == "auto":
        if args_cli.moe_bits == 1.5:
            moe_mode = (
                "leech24_1p5bit"
                if (model_dir_probe / "moe_leech24_1p5bit" / "layer_00_w1.safetensors").exists()
                else "e8_1p5bit"
            )
        elif (model_dir_probe / "moe_leech24_2bit" / "layer_00_w1.safetensors").exists():
            moe_mode = "leech24"
        elif (model_dir_probe / "moe_leech24_1p5bit" / "layer_00_w1.safetensors").exists():
            moe_mode = "leech24_1p5bit"
        else:
            moe_mode = "e8_2bit"
    else:
        moe_mode = args_cli.moe_mode
    if moe_mode == "e8_1p5bit":
        args_cli.moe_bits = 1.5
    if args_cli.vram_moe_layers < 0:
        args_cli.vram_moe_layers = 40 if moe_mode in ("leech24_1p5bit", "e8_1p5bit") else (27 if moe_mode == "leech24" else 28)
    use_mtp = args_cli.spec or (args_cli.mode == "spec_check")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    # Pin each rank to its GPU-local NUMA socket BEFORE loading CPU Zero-Copy MoE tensors!
    try:
        n_cpus = os.cpu_count() or 0
        if n_cpus >= 64 and world_size == 8:
            os.sched_setaffinity(0, set(range(0, 32)) if local_rank < 4 else set(range(32, 64)))
    except Exception:
        pass

    if world_size > 1:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)

    model_dir = Path(args_cli.model_dir)
    script_dir = Path(__file__).resolve().parent
    cfg_candidates = [
        Path(args_cli.config) if args_cli.config else None,
        model_dir / "inference_config.json",
        script_dir / "inference_config.json",
        Path.home() / "deepseek_e8" / "meta" / "inference" / "config.json",
    ]
    cfg_path = next((c for c in cfg_candidates if c is not None and c.exists()), None)
    if cfg_path is None:
        raise FileNotFoundError(f"Could not find inference_config.json in {[str(c) for c in cfg_candidates if c]}")
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["vision_n_layers"] = 0
    cfg["max_batch_size"] = 1
    cfg["max_seq_len"] = args_cli.max_seq_len
    margs = ModelArgs(**cfg)

    raw_tok, tok = load_compiled_tokenizer(model_dir / "tokenizer.json")
    use_shm_ar = (world_size > 1) and (not args_cli.no_shm_ar)
    use_cg = use_mtp and use_shm_ar and (not args_cli.no_cuda_graph)

    # Run compute on a dedicated non-zero CUDA stream (avoids legacy stream-0 NCCL implicit barriers!)
    compute_stream = torch.cuda.Stream(device)
    cu_inst = DSE8CudaKernels.get(device)
    cu_inst.set_stream(compute_stream)
    if moe_mode in ("leech24", "leech24_1p5bit"):
        DSL24SCudaKernels.get(device).set_stream(compute_stream)
    if moe_mode == "leech24_1p5bit":
        DSL24A38CudaKernels.get(device).set_stream(compute_stream)
    torch.cuda.set_stream(compute_stream)

    if use_shm_ar:
        shm_path = f"/dev/shm/dsv41_ar_{os.environ.get('MASTER_PORT', '29500')}_{os.getppid()}.bin"
        shm_bytes = (4 * 8 * 40960 * 2) + 4096
        if rank == 0:
            with open(shm_path, "wb") as f:
                f.write(b"\x00" * shm_bytes)
            os.chmod(shm_path, 0o600)
        dist.barrier()
        cu_inst.init_shm_comm(shm_path, rank, world_size)
        dist.barrier()
        if rank == 0:
            try:
                os.unlink(shm_path)
            except OSError:
                pass

    if rank == 0:
        b_lbl = {
            "leech24": "Leech-24D L24S (2.25b)",
            "leech24_1p5bit": "Leech-24D L24A-38 (1.58b)",
            "e8_1p5bit": "E8 1.56-bit",
            "e8_2bit": "E8 2-bit",
        }.get(moe_mode, moe_mode)
        print(
            f"DeepSeek-V4.1-Flash-1214 {b_lbl} v9 Runtime | world_size={world_size} | "
            f"vram_moe_layers={args_cli.vram_moe_layers}/40 | shm_ar={'ON' if use_shm_ar else 'OFF'} | "
            f"cuda_graph={'ON' if use_cg else 'OFF'} | "
            f"engram={'OFF' if args_cli.disable_engram else 'ON (1.0625b)'} | "
            f"dspark={'ON (3L, block=5)' if use_mtp else 'OFF'}",
            flush=True,
        )

    model = DeepSeekV41E8Transformer(
        margs,
        model_dir=model_dir,
        backend_tok=tok,
        device=device,
        vram_moe_layers=args_cli.vram_moe_layers,
        use_triton=not args_cli.no_triton,
        disable_engram=args_cli.disable_engram,
        enable_mtp=use_mtp,
        moe_bits=args_cli.moe_bits,
        moe_mode=moe_mode,
    )
    model.load_weights(model_dir)
    if use_cg:
        model.capture_graphs(compute_stream)

    if args_cli.mode == "profile":
        pids = [0] + tok.encode("The E8 lattice in 8 dimensions achieves the densest sphere packing", add_special_tokens=False).ids
        model.reset_caches()
        dev = model.device
        _ = model(torch.tensor([pids], dtype=torch.long, device=dev), start_pos=0)
        # Warmup 2 decode steps
        pos = len(pids)
        nid = 100
        for _ in range(2):
            _ = model(torch.tensor([[nid]], dtype=torch.long, device=dev), start_pos=pos, token_id_cpu=nid)
            pos += 1
        # First measure RAW zero-overhead 20-token decode speed (no extra syncs!)
        torch.cuda.synchronize(dev)
        t_raw = time.perf_counter()
        n_raw = 20
        for _ in range(n_raw):
            lg = model(torch.tensor([[nid]], dtype=torch.long, device=dev), start_pos=pos, token_id_cpu=nid)
            nid = int(lg[0].argmax().item())
            pos += 1
        torch.cuda.synchronize(dev)
        dt_raw = (time.perf_counter() - t_raw) * 1000.0 / n_raw
        if rank == 0:
            print(f"\n=== RAW DECODE SPEED ({n_raw} steps) | {dt_raw:.1f} ms/tok = {1000.0/dt_raw:.2f} tok/s ===", flush=True)
        # Profile 10 decode steps
        prof = {k: 0.0 for k in ("embed", "engram", "hc", "attn", "moe_gate", "moe_h2d", "moe_exp_vram", "moe_exp_cpu", "moe_ar", "moe_shared", "head")}
        torch.cuda.synchronize(dev)
        t_all = time.perf_counter()
        n_steps = 10
        for _ in range(n_steps):
            lg = model(torch.tensor([[nid]], dtype=torch.long, device=dev), start_pos=pos, prof=prof, token_id_cpu=nid)
            nid = int(lg[0].argmax().item())
            pos += 1
        torch.cuda.synchronize(dev)
        dt = (time.perf_counter() - t_all) * 1000.0 / n_steps
        if rank == 0:
            print(f"\n=== DECODE PROFILE ({n_steps} steps avg) | Total = {dt:.1f} ms/tok ({1000.0/dt:.2f} tok/s) ===", flush=True)
            for k, v in prof.items():
                print(f"  {k:14s}: {v*1000.0/n_steps:7.2f} ms", flush=True)
        if world_size > 1:
            dist.destroy_process_group()
        return

    if args_cli.mode in ("demo", "all", "spec_check"):
        # Add official DeepSeek chat encoding if available
        use_chat_enc = False
        for enc_dir in (
            model_dir / "encoding",
            script_dir / "encoding",
            Path.home() / "deepseek_e8" / "meta" / "encoding",
        ):
            if (enc_dir / "encoding.py").exists():
                sys.path.insert(0, str(enc_dir))
                try:
                    from encoding import encode_messages
                    use_chat_enc = True
                    break
                except Exception:
                    pass

        if args_cli.prompt:
            prompts = [args_cli.prompt]
        else:
            prompts = [
                "Explain in 3 concise sentences what the E8 lattice is and why it is useful for LLM weight quantization.",
                "Напиши на Python функцию быстрой сортировки (quicksort) с типизацией и кратким объяснением сложности.",
                "Solve step by step: A train leaves Moscow at 10:00 at 90 km/h. Another leaves 1 hour later on the same track at 120 km/h. At what time does the second train catch up?",
                "Who proved that the E8 lattice achieves the densest sphere packing in 8 dimensions, and in what year did she win the Fields Medal?",
            ]
        if args_cli.mode == "spec_check":
            # 1. Exact 6-token logit parity test: S=1 x 6 vs S=6 verify on identical tokens!
            test_pids = [0] + tok.encode("The E8 lattice in 8 dimensions achieves the densest sphere packing", add_special_tokens=False).ids
            v6_toks = tok.encode(" known in Euclidean space and is optimal", add_special_tokens=False).ids[:6]
            L0 = len(test_pids)
            model.reset_caches()
            _ = model(torch.tensor([test_pids], dtype=torch.long, device=device), start_pos=0)
            lg_s1 = []
            for j, tid in enumerate(v6_toks):
                lg = model(torch.tensor([[tid]], dtype=torch.long, device=device), start_pos=L0 + j, token_id_cpu=tid)
                lg_s1.append(lg[0].clone())
            lg_s1 = torch.stack(lg_s1, dim=0)  # [6, V]

            model.reset_caches()
            _ = model(torch.tensor([test_pids], dtype=torch.long, device=device), start_pos=0)
            prof_v = {k: 0.0 for k in ("embed", "engram", "hc", "attn", "moe_gate", "moe_h2d", "moe_exp_vram", "moe_exp_cpu", "moe_ar", "moe_shared", "head")}
            lg_s6 = model(
                torch.tensor([v6_toks], dtype=torch.long, device=device),
                start_pos=L0,
                full_logits=True,
                token_ids_cpu=v6_toks,
                prof=prof_v,
            )[0]  # [6, V]
            diff = (lg_s6.float() - lg_s1.float()).abs()
            top1_eq = (lg_s6.argmax(dim=-1) == lg_s1.argmax(dim=-1)).tolist()
            if rank == 0:
                print(
                    f"\n=== 6-TOKEN LOGIT PARITY (S=1 x6 vs S=6 Verify) ===\n"
                    f"  max_abs_diff per pos : {[round(diff[j].max().item(), 5) for j in range(6)]}\n"
                    f"  mean_abs_diff per pos: {[round(diff[j].mean().item(), 6) for j in range(6)]}\n"
                    f"  top1_eq per pos      : {top1_eq}\n"
                    f"  VERIFY PROFILE (S=6) : "
                    + " | ".join(f"{k}={v*1000:.1f}ms" for k, v in prof_v.items()),
                    flush=True,
                )
        for idx_p, pr in enumerate(prompts):
            if use_chat_enc:
                text_in = encode_messages([{"role": "user", "content": pr}], thinking_mode="chat")
                pids = tokenize_prompt_compat(text_in, raw_tok, tok)
            else:
                pids = [0] + tok.encode(pr, add_special_tokens=False).ids
            if args_cli.mode == "spec_check" and idx_p < 2:
                out_std, ids_std, n_std, t_pre_s, tps_std = generate_text(
                    model, tok, pids, max_new_tokens=args_cli.max_new_tokens, temperature=0.0, eos_ids={1}
                )
                out_sp, ids_sp, n_sp, t_pre_sp, tps_sp, avg_acc, ms_d, ms_v = generate_text_spec(
                    model, tok, pids, max_new_tokens=args_cli.max_new_tokens, eos_ids={1}
                )
                exact = (ids_std == ids_sp)
                n_match = sum(1 for a, b in zip(ids_std, ids_sp) if a == b)
                first_diff = next((i for i, (a, b) in enumerate(zip(ids_std, ids_sp)) if a != b), -1)
                if rank == 0:
                    print(
                        f"\n=== SPEC CHECK Prompt {idx_p+1} ({len(pids)} tok) ===\n"
                        f"  STD  : {tps_std:.2f} tok/s ({n_std} tok)\n"
                        f"  SPEC : {tps_sp:.2f} tok/s ({n_sp} tok) | speedup={tps_sp/max(tps_std,1e-6):.2f}x | "
                        f"avg_acc={avg_acc:.2f}/6.0 | draft={ms_d:.1f}ms verify={ms_v:.1f}ms\n"
                        f"  PARITY: exact={exact} ({n_match}/{max(len(ids_std),len(ids_sp))} match, first_diff={first_diff})\n"
                        f"  A: {out_sp}",
                        flush=True,
                    )
            elif use_mtp:
                out, out_ids, n_gen, t_pre, tok_s, avg_acc, ms_d, ms_v = generate_text_spec(
                    model, tok, pids, max_new_tokens=args_cli.max_new_tokens, eos_ids={1}
                )
                if rank == 0:
                    print(
                        f"\n--- Prompt {idx_p+1} ({len(pids)} tok) | prefill={t_pre:.2f}s | "
                        f"SPEC decode={tok_s:.2f} tok/s ({n_gen} tok, avg_acc={avg_acc:.2f}/6, draft={ms_d:.1f}ms, verify={ms_v:.1f}ms) ---"
                    )
                    print(f"Q: {pr}")
                    print(f"A: {out}", flush=True)
            else:
                out, out_ids, n_gen, t_pre, tok_s = generate_text(
                    model, tok, pids, max_new_tokens=args_cli.max_new_tokens, temperature=0.0, eos_ids={1}
                )
                if rank == 0:
                    print(f"\n--- Prompt {idx_p+1} ({len(pids)} tok) | prefill={t_pre:.2f}s | decode={tok_s:.2f} tok/s ({n_gen} tok) ---")
                    print(f"Q: {pr}")
                    print(f"A: {out}", flush=True)

    if args_cli.mode in ("ppl", "all"):
        ppl_path = Path(args_cli.ppl_file) if args_cli.ppl_file else (Path.home() / "deepseek_e8" / "wikitext2_test.txt")
        if not ppl_path.exists():
            raise FileNotFoundError(f"Missing PPL file: {ppl_path}")
        text = ppl_path.read_text(encoding="utf-8")
        ppl, n_tok = eval_ppl(model, tok, text, seq_len=args_cli.ppl_seq_len, max_tokens=args_cli.ppl_tokens)
        if rank == 0:
            peak_gb = torch.cuda.max_memory_allocated(device) / 1e9
            print(f"\nFINAL PPL ({n_tok} tokens, seq_len={args_cli.ppl_seq_len}): {ppl:.4f} | GPU0 peak VRAM={peak_gb:.2f} GB", flush=True)

    if world_size > 1:
        dist.barrier()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
