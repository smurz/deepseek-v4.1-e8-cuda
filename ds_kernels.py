"""
Zero-TileLang Pure-PyTorch + Triton Ampere (RTX A4000 sm_86) Kernels for DeepSeek-V4.1-Flash-1214 E8.

Implements bit-faithful replacements for all ops in official `inference/kernel.py`:
  - act_quant (MXFP8 1x32 UE8M0, inplace quant+dequant)
  - fp4_act_quant (MXFP4 1x32 E8M0 for Indexer, 1x16 E4M3 for Compressed KV)
  - fp8_linear (exact 32x32 block-scaled MXFP8 linear on Ampere)
  - sparse_attn (chunked multi-head latent sparse attention with learnable attn_sink)
  - hc_split_sinkhorn (20-iter doubly-stochastic Hyper-Connections Sinkhorn)
  - build_engram_e8_lut (256-entry analytical unit-sphere E8 decoder table, 8 KB)
  - e8s_2bit_linear (Block-FWHT + E8S 2.125-bit expert linear, with fused Triton matvec for decode!)
"""

import math
import numpy as np
import torch
import torch.nn.functional as F

from ds_e8_codec import dequant_mxfp8_block2d, fwht_block_last_dim, unpack_12bit_i32
from ds_nvrtc import DSE8CudaKernels


# ---------------------------------------------------------------------------
# 1. Exact MXFP8 & MXFP4 Activation Quantizers (matching kernel.py)
# ---------------------------------------------------------------------------

def _e8m0_ceil_pow2(val: torch.Tensor) -> torch.Tensor:
    """Exact 2^ceil(log2(val)) for positive float32 tensor (matches fast_round_scale in kernel.py)."""
    return torch.exp2(torch.ceil(torch.log2(val)))


@torch.no_grad()
def act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    scale_fmt: str | None = "ue8m0",
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
    inplace: bool = False,
):
    N = x.size(-1)
    assert N % block_size == 0
    if inplace and block_size == 32 and scale_fmt is not None and x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous():
        return DSE8CudaKernels.get(x.device).act_quant_inplace(x)
    xf = x.float().reshape(-1, N // block_size, block_size)
    amax = xf.abs().amax(dim=-1).clamp(min=1e-4)
    if scale_fmt is not None:
        s = _e8m0_ceil_pow2(amax * (1.0 / 448.0))
    else:
        s = amax * (1.0 / 448.0)
    q = (xf / s.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if inplace:
        y = (q.float() * s.unsqueeze(-1)).reshape_as(x).to(x.dtype)
        x.copy_(y)
        return x
    return q.reshape_as(x), s.to(scale_dtype).reshape(*x.shape[:-1], N // block_size)


@torch.no_grad()
def _round_fp4_e2m1(v: torch.Tensor) -> torch.Tensor:
    """Exact nearest-even rounding to FP4 E2M1 levels {0, 0.5, 1, 1.5, 2, 3, 4, 6}."""
    sgn = torch.sign(v)
    a = v.abs().clamp(max=6.0)
    # Midpoints with ties-to-even (0, 1, 2, 4, 6 have even LSB mantissa; 0.5, 1.5, 3 have odd)
    out = torch.where(
        a <= 0.25, torch.zeros_like(a),
        torch.where(
            a < 0.75, torch.full_like(a, 0.5),
            torch.where(
                a <= 1.25, torch.full_like(a, 1.0),
                torch.where(
                    a < 1.75, torch.full_like(a, 1.5),
                    torch.where(
                        a <= 2.5, torch.full_like(a, 2.0),
                        torch.where(
                            a < 3.5, torch.full_like(a, 3.0),
                            torch.where(a <= 5.0, torch.full_like(a, 4.0), torch.full_like(a, 6.0)),
                        ),
                    ),
                ),
            ),
        ),
    )
    return sgn * out


@torch.no_grad()
def fp4_act_quant(
    x: torch.Tensor,
    block_size: int = 32,
    inplace: bool = True,
    scale_dtype: torch.dtype = torch.float8_e8m0fnu,
) -> torch.Tensor:
    assert inplace, "Only inplace=True is used in DeepSeek-V4.1 inference"
    N = x.size(-1)
    assert N % block_size == 0
    if x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and block_size in (16, 32):
        return DSE8CudaKernels.get(x.device).fp4_act_quant_inplace(
            x, block_size=block_size, is_e4m3_scale=(scale_dtype == torch.float8_e4m3fn)
        )
    xf = x.float().reshape(-1, N // block_size, block_size)
    amax = xf.abs().amax(dim=-1)
    if scale_dtype == torch.float8_e4m3fn:
        amax = amax.clamp(min=6.0 * (2.0 ** -9))
        s = (amax / 6.0).to(torch.float8_e4m3fn).float()
    else:
        amax = amax.clamp(min=6.0 * (2.0 ** -126))
        s = _e8m0_ceil_pow2(amax * (1.0 / 6.0))
    q = _round_fp4_e2m1(xf / s.unsqueeze(-1))
    y = (q * s.unsqueeze(-1)).reshape_as(x).to(x.dtype)
    x.copy_(y)
    return x


# ---------------------------------------------------------------------------
# 2. Exact MXFP8 Block-32x32 Linear on Ampere
# ---------------------------------------------------------------------------

@torch.no_grad()
def fp8_linear(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    quantize_act: bool = False,
    use_cuda: bool = True,
) -> torch.Tensor:
    """Exact block-scaled 32x32 FP8 linear: fused NVRTC CUDA on S=1 decode, bf16 GEMM on prefill."""
    if quantize_act:
        x = act_quant(x.clone(), block_size=32, scale_fmt="ue8m0", scale_dtype=torch.float8_e8m0fnu, inplace=True)
    orig_shape = x.shape
    K = orig_shape[-1]
    N = w_fp8.shape[0]
    m_rows = x.numel() // K
    if use_cuda and x.is_cuda and x.dtype == torch.bfloat16 and (K % 32 == 0) and (N % 32 == 0):
        if m_rows == 1 and K <= 8192:
            y = DSE8CudaKernels.get(x.device).fp8_matvec(x.reshape(K).contiguous(), w_fp8, w_scale)
            return y.reshape(*orig_shape[:-1], N)
        if 1 <= m_rows <= 8:
            y = DSE8CudaKernels.get(x.device).fp8_gemm_small_m(x.reshape(m_rows, K).contiguous(), w_fp8, w_scale)
            return y.reshape(*orig_shape[:-1], N)
    if N * K > 2_097_152:
        # Chunk large FP8 matrices during prefill to cap peak dequant VRAM <= 12 MB (critical for 40/40 all-VRAM!).
        outs = []
        blk_n = max(32, ((2_097_152 // max(K, 1)) // 32) * 32)
        for st in range(0, N, blk_n):
            en = min(st + blk_n, N)
            w_c = dequant_mxfp8_block2d(w_fp8[st:en], w_scale[st // 32 : (en + 31) // 32]).to(x.dtype)
            outs.append(F.linear(x, w_c))
            del w_c
        return torch.cat(outs, dim=-1)
    w_bf16 = dequant_mxfp8_block2d(w_fp8, w_scale).to(x.dtype)
    return F.linear(x, w_bf16)


# ---------------------------------------------------------------------------
# 3. Exact Sparse Latent Attention with Learnable attn_sink
# ---------------------------------------------------------------------------

@torch.no_grad()
def sparse_attn(
    q: torch.Tensor,
    kv: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    softmax_scale: float,
    chunk_s: int = 16,
) -> torch.Tensor:
    """
    q: [B, S, H, D] bf16
    kv: [B, N, D] bf16
    attn_sink: [H] fp32
    topk_idxs: [B, S, K] int32 (-1 = masked/invalid)
    """
    B, S, H, D = q.shape
    K = topk_idxs.shape[-1]
    if K == 0:
        return torch.zeros_like(q)

    out = torch.empty_like(q)
    sink = attn_sink.float().view(1, 1, H, 1)

    for st in range(0, S, chunk_s):
        en = min(st + chunk_s, S)
        sc = en - st
        q_c = q[:, st:en].float()                 # [B, sc, H, D]
        idx_c = topk_idxs[:, st:en]               # [B, sc, K]
        valid = idx_c >= 0                        # [B, sc, K]
        safe_idx = idx_c.clamp(min=0).long()      # [B, sc, K]

        # Gather kv [B, N, D] -> [B, sc, K, D]
        kv_sel = kv.gather(1, safe_idx.view(B, sc * K, 1).expand(-1, -1, D)).view(B, sc, K, D).float()
        scores = torch.einsum("bshd,bskd->bshk", q_c, kv_sel) * softmax_scale
        scores = scores.masked_fill(~valid.unsqueeze(2), -float("inf"))

        m = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
        exp_s = torch.exp(scores - m).masked_fill(~valid.unsqueeze(2), 0.0)
        denom = exp_s.sum(dim=-1, keepdim=True) + torch.exp(sink - m)
        probs = exp_s / denom
        out[:, st:en] = torch.einsum("bshk,bskd->bshd", probs, kv_sel).to(q.dtype)
        del q_c, kv_sel, scores, m, exp_s, denom, probs

    return out


# ---------------------------------------------------------------------------
# 4. Exact Hyper-Connections Sinkhorn
# ---------------------------------------------------------------------------

@torch.no_grad()
def hc_split_sinkhorn(
    mixes: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    hc_mult: int = 4,
    sinkhorn_iters: int = 20,
    eps: float = 1e-6,
):
    if hc_mult == 4 and mixes.is_cuda and mixes.dtype == torch.float32:
        return DSE8CudaKernels.get(mixes.device).hc_split_sinkhorn_hc4(mixes, hc_scale, hc_base, sinkhorn_iters, eps)
    hc = hc_mult
    pre = torch.sigmoid(mixes[..., :hc] * hc_scale[0] + hc_base[:hc]) + eps
    post = 2.0 * torch.sigmoid(mixes[..., hc : 2 * hc] * hc_scale[1] + hc_base[hc : 2 * hc])
    comb = (mixes[..., 2 * hc :] * hc_scale[2] + hc_base[2 * hc :]).unflatten(-1, (hc, hc))
    comb = comb.softmax(dim=-1) + eps
    comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + eps)
        comb = comb / (comb.sum(dim=-2, keepdim=True) + eps)
    return pre, post, comb


# ---------------------------------------------------------------------------
# 5. Analytical 256-Point Unit-Sphere E8 LUT (8 KB!) for 1.0625-bit Engram
# ---------------------------------------------------------------------------

def build_engram_e8_lut(device: torch.device) -> torch.Tensor:
    """
    Exact inverse of `encode_engram_chunk_gpu` in `compress_ds_engram_1bit.py`:
      - 0..111:   Type-A E8 roots (+-1/sqrt(2) at pair a < b)
      - 112..239: Type-B E8 roots (+-1/sqrt(8) at all 8 coords, even negative parity)
      - 240..255: Type-C orthoplex axes (+-1.0 at single axis)
    Returns [256, 8] float32 tensor on `device`.
    """
    lut = np.zeros((256, 8), dtype=np.float32)
    inv_s2 = 1.0 / math.sqrt(2.0)
    inv_s8 = 1.0 / math.sqrt(8.0)

    # Type-A: 28 pairs (a < b) x 4 sign combos = 112
    pairs = [(a, b) for a in range(8) for b in range(a + 1, 8)]
    for pid, (a, b) in enumerate(pairs):
        for sbits in range(4):
            code = (pid << 2) | sbits
            sa = -1.0 if (sbits & 1) else 1.0
            sb = -1.0 if (sbits & 2) else 1.0
            lut[code, a] = sa * inv_s2
            lut[code, b] = sb * inv_s2

    # Type-B: 128 codes with bits 0..6 explicit and bit 7 = parity(bits 0..6)
    for m in range(128):
        code = 112 + m
        parity = bin(m).count("1") & 1
        full_mask = m | (parity << 7)
        for k in range(8):
            lut[code, k] = -inv_s8 if ((full_mask >> k) & 1) else inv_s8

    # Type-C: 8 axes x 2 signs = 16
    for axis in range(8):
        lut[240 + (axis << 1) + 0, axis] = 1.0
        lut[240 + (axis << 1) + 1, axis] = -1.0

    return torch.from_numpy(lut).to(device)


# ---------------------------------------------------------------------------
# 6. E8S 2.125-bit MoE Linear (Fused 32KB-SMEM NVRTC CUDA on decode + PyTorch GEMM on prefill)
# ---------------------------------------------------------------------------

@torch.no_grad()
def e8s_2bit_linear_rot(
    x_rot: torch.Tensor,        # [N, K] bf16/f32, ALREADY FWHT_256-rotated!
    c1: torch.Tensor,           # [M, K//8] int16 on GPU
    scales_u8: torch.Tensor,    # [M, K//64] uint8 (FP8 e4m3fn) on GPU
    s_global: float,
    cb_inv_bf16: torch.Tensor,  # [65536, 8] bf16 on GPU
    use_triton: bool = True,    # enables fused NVRTC CUDA SMEM matvec on N==1 decode
) -> torch.Tensor:
    """
    Compute y = x_rot @ W_rot^T where W_rot is E8S 2.125-bit compressed.
    Returns float32 [N, M] for exact SwiGLU / accumulation.
    """
    N, K = x_rot.shape
    M = c1.shape[0]

    if use_triton and N == 1 and c1.is_cuda and (K % 64 == 0) and K <= 8192:
        x_bf16 = x_rot[0].to(torch.bfloat16).contiguous()
        out = DSE8CudaKernels.get(c1.device).e8s_matvec(x_bf16, c1, scales_u8, float(s_global))
        return out.unsqueeze(0)

    # Exact PyTorch dequant + Tensor-Core GEMM (fast for prefill / N > 1)
    idx = c1.to(torch.int32) & 0xFFFF
    w = cb_inv_bf16[idx].view(M, K // 64, 64)
    sc = (scales_u8.view(torch.float8_e4m3fn).float() * float(s_global)).to(torch.bfloat16)
    W_bf16 = (w * sc.unsqueeze(-1)).view(M, K)
    return F.linear(x_rot.to(torch.bfloat16), W_bf16).float()


@torch.no_grad()
def e8s_1p5bit_linear_rot(
    x_rot: torch.Tensor,         # [N, K] bf16/f32, ALREADY FWHT_256-rotated!
    c12: torch.Tensor,           # [M, (K//64)*3] int32 packed 12-bit codes on GPU
    scales_u8: torch.Tensor,     # [M, K//128] uint8 (FP8 e4m3fn) on GPU
    s_global: float,
    cb_1p5_bf16: torch.Tensor,   # [4096, 8] bf16 on GPU
) -> torch.Tensor:
    """Exact PyTorch prefill/PPL linear for E8S-1.5625bit (12-bit packed + blk128 FP8 scales)."""
    N, K = x_rot.shape
    M = c12.shape[0]
    idx = unpack_12bit_i32(c12)
    w = cb_1p5_bf16[idx].view(M, K // 128, 128)
    sc = (scales_u8.view(torch.float8_e4m3fn).float() * float(s_global)).to(torch.bfloat16)
    W_bf16 = (w * sc.unsqueeze(-1)).view(M, K)
    return F.linear(x_rot.to(torch.bfloat16), W_bf16).float()
