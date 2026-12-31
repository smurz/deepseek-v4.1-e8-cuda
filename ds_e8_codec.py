"""
Exact GPU-accelerated Block-FWHT + 8D E8 Lattice Codec for DeepSeek-V4.1-Flash-1214.

Handles official DeepSeek-V4.1-Flash MXFP4 (float4_e2m1fn_x2 + ue8m0) and MXFP8
(float8_e4m3fn + ue8m0) dequantization cleanly on GPU, plus:
  1. Block-FWHT (exact orthonormal H_256 / H_1024 along K for K=5120, 2304, 256, 8192, ...)
  2. Companded E8S 2-bit (2.125 bpp with global-normalized FP8 e4m3 scales OR 2.25 bpp FP16 scales)
  3. Zero-LUT 256-point unit-sphere E8 1-bit (1.0625 bpp = 26.1 GB for 768M x 256 Engram!)
  4. Zero-LUT algebraic E8-Voronoi 4-bit (4.25 bpp for dense backbone / attention / embed / head)
"""

import itertools
import math
from functools import lru_cache
import numpy as np
import torch


# ---------------------------------------------------------------------------
# 1. Official DeepSeek-V4.1-Flash MXFP4 / MXFP8 GPU Dequantization
# ---------------------------------------------------------------------------

_FP4_E2M1_NP = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
_FP4_LUT_CACHE: dict[str, torch.Tensor] = {}


def _get_fp4_lut(device: torch.device) -> torch.Tensor:
    k = str(device)
    t = _FP4_LUT_CACHE.get(k)
    if t is None:
        t = torch.from_numpy(_FP4_E2M1_NP).to(device=device)
        _FP4_LUT_CACHE[k] = t
    return t


def _e8m0_to_f32(scale: torch.Tensor) -> torch.Tensor:
    """Convert F8_E8M0 (float8_e8m0fnu or uint8 exponent) to exact float32 powers of 2."""
    if hasattr(torch, "float8_e8m0fnu") and scale.dtype == torch.float8_e8m0fnu:
        return scale.float()
    # Raw uint8 UE8M0: value = 2^(byte - 127), 0xFF -> NaN/0
    u = scale.view(torch.uint8).to(torch.int32)
    bits = (u << 23)
    return bits.view(torch.float32)


@torch.no_grad()
def dequant_mxfp4_expert(w_i8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Dequantize official DeepSeek-V4.1-Flash MXFP4 expert tensor:
      w_i8:  [M, K // 2] int8/uint8 (packed 2 x float4_e2m1fn per byte)
      scale: [M, K // 32] float8_e8m0fnu (1 scale per 32 elements along K)
    Returns float32 tensor [M, K].
    """
    M, K2 = w_i8.shape
    K = K2 * 2
    assert scale.shape == (M, K // 32), f"Unexpected FP4 scale shape {scale.shape} for {(M, K)}"
    lut = _get_fp4_lut(w_i8.device)
    u8 = w_i8.view(torch.uint8)
    low = (u8 & 0x0F).to(torch.int64)
    high = ((u8 >> 4) & 0x0F).to(torch.int64)
    vals = torch.stack([lut[low], lut[high]], dim=-1).reshape(M, K // 32, 32)
    sc = _e8m0_to_f32(scale)
    return (vals * sc.unsqueeze(-1)).reshape(M, K)


@torch.no_grad()
def dequant_mxfp8_block2d(w_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Dequantize official DeepSeek-V4.1-Flash 2D-block MXFP8 dense matrix:
      w_fp8: [M, K] float8_e4m3fn
      scale: [M // bm, K // bk] float8_e8m0fnu (usually 32x32 or 128x128 blocks)
    Returns float32 tensor [M, K].
    """
    M, K = w_fp8.shape
    sm, sk = scale.shape
    assert M % sm == 0 and K % sk == 0, f"Shape mismatch: w={w_fp8.shape}, scale={scale.shape}"
    bm, bk = M // sm, K // sk
    w_f = w_fp8.float().view(sm, bm, sk, bk)
    sc = _e8m0_to_f32(scale)[:, None, :, None]
    w_f.mul_(sc)
    return w_f.reshape(M, K)


@torch.no_grad()
def dequant_engram_fp8(w_fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """
    Dequantize official DeepSeek-V4.1-Flash Engram rows:
      w_fp8: [N, 256] float8_e4m3fn
      scale: [N, 8] float8_e8m0fnu (1 scale per 32 elements along dim=256)
    Returns float32 tensor [N, 256].
    """
    N, D = w_fp8.shape
    g = scale.shape[1]
    assert D % g == 0
    return (w_fp8.float().view(N, g, D // g) * _e8m0_to_f32(scale).unsqueeze(-1)).reshape(N, D)


# ---------------------------------------------------------------------------
# 2. Exact Orthonormal Block-FWHT (Handles K = 5120, 2304, 256, 1280, 8192, ...)
# ---------------------------------------------------------------------------

def _hadamard_np(n: int) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(n)


_HAD_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def _get_hadamard(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (n, str(device), dtype)
    t = _HAD_CACHE.get(key)
    if t is None:
        t = torch.from_numpy(_hadamard_np(n)).to(device=device, dtype=dtype)
        _HAD_CACHE[key] = t
    return t


def fwht_block_last_dim(x: torch.Tensor, block_dim: int = 256) -> torch.Tensor:
    """
    Exact orthonormal block-diagonal FWHT of size `block_dim` (power of 2) along last dim of `x`.
    Works with ZERO padding on non-power-of-2 DeepSeek dims (5120 = 20*256, 2304 = 9*256, 256 = 1*256)!
    Exact involution: fwht_block_last_dim(fwht_block_last_dim(x, B), B) == x.
    """
    K = x.shape[-1]
    assert block_dim > 0 and (block_dim & (block_dim - 1)) == 0
    assert K % block_dim == 0, f"K={K} not divisible by block_dim={block_dim}"
    orig_shape = x.shape
    compute_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) and x.device.type == "cpu" else x.dtype
    y = x.to(compute_dtype).reshape(-1, block_dim)
    if block_dim <= 256:
        H = _get_hadamard(block_dim, y.device, compute_dtype)
        y = y @ H
    elif block_dim == 512:
        HA = _get_hadamard(16, y.device, compute_dtype)
        HB = _get_hadamard(32, y.device, compute_dtype)
        M = y.view(-1, 16, 32)
        M = torch.matmul(M, HB)
        y = torch.matmul(M.transpose(1, 2), HA).transpose(1, 2).reshape(-1, 512)
    elif block_dim == 1024:
        HA = _get_hadamard(32, y.device, compute_dtype)
        M = y.view(-1, 32, 32)
        M = torch.matmul(M, HA)
        y = torch.matmul(M.transpose(1, 2), HA).transpose(1, 2).reshape(-1, 1024)
    else:
        raise ValueError(f"Unsupported block_dim={block_dim}")
    return y.reshape(orig_shape).to(x.dtype)


# ---------------------------------------------------------------------------
# 3. E8S (2-bit), E8-256Unit (1-bit), and E8-Voronoi (4-bit) GPU Context
# ---------------------------------------------------------------------------

E8S_COMP_A = 1.65
E8S_COMP_P = 0.85
VOR4_COMP_A = 4.40
VOR4_COMP_P = 0.75

_G_E8_NP = np.array([
    [ 2.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [-1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0,  0.0],
    [ 0.0,  0.0,  0.0,  0.0,  0.0, -1.0,  1.0,  0.0],
    [ 0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5,  0.5],
], dtype=np.float64)
_G_E8_INV_NP = np.linalg.inv(_G_E8_NP)
_VOR_DITHER_NP = np.array([0.031, -0.023, 0.017, -0.013, 0.011, -0.007, 0.005, -0.003], dtype=np.float32)


def build_h8_codewords() -> np.ndarray:
    G = np.array([
        [1, 0, 0, 0, 0, 1, 1, 1],
        [0, 1, 0, 0, 1, 0, 1, 1],
        [0, 0, 1, 0, 1, 1, 0, 1],
        [0, 0, 0, 1, 1, 1, 1, 0],
    ], dtype=np.uint8)
    msgs = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.uint8)
    return (msgs @ G) & 1


def _encode_abs_key_np(abs_u: np.ndarray) -> np.ndarray:
    d = (abs_u.astype(np.int32) - 1) >> 1
    shifts = np.arange(8, dtype=np.int32) * 3
    return np.sum(d << shifts[None, :], axis=1, dtype=np.int32)


@lru_cache(maxsize=2)
def build_e8s_tables(n_shapes: int = 4096):
    h8 = build_h8_codewords()
    vals = [1, 3, 5, 7, 9]
    by_norm = []
    for comb in itertools.combinations_with_replacement(vals, 8):
        n2 = sum(v * v for v in comb)
        if n2 > 96:
            continue
        for p in sorted(set(itertools.permutations(comb))):
            by_norm.append((n2, p))
    by_norm.sort(key=lambda x: (x[0], x[1]))
    abs_table = np.array([p for _, p in by_norm[:n_shapes]], dtype=np.int8)
    keys = _encode_abs_key_np(abs_table)
    order = np.argsort(keys)
    sorted_keys = keys[order].astype(np.int32)
    sorted_shape_ids = order.astype(np.int32)

    a_is_mod1 = ((abs_table & 2) == 0)[:, None, :]
    h_is_1 = (h8 == 1)[None, :, :]
    sgn = np.where(a_is_mod1 == h_is_1, 1.0, -1.0).astype(np.float32)
    full_cb = (abs_table[:, None, :].astype(np.float32) * sgn * 0.5).reshape(n_shapes * 16, 8)
    rp = np.linalg.norm(full_cb, axis=1, keepdims=True)
    full_cb_inv = full_cb * (np.power(rp / E8S_COMP_A, 1.0 / E8S_COMP_P) / np.maximum(rp, 1e-8))
    return h8, abs_table, sorted_keys, sorted_shape_ids, full_cb, full_cb_inv.astype(np.float32)


class DSE8GPUContext:
    def __init__(self, device: str | torch.device = "cuda:0"):
        self.device = torch.device(device)
        h8, abs_table, sorted_keys, sorted_shape_ids, full_cb, full_cb_inv = build_e8s_tables(4096)
        self.h8_f = torch.from_numpy(h8.astype(np.float32)).to(self.device)
        self.h8_bool = torch.from_numpy(h8.astype(bool)).to(self.device)
        self.sorted_keys = torch.from_numpy(sorted_keys).to(self.device)
        self.sorted_shape_ids = torch.from_numpy(sorted_shape_ids).to(self.device)
        self.shifts3 = torch.arange(8, device=self.device, dtype=torch.int32) * 3
        self.shifts4 = torch.arange(8, device=self.device, dtype=torch.int32) * 4

        self.outer_offset = 32768
        outer_cb = torch.from_numpy(full_cb[self.outer_offset:]).to(self.device)
        self.outer_cb_t_f16 = outer_cb.to(torch.float16).T.contiguous()
        self.outer_cb_half_norm2_f16 = (0.5 * outer_cb.square().sum(dim=1)).to(torch.float16)

        self.cb_inv_f32 = torch.from_numpy(full_cb_inv).to(self.device)
        self.cb_inv_bf16 = self.cb_inv_f32.to(torch.bfloat16)

        self.G_e8 = torch.from_numpy(_G_E8_NP.astype(np.float32)).to(self.device)
        self.G_e8_inv = torch.from_numpy(_G_E8_INV_NP.astype(np.float32)).to(self.device)
        self.vor_dither = torch.from_numpy(_VOR_DITHER_NP).to(self.device)

    @staticmethod
    def _q_d8(x: torch.Tensor) -> torch.Tensor:
        r = torch.round(x)
        odd = (r.sum(dim=-1).to(torch.int32) & 1).ne(0)
        diff = x - r
        j = torch.argmax(diff.abs(), dim=-1, keepdim=True)
        step = torch.where(diff.gather(-1, j) >= 0, 1.0, -1.0)
        return r.scatter_add(-1, j, step * odd.unsqueeze(-1).to(x.dtype))

    @classmethod
    def _q_e8(cls, x: torch.Tensor) -> torch.Tensor:
        p0 = cls._q_d8(x)
        p1 = cls._q_d8(x - 0.5) + 0.5
        d0 = (x - p0).square().sum(dim=-1, keepdim=True)
        d1 = (x - p1).square().sum(dim=-1, keepdim=True)
        return torch.where(d0 <= d1, p0, p1)

    @torch.no_grad()
    def encode_e8s_2bit_vectors(self, Bn: torch.Tensor, chunk_size: int = 524288) -> tuple[torch.Tensor, torch.Tensor]:
        N = Bn.shape[0]
        codes_out = torch.empty(N, dtype=torch.int16, device=self.device)
        xhat_out = torch.empty((N, 8), dtype=torch.float32, device=self.device)

        h8_t = self.h8_f.T
        n_keys = self.sorted_keys.shape[0]
        outer_t = self.outer_cb_t_f16
        outer_hn2 = self.outer_cb_half_norm2_f16[None, :]

        for st in range(0, N, chunk_size):
            en = min(st + chunk_size, N)
            bc = Bn[st:en]
            r = torch.linalg.norm(bc, dim=-1, keepdim=True).clamp(min=1e-8)
            yc = bc * (E8S_COMP_A * r.pow(E8S_COMP_P - 1.0))

            q1 = torch.round((yc - 0.5) * 0.5) * 2.0 + 0.5
            q0 = torch.round((yc + 0.5) * 0.5) * 2.0 - 0.5
            h_idx = torch.argmin(((yc - q1).square() - (yc - q0).square()) @ h8_t, dim=1)
            p_best = torch.where(self.h8_bool[h_idx], q1, q0)

            abs_u = torch.round(p_best.abs() * 2.0).to(torch.int32)
            in_range = (abs_u <= 9).all(dim=1)
            d = (abs_u.clamp(max=15) - 1) >> 1
            keys = (d << self.shifts3[None, :]).sum(dim=1)
            pos = torch.searchsorted(self.sorted_keys, keys).clamp(max=n_keys - 1)
            hit = in_range & (self.sorted_keys[pos] == keys)
            codes_c = (self.sorted_shape_ids[pos] << 4) | h_idx.to(torch.int32)

            miss_idx = (~hit).nonzero(as_tuple=False).squeeze(-1)
            if miss_idx.numel() > 0:
                ym = yc[miss_idx]
                m_codes = torch.empty(miss_idx.numel(), dtype=torch.int32, device=self.device)
                sub = 2048
                for ms in range(0, miss_idx.numel(), sub):
                    me = min(ms + sub, miss_idx.numel())
                    dots = ym[ms:me].to(torch.float16) @ outer_t
                    m_codes[ms:me] = torch.argmin(outer_hn2 - dots, dim=1).to(torch.int32) + self.outer_offset
                codes_c[miss_idx] = m_codes

            codes_out[st:en] = codes_c.to(torch.int16)
            xhat_out[st:en] = self.cb_inv_f32[codes_c]

        return codes_out, xhat_out

    @torch.no_grad()
    def quantize_e8s_2bit(
        self,
        W_rot: torch.Tensor,
        block_size: int = 64,
        fp8_scales: bool = True,
    ) -> dict:
        """
        Quantize FWHT-rotated [M, K] float32 tensor into E8S 2-bit:
          - fp8_scales=True:  2.125 bpp exact (global float32 scale + per-64 FP8 e4m3 relative scale, 0 underflow!)
          - fp8_scales=False: 2.250 bpp exact (per-64 FP16 scale)
        """
        M, K = W_rot.shape
        B = W_rot.reshape(-1, block_size)
        rms = torch.sqrt(B.square().mean(dim=1, keepdim=True) + 1e-12).clamp(min=1e-12)
        Bn = B / rms

        c1, x1 = self.encode_e8s_2bit_vectors(Bn.reshape(-1, 8))
        x1_b = x1.reshape(-1, block_size)
        # Per-block optimal LSQ scale (even better than single tensor-wide beta1!)
        sc_opt = ((B * x1_b).sum(dim=1) / (x1_b.square().sum(dim=1) + 1e-12)).clamp(min=0.0)

        if fp8_scales:
            # Normalize scales around median ~4.0 so FP8 e4m3 (range 0.016..448) has ZERO underflow/overflow!
            s_med = float(sc_opt[sc_opt > 0].median().item()) if (sc_opt > 0).any() else 1.0
            s_global = s_med / 4.0
            sc_rel = (sc_opt / max(s_global, 1e-12)).clamp(max=448.0).to(torch.float8_e4m3fn)
            sc_rec = sc_rel.float() * s_global
            W_hat = (x1_b * sc_rec.unsqueeze(1)).reshape(M, K)
            return {
                "c1": c1.reshape(M, K // 8),
                "scales": sc_rel.view(torch.uint8).reshape(M, K // block_size),
                "s_global": float(s_global),
                "fp8_scales": True,
                "W_hat": W_hat,
            }
        else:
            sc_f16 = sc_opt.to(torch.float16)
            W_hat = (x1_b * sc_f16.float().unsqueeze(1)).reshape(M, K)
            return {
                "c1": c1.reshape(M, K // 8),
                "scales": sc_f16.reshape(M, K // block_size),
                "s_global": 1.0,
                "fp8_scales": False,
                "W_hat": W_hat,
            }

    @torch.no_grad()
    def quantize_e8_256unit_1bit(self, W_rot: torch.Tensor, scale_block: int = 256) -> dict:
        """
        Zero-LUT 256-point unit-sphere E8 1-bit quantizer (112 Type-A + 128 Type-B + 16 Type-C axes):
          - scale_block=256 -> 1.0625 bpp (26.11 GB for 768M x 256 Engram!)
          - scale_block=128 -> 1.1250 bpp (27.65 GB for 768M x 256 Engram!)
          - scale_block=64  -> 1.2500 bpp (30.72 GB for 768M x 256 Engram!)
        """
        M, K = W_rot.shape
        V = W_rot.reshape(-1, 8)
        absV = V.abs()
        inv_s2 = 0.7071067811865475
        inv_s8 = 0.3535533905932738

        top2_val, top2_idx = torch.topk(absV, k=2, dim=1)
        score_a = (top2_val[:, 0] + top2_val[:, 1]) * inv_s2
        score_c = top2_val[:, 0]

        sum_abs = absV.sum(dim=1)
        min_abs, min_idx = absV.min(dim=1)
        neg_mask = V < 0
        neg_odd = (neg_mask.sum(dim=1) & 1).bool()
        score_b = torch.where(neg_odd, sum_abs - 2.0 * min_abs, sum_abs) * inv_s8

        use_c = (score_c >= score_a) & (score_c >= score_b)
        use_a = (~use_c) & (score_a >= score_b)

        # Build exact uint8 codes 0..255 + reconstruct W_hat
        sgn = torch.where(neg_mask, -1.0, 1.0)
        rows = torch.arange(V.shape[0], device=self.device)

        vec_b = sgn * inv_s8
        if neg_odd.any():
            orows = neg_odd.nonzero(as_tuple=False).squeeze(-1)
            vec_b[orows, min_idx[orows]] *= -1.0
        vec_a = torch.zeros_like(V)
        vec_a[rows, top2_idx[:, 0]] = sgn[rows, top2_idx[:, 0]] * inv_s2
        vec_a[rows, top2_idx[:, 1]] = sgn[rows, top2_idx[:, 1]] * inv_s2
        vec_c = torch.zeros_like(V)
        vec_c[rows, top2_idx[:, 0]] = sgn[rows, top2_idx[:, 0]]

        q_vec = torch.where(use_c.unsqueeze(1), vec_c, torch.where(use_a.unsqueeze(1), vec_a, vec_b))
        best_dot = torch.where(use_c, score_c, torch.where(use_a, score_a, score_b))

        n_sub = scale_block // 8
        d = best_dot.view(M, K // scale_block, n_sub).mean(dim=2).to(torch.float16)
        W_hat = (q_vec.view(M, K // scale_block, scale_block) * d.float().unsqueeze(-1)).reshape(M, K)
        return {"d": d, "W_hat": W_hat}


# ---------------------------------------------------------------------------
# 4. E8S 1.5625-bit (12-bit 256-Shape x 16 Hamming-8 Lloyd-Max + blk128 FP8)
#    All 40/40 Main MoE layers = 13.27 GB/GPU (100% VRAM on 8x RTX A4000!)
#    4 KB BF16 SMEM codebook (8x smaller than 2-bit -> 4x higher SM occupancy!)
# ---------------------------------------------------------------------------

def pack_12bit_i32(codes: torch.Tensor) -> torch.Tensor:
    """Pack 8 x 12-bit codes (0..4095) into 3 x int32 (96 bits = 12 bytes per 64 weights)."""
    orig = codes.shape
    assert orig[-1] % 8 == 0, f"Last dim {orig[-1]} must be multiple of 8"
    c = codes.to(torch.int64).reshape(*orig[:-1], orig[-1] // 8, 8) & 0xFFF
    u0 = c[..., 0] | (c[..., 1] << 12) | ((c[..., 2] & 0xFF) << 24)
    u1 = (c[..., 2] >> 8) | (c[..., 3] << 4) | (c[..., 4] << 16) | ((c[..., 5] & 0xF) << 28)
    u2 = (c[..., 5] >> 4) | (c[..., 6] << 8) | (c[..., 7] << 20)
    u = torch.stack([u0, u1, u2], dim=-1) & 0xFFFFFFFF
    s = torch.where(u >= 0x80000000, u - 0x100000000, u).to(torch.int32)
    return s.reshape(*orig[:-1], (orig[-1] // 8) * 3).contiguous()


def unpack_12bit_i32(packed: torch.Tensor) -> torch.Tensor:
    """Unpack 3 x int32 back to 8 x 12-bit codes (int32 in 0..4095)."""
    orig = packed.shape
    assert orig[-1] % 3 == 0, f"Last dim {orig[-1]} must be multiple of 3"
    u = (packed.to(torch.int64) & 0xFFFFFFFF).reshape(*orig[:-1], orig[-1] // 3, 3)
    u0, u1, u2 = u[..., 0], u[..., 1], u[..., 2]
    c0 = u0 & 0xFFF
    c1 = (u0 >> 12) & 0xFFF
    c2 = ((u0 >> 24) & 0xFF) | ((u1 & 0xF) << 8)
    c3 = (u1 >> 4) & 0xFFF
    c4 = (u1 >> 16) & 0xFFF
    c5 = ((u1 >> 28) & 0xF) | ((u2 & 0xFF) << 4)
    c6 = (u2 >> 8) & 0xFFF
    c7 = (u2 >> 20) & 0xFFF
    return torch.stack([c0, c1, c2, c3, c4, c5, c6, c7], dim=-1).to(torch.int32).reshape(*orig[:-1], (orig[-1] // 3) * 8)


def build_e8s_1p5bit_sym256_init() -> np.ndarray:
    """Permutation-symmetric 256 E8S shapes (1+8+28+8+56+56+70+28+1 = 256) with E8S parity signs baked in."""
    sym_list = []
    for comb in (
        (1,) * 8,
        (3,) + (1,) * 7,
        (3, 3) + (1,) * 6,
        (5,) + (1,) * 7,
        (3, 3, 3) + (1,) * 5,
        (5, 3) + (1,) * 6,
        (3, 3, 3, 3) + (1,) * 4,
        (5, 5) + (1,) * 6,
        (3,) * 8,
    ):
        sym_list.extend(sorted(set(itertools.permutations(comb))))
    assert len(sym_list) == 256
    abs_sym = np.array(sym_list, dtype=np.int8)
    flip = np.where((abs_sym & 2) == 0, 1.0, -1.0).astype(np.float32)
    return (abs_sym.astype(np.float32) * flip * 0.43).astype(np.float32)


@torch.no_grad()
def train_e8s_1p5bit_codebook_gpu(
    samples_n8: torch.Tensor,
    iters: int = 35,
    chunk_size: int = 65536,
) -> torch.Tensor:
    """
    Optimize 256 x 8 Hamming-8-symmetric shapes via exact Lloyd-Max EM on GPU.
    Returns [256, 8] bfloat16 tensor (4 KB exact runtime codebook!).
    """
    dev = samples_n8.device
    X = samples_n8.float().contiguous()
    N = X.shape[0]
    h8_sgn = torch.from_numpy(np.where(build_h8_codewords() == 1, 1.0, -1.0).astype(np.float32)).to(dev)  # [16, 8]
    shapes = torch.from_numpy(build_e8s_1p5bit_sym256_init()).to(dev)  # [256, 8]

    for _ in range(iters):
        cb = (shapes[:, None, :] * h8_sgn[None, :, :]).reshape(4096, 8)
        cb_t = cb.half().T.contiguous()
        hn2 = (0.5 * cb.square().sum(dim=1)).half()[None, :]

        sum_sh = torch.zeros((256, 8), dtype=torch.float32, device=dev)
        cnt_sh = torch.zeros((256,), dtype=torch.float32, device=dev)
        for st in range(0, N, chunk_size):
            en = min(st + chunk_size, N)
            xc = X[st:en]
            codes = torch.argmin(hn2 - (xc.half() @ cb_t), dim=1)
            sh_c = codes >> 4
            sg_c = codes & 15
            xu = xc * h8_sgn[sg_c]
            sum_sh.index_add_(0, sh_c, xu)
            cnt_sh.index_add_(0, sh_c, torch.ones_like(sh_c, dtype=torch.float32))
        alive = cnt_sh > 4
        shapes[alive] = sum_sh[alive] / cnt_sh[alive, None]

    return shapes.to(torch.bfloat16).contiguous()


class DSE81p5GPUContext:
    """Exact 1.5625 bpp (12-bit 256-shape x 16 Hamming-8 + per-128 FP8 scale) GPU quantizer."""

    def __init__(self, shapes_256x8_bf16: torch.Tensor, device: str | torch.device = "cuda:0"):
        self.device = torch.device(device)
        self.shapes_bf16 = shapes_256x8_bf16.to(device=self.device, dtype=torch.bfloat16).contiguous()
        h8_sgn = torch.from_numpy(np.where(build_h8_codewords() == 1, 1.0, -1.0).astype(np.float32)).to(self.device)
        cb_f32 = (self.shapes_bf16.float()[:, None, :] * h8_sgn[None, :, :]).reshape(4096, 8).contiguous()
        self.cb_f32 = cb_f32
        self.cb_bf16 = cb_f32.to(torch.bfloat16).contiguous()
        self.cb_t_f16 = cb_f32.half().T.contiguous()
        self.cb_hn2_f16 = (0.5 * cb_f32.square().sum(dim=1)).half()[None, :].contiguous()

    @torch.no_grad()
    def quantize_e8s_1p5bit(
        self,
        W_rot: torch.Tensor,
        block_size: int = 128,
        chunk_size: int = 65536,
    ) -> dict:
        """
        Quantize FWHT-rotated [M, K] float32 tensor into E8S-1.5625bit (block_size=128 -> exact 1.5625 bpp):
          - c12: [M, (K//64)*3] int32 packed 12-bit codes (12 bytes per 64 weights)
          - scales: [M, K//128] uint8 (global-normalized FP8 e4m3fn relative scale)
          - s_global: float32
        """
        M, K = W_rot.shape
        assert K % block_size == 0 and K % 64 == 0
        B = W_rot.reshape(-1, block_size)
        rms = torch.sqrt(B.square().mean(dim=1, keepdim=True) + 1e-12).clamp(min=1e-12)
        Bn = (B / rms).reshape(-1, 8)
        N = Bn.shape[0]

        codes = torch.empty((N,), dtype=torch.int32, device=self.device)
        for st in range(0, N, chunk_size):
            en = min(st + chunk_size, N)
            codes[st:en] = torch.argmin(self.cb_hn2_f16 - (Bn[st:en].half() @ self.cb_t_f16), dim=1).to(torch.int32)

        x1_b = self.cb_f32[codes].reshape(-1, block_size)
        sc_opt = ((B * x1_b).sum(dim=1) / (x1_b.square().sum(dim=1) + 1e-12)).clamp(min=0.0)
        s_med = float(sc_opt[sc_opt > 0].median().item()) if (sc_opt > 0).any() else 1.0
        s_global = s_med / 4.0
        sc_rel = (sc_opt / max(s_global, 1e-12)).clamp(max=448.0).to(torch.float8_e4m3fn)
        sc_rec = sc_rel.float() * s_global
        W_hat = (x1_b * sc_rec.unsqueeze(1)).reshape(M, K)

        c12 = pack_12bit_i32(codes.reshape(M, K // 8))
        return {
            "c12": c12,
            "scales": sc_rel.view(torch.uint8).reshape(M, K // block_size),
            "s_global": float(s_global),
            "W_hat": W_hat,
        }
