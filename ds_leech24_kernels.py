"""
Ultra-Fast Fused Ampere (sm_86+) GPU-Driven CUDA C++ MoE Kernels for 24D Algebraic Leech (L24S)
on DeepSeek-V4.1-Flash-1214 (760B).

Ported from Qwen4 v2.0 `leech24_cuda_kernels.py` and re-architected for DeepSeek-V4.1's
v8 CUDA-Graph GPU-driven 8x RTX A4000 MoE runtime:
  - Dimensions: w1/w3 [2304, 5120] -> [768, 640] 3x8 tiles (EXACT, 0 pad, K8=640 = 20*32);
                w2    [5120, 2304] -> [1707, 288] 3x8 tiles (1 pad row, K8=288 = 9*32).
  - ONLY 10.7 KB static SMEM (vs 42.1 KB in E8S 2-bit -> 100% max sm_86 occupancy = 6 blocks/SM!):
      256B Linear Golay (s_glo[64] ^ s_ghi[64]) + 2.4 KB Pascal + 1.4 KB Offsets + 6.9 KB Compact Meta!
  - Zero-division (__umul64hi / __umulhi), zero-I2F nested bitmask dot product (fast m4==0 path).
  - ILP=2 interleaved decoding:
      * gate_up pairs w1[rg, t] & w3[rg, t] simultaneously -> 1x x_rot uint4 load per column tile!
      * down_accum B_tok==1 fast path (85%+ of S=6 verify & 100% of S=1 decode) uses ILP=2 tile pairs!
      * down_accum B_tok>=2 decodes every unique expert tile ONCE across all tokens sharing it!
  - 100% CUDA Graph safe (fixed grids driven by GPU worklist d_n_uniq/d_loc_id/d_n_act/d_in_packed/d_w_packed)
    and works identically on VRAM and NUMA Zero-Copy PCIe DMA pointers!
"""

from __future__ import annotations

import ctypes
import time

import numpy as np
import torch

from ds_leech24_codec import DSL24SGPUCodec, build_l24s_tables, pack_6bit_gains
from ds_nvrtc import CudaModule, _ArgPack


def _build_ds_l24s_cuda_source() -> str:
    tb = build_l24s_tables()
    M = tb["M"]
    assert int(tb["d1"].max()) <= 65535
    assert int(tb["d_sub"][:, :3].max()) <= 65535
    assert int(tb["d_sub"][:, 3].max()) <= 4
    assert int(tb["k_arr"][:, 3].max()) <= 3
    assert int(tb["k_arr"][:, 4].max()) <= 3
    assert int(tb["k_arr"][:, 5].max()) <= 1

    binom25 = tb["binom_unrank"][:24, :25].copy()

    def arr_u32(a):
        return ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())

    def arr_u16(a):
        return ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())

    def arr_u64(a):
        return ", ".join(f"{int(x)}ULL" for x in np.asarray(a).ravel())

    def arr_u8(a):
        return ", ".join(str(int(x)) for x in np.asarray(a).ravel())

    def arr_f32(a):
        return ", ".join(f"{float(x):.8f}f" for x in np.asarray(a).ravel())

    k_pad = np.zeros((M, 8), dtype=np.uint8)
    k_pad[:, :6] = tb["k_arr"]

    header = f"""
#define L24S_M {M}
__constant__ unsigned short c_glo[64] = {{ {arr_u16(tb['g_lo_tab'])} }};
__constant__ unsigned short c_ghi[64] = {{ {arr_u16(tb['g_hi_tab'])} }};
__constant__ unsigned long long c_ms_off[{M + 1}] = {{ {arr_u64(tb['offsets'])} }};
__constant__ float c_ms_inv_norm[{M}] = {{ {arr_f32(tb['inv_norm'])} }};
__constant__ unsigned char c_ms_k[{M * 8}] = {{ {arr_u8(k_pad)} }};
__constant__ unsigned short c_ms_d1[{M}] = {{ {arr_u16(tb['d1'])} }};
__constant__ unsigned long long c_ms_m1[{M}] = {{ {arr_u64(tb['m1'])} }};
__constant__ unsigned short c_ms_dsub[{M * 4}] = {{ {arr_u16(tb['d_sub'])} }};
__constant__ unsigned int c_ms_msub[{M * 4}] = {{ {arr_u32(tb['m_sub'])} }};
__constant__ unsigned int c_binom25[600] = {{ {arr_u32(binom25)} }};
"""
    return header + _DS_L24S_BODY


_DS_L24S_BODY = r"""
__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}
__device__ __forceinline__ unsigned short f32_to_bf16(float f) {
    unsigned int u = __float_as_uint(f);
    unsigned int r = 0x7FFFu + ((u >> 16) & 1u);
    return (unsigned short)((u + r) >> 16);
}
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

// Ultra-compact 40-byte SMEM metadata (173 * 40 = 6.92 KB!)
struct __align__(8) L24SMetaCompact {
    unsigned long long m1;
    unsigned int msub[4];
    float inv_norm;
    unsigned short d1;
    unsigned short dsub[3];
    unsigned char k[4];
};

__device__ __forceinline__ void load_l24s_smem_v2(
    unsigned short* __restrict__ s_glo,
    unsigned short* __restrict__ s_ghi,
    unsigned int* __restrict__ s_binom,
    unsigned long long* __restrict__ s_off,
    L24SMetaCompact* __restrict__ s_meta
) {
    const int tid = threadIdx.x;
    for (int i = tid; i < 64; i += blockDim.x) {
        s_glo[i] = c_glo[i];
        s_ghi[i] = c_ghi[i];
    }
    for (int i = tid; i < 600; i += blockDim.x) s_binom[i] = c_binom25[i];
    for (int i = tid; i <= L24S_M; i += blockDim.x) s_off[i] = c_ms_off[i];
    for (int i = tid; i < L24S_M; i += blockDim.x) {
        L24SMetaCompact m;
        m.m1 = c_ms_m1[i];
        m.inv_norm = c_ms_inv_norm[i];
        m.d1 = c_ms_d1[i];
        #pragma unroll
        for (int j = 0; j < 4; ++j) m.msub[j] = c_ms_msub[i * 4 + j];
        #pragma unroll
        for (int j = 0; j < 3; ++j) m.dsub[j] = c_ms_dsub[i * 4 + j];
        m.k[0] = c_ms_k[i * 8 + 0];
        m.k[1] = c_ms_k[i * 8 + 1];
        m.k[2] = c_ms_k[i * 8 + 2];
        unsigned int k4 = c_ms_k[i * 8 + 3];
        unsigned int k5 = c_ms_k[i * 8 + 4];
        unsigned int k6 = c_ms_k[i * 8 + 5];
        unsigned int d5m1 = c_ms_dsub[i * 4 + 3] - 1u;
        m.k[3] = (unsigned char)(k4 | (k5 << 2) | (k6 << 4) | (d5m1 << 5));
        s_meta[i] = m;
    }
}

__device__ __forceinline__ unsigned int unpack_gain6(const unsigned int* __restrict__ g_row, int t) {
    const int grp = t >> 4;
    const int j = t & 15;
    const int bp = j * 6;
    const int w = bp >> 5;
    const int sh = bp & 31;
    const unsigned int v0 = __ldg(&g_row[grp * 3 + w]);
    unsigned int val = (v0 >> sh) & 63u;
    if (sh > 26) {
        const unsigned int v1 = __ldg(&g_row[grp * 3 + w + 1]);
        val |= (v1 << (32 - sh)) & 63u;
    }
    return val;
}

__device__ __forceinline__ unsigned int decode_golay_256b(
    unsigned int g_idx,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi
) {
    unsigned int par = (unsigned int)(s_glo[g_idx & 63u] ^ s_ghi[g_idx >> 6]);
    return g_idx | (par << 12);
}

__device__ __forceinline__ void decode_levels_2_to_6(
    const L24SMetaCompact& mt,
    unsigned int m1,
    unsigned int r_rest,
    const unsigned int* __restrict__ s_binom,
    unsigned int& m2, unsigned int& m3, unsigned int& m4, unsigned int& m5, unsigned int& m6
) {
    m2 = 0u; m3 = 0u; m4 = 0u; m5 = 0u; m6 = 0u;
    const int k1 = (int)mt.k[0];
    const int k2 = (int)mt.k[1];
    if (k2 == 0) return;

    unsigned int d2 = (unsigned int)mt.dsub[0];
    unsigned int r2 = (d2 == 1u) ? r_rest : __umulhi(r_rest, mt.msub[0]);
    unsigned int t2 = r_rest - r2 * d2;
    unsigned int tmp = m1;
    int rk = k2;
    for (int j = k1 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r2 >= c) ? 1u : 0u;
        r2 -= take ? c : 0u;
        rk -= (int)take;
        m2 |= (take << idx);
    }

    const int k3 = (int)mt.k[2];
    if (k3 == 0) return;
    unsigned int d3 = (unsigned int)mt.dsub[1];
    unsigned int r3 = (d3 == 1u) ? t2 : __umulhi(t2, mt.msub[1]);
    unsigned int t3 = t2 - r3 * d3;
    tmp = m2;
    rk = k3;
    for (int j = k2 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r3 >= c) ? 1u : 0u;
        r3 -= take ? c : 0u;
        rk -= (int)take;
        m3 |= (take << idx);
    }

    const unsigned int pk = (unsigned int)mt.k[3];
    const int k4 = (int)(pk & 3u);
    if (k4 == 0) return;
    unsigned int d4 = (unsigned int)mt.dsub[2];
    unsigned int r4 = (d4 == 1u) ? t3 : __umulhi(t3, mt.msub[2]);
    unsigned int t4 = t3 - r4 * d4;
    tmp = m3;
    rk = k4;
    for (int j = k3 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r4 >= c) ? 1u : 0u;
        r4 -= take ? c : 0u;
        rk -= (int)take;
        m4 |= (take << idx);
    }

    const int k5 = (int)((pk >> 2) & 3u);
    if (k5 == 0) return;
    unsigned int d5 = ((pk >> 5) & 3u) + 1u;
    unsigned int r5 = (d5 == 1u) ? t4 : __umulhi(t4, mt.msub[3]);
    unsigned int r6 = t4 - r5 * d5;
    tmp = m4;
    rk = k5;
    for (int j = k4 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r5 >= c) ? 1u : 0u;
        r5 -= take ? c : 0u;
        rk -= (int)take;
        m5 |= (take << idx);
    }

    const int k6 = (int)((pk >> 4) & 1u);
    if (k6 == 0) return;
    tmp = m5;
    rk = k6;
    for (int j = k5 - 1; j >= 0; --j) {
        int idx = 31 - __clz(tmp);
        tmp ^= (1u << idx);
        unsigned int c = s_binom[j * 25 + rk];
        unsigned int take = (r6 >= c) ? 1u : 0u;
        r6 -= take ? c : 0u;
        rk -= (int)take;
        m6 |= (take << idx);
    }
}

__device__ __forceinline__ void decode_one_tile_masks(
    unsigned int clo, unsigned short chi,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi,
    const unsigned int* __restrict__ s_binom,
    const unsigned long long* __restrict__ s_off,
    const L24SMetaCompact* __restrict__ s_meta,
    unsigned int& m1, unsigned int& m2, unsigned int& m3,
    unsigned int& m4, unsigned int& m5, unsigned int& m6,
    unsigned int& neg_mask,
    float& inv_norm
) {
    unsigned int g_idx = clo & 0xFFFu;
    unsigned long long R = ((unsigned long long)(clo >> 12)) | (((unsigned long long)chi) << 20);
    int lo = 0, hi = L24S_M - 1;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int mid = (lo + hi + 1) >> 1;
        if (R >= s_off[mid]) lo = mid;
        else hi = mid - 1;
    }
    const unsigned long long rem = R - s_off[lo];
    const L24SMetaCompact& mt = s_meta[lo];
    inv_norm = mt.inv_norm;

    unsigned int r1, rr;
    if (mt.d1 == 1u) { r1 = (unsigned int)rem; rr = 0u; }
    else { unsigned long long q = __umul64hi(rem, mt.m1); r1 = (unsigned int)q; rr = (unsigned int)(rem - q * (unsigned long long)mt.d1); }

    m1 = 0u;
    int rk = (int)mt.k[0];
    #pragma unroll
    for (int i = 23; i >= 0; --i) {
        unsigned int c = s_binom[i * 25 + rk];
        unsigned int take = (r1 >= c) ? 1u : 0u;
        r1 -= take ? c : 0u;
        rk -= (int)take;
        m1 |= (take << i);
    }
    decode_levels_2_to_6(mt, m1, rr, s_binom, m2, m3, m4, m5, m6);
    neg_mask = decode_golay_256b(g_idx, s_glo, s_ghi) ^ m1 ^ m2 ^ m3 ^ m4 ^ m5 ^ m6;
}

// 2x INTERLEAVED (ILP=2!) algebraic mask decode of TWO 24D tiles simultaneously!
__device__ __forceinline__ void decode_pair_tile_masks(
    unsigned int loA, unsigned short hiA,
    unsigned int loB, unsigned short hiB,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi,
    const unsigned int* __restrict__ s_binom,
    const unsigned long long* __restrict__ s_off,
    const L24SMetaCompact* __restrict__ s_meta,
    unsigned int& m1A, unsigned int& m2A, unsigned int& m3A,
    unsigned int& m4A, unsigned int& m5A, unsigned int& m6A, unsigned int& negA, float& invA,
    unsigned int& m1B, unsigned int& m2B, unsigned int& m3B,
    unsigned int& m4B, unsigned int& m5B, unsigned int& m6B, unsigned int& negB, float& invB
) {
    unsigned int gA = loA & 0xFFFu;
    unsigned int gB = loB & 0xFFFu;
    unsigned long long RA = ((unsigned long long)(loA >> 12)) | (((unsigned long long)hiA) << 20);
    unsigned long long RB = ((unsigned long long)(loB >> 12)) | (((unsigned long long)hiB) << 20);

    int lo_a = 0, hi_a = L24S_M - 1;
    int lo_b = 0, hi_b = L24S_M - 1;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int mid_a = (lo_a + hi_a + 1) >> 1;
        int mid_b = (lo_b + hi_b + 1) >> 1;
        unsigned long long oa = s_off[mid_a];
        unsigned long long ob = s_off[mid_b];
        if (RA >= oa) lo_a = mid_a; else hi_a = mid_a - 1;
        if (RB >= ob) lo_b = mid_b; else hi_b = mid_b - 1;
    }
    const unsigned long long remA = RA - s_off[lo_a];
    const unsigned long long remB = RB - s_off[lo_b];
    const L24SMetaCompact& mtA = s_meta[lo_a];
    const L24SMetaCompact& mtB = s_meta[lo_b];
    invA = mtA.inv_norm;
    invB = mtB.inv_norm;

    unsigned int r1A, rrA, r1B, rrB;
    if (mtA.d1 == 1u) { r1A = (unsigned int)remA; rrA = 0u; }
    else { unsigned long long q = __umul64hi(remA, mtA.m1); r1A = (unsigned int)q; rrA = (unsigned int)(remA - q * (unsigned long long)mtA.d1); }
    if (mtB.d1 == 1u) { r1B = (unsigned int)remB; rrB = 0u; }
    else { unsigned long long q = __umul64hi(remB, mtB.m1); r1B = (unsigned int)q; rrB = (unsigned int)(remB - q * (unsigned long long)mtB.d1); }

    m1A = 0u; m1B = 0u;
    int rkA = (int)mtA.k[0];
    int rkB = (int)mtB.k[0];
    #pragma unroll
    for (int i = 23; i >= 0; --i) {
        unsigned int cA = s_binom[i * 25 + rkA];
        unsigned int cB = s_binom[i * 25 + rkB];
        unsigned int tA = (r1A >= cA) ? 1u : 0u;
        unsigned int tB = (r1B >= cB) ? 1u : 0u;
        r1A -= tA ? cA : 0u;
        r1B -= tB ? cB : 0u;
        rkA -= (int)tA;
        rkB -= (int)tB;
        m1A |= (tA << i);
        m1B |= (tB << i);
    }

    decode_levels_2_to_6(mtA, m1A, rrA, s_binom, m2A, m3A, m4A, m5A, m6A);
    decode_levels_2_to_6(mtB, m1B, rrB, s_binom, m2B, m3B, m4B, m5B, m6B);
    negA = decode_golay_256b(gA, s_glo, s_ghi) ^ m1A ^ m2A ^ m3A ^ m4A ^ m5A ^ m6A;
    negB = decode_golay_256b(gB, s_glo, s_ghi) ^ m1B ^ m2B ^ m3B ^ m4B ^ m5B ^ m6B;
}

__device__ __forceinline__ void unpack_x8_bf16(const unsigned short* __restrict__ ptr, float x[8]) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr));
    x[0] = bf16_to_f32(v.x & 0xFFFFu); x[1] = bf16_to_f32(v.x >> 16);
    x[2] = bf16_to_f32(v.y & 0xFFFFu); x[3] = bf16_to_f32(v.y >> 16);
    x[4] = bf16_to_f32(v.z & 0xFFFFu); x[5] = bf16_to_f32(v.z >> 16);
    x[6] = bf16_to_f32(v.w & 0xFFFFu); x[7] = bf16_to_f32(v.w >> 16);
}

// Zero-I2F 3x8 dot product against register-held x[8] (single token B_tok==1!)
__device__ __forceinline__ void apply_masks_dot3x8_xreg(
    unsigned int m1, unsigned int m2, unsigned int m3,
    unsigned int m4, unsigned int m5, unsigned int m6,
    unsigned int neg_mask,
    float sc,
    const float x[8],
    float& acc0, float& acc1, float& acc2
) {
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float xv = x[i];

        const unsigned int bit0 = 1u << i;
        float xs0 = (neg_mask & bit0) ? -xv : xv;
        float w0 = (m1 & bit0) ? 3.0f : 1.0f;
        w0 = (m2 & bit0) ? 5.0f : w0;
        w0 = (m3 & bit0) ? 7.0f : w0;
        s0 = fmaf(w0, xs0, s0);

        const unsigned int bit1 = 1u << (i + 8);
        float xs1 = (neg_mask & bit1) ? -xv : xv;
        float w1 = (m1 & bit1) ? 3.0f : 1.0f;
        w1 = (m2 & bit1) ? 5.0f : w1;
        w1 = (m3 & bit1) ? 7.0f : w1;
        s1 = fmaf(w1, xs1, s1);

        const unsigned int bit2 = 1u << (i + 16);
        float xs2 = (neg_mask & bit2) ? -xv : xv;
        float w2 = (m1 & bit2) ? 3.0f : 1.0f;
        w2 = (m2 & bit2) ? 5.0f : w2;
        w2 = (m3 & bit2) ? 7.0f : w2;
        s2 = fmaf(w2, xs2, s2);
    }

    if (__builtin_expect(m4 != 0u, 0)) {
        unsigned int t4 = m4;
        while (t4) {
            int bit = __ffs(t4) - 1;
            t4 &= t4 - 1u;
            unsigned int bm = 1u << bit;
            float dw = (m5 & bm) ? ((m6 & bm) ? 6.0f : 4.0f) : 2.0f;
            float xv = x[bit & 7];
            float xs = (neg_mask & bm) ? -xv : xv;
            if (bit < 8) s0 = fmaf(dw, xs, s0);
            else if (bit < 16) s1 = fmaf(dw, xs, s1);
            else s2 = fmaf(dw, xs, s2);
        }
    }

    acc0 = fmaf(s0, sc, acc0);
    acc1 = fmaf(s1, sc, acc1);
    acc2 = fmaf(s2, sc, acc2);
}

// Multi-token (B_tok in 2..8) 3x8 dot product: decodes tile ONCE for all active tokens!
__device__ __forceinline__ void apply_masks_dot3x8_multi_bf16(
    unsigned int m1, unsigned int m2, unsigned int m3,
    unsigned int m4, unsigned int m5, unsigned int m6,
    unsigned int neg_mask,
    float sc,
    const unsigned short* __restrict__ x_base,
    size_t x_stride,
    int col_off,
    const int* in_r,
    int B_tok,
    float acc0[8], float acc1[8], float acc2[8]
) {
    float w0[8], w1[8], w2[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned int b0 = 1u << i;
        float v0 = (m1 & b0) ? 3.0f : 1.0f;
        v0 = (m2 & b0) ? 5.0f : v0;
        v0 = (m3 & b0) ? 7.0f : v0;
        w0[i] = (neg_mask & b0) ? -v0 : v0;

        const unsigned int b1 = 1u << (i + 8);
        float v1 = (m1 & b1) ? 3.0f : 1.0f;
        v1 = (m2 & b1) ? 5.0f : v1;
        v1 = (m3 & b1) ? 7.0f : v1;
        w1[i] = (neg_mask & b1) ? -v1 : v1;

        const unsigned int b2 = 1u << (i + 16);
        float v2 = (m1 & b2) ? 3.0f : 1.0f;
        v2 = (m2 & b2) ? 5.0f : v2;
        v2 = (m3 & b2) ? 7.0f : v2;
        w2[i] = (neg_mask & b2) ? -v2 : v2;
    }
    if (__builtin_expect(m4 != 0u, 0)) {
        unsigned int t4 = m4;
        while (t4) {
            int bit = __ffs(t4) - 1;
            t4 &= t4 - 1u;
            unsigned int bm = 1u << bit;
            float dw = (m5 & bm) ? ((m6 & bm) ? 6.0f : 4.0f) : 2.0f;
            if (neg_mask & bm) dw = -dw;
            if (bit < 8) w0[bit] += dw;
            else if (bit < 16) w1[bit - 8] += dw;
            else w2[bit - 16] += dw;
        }
    }

    for (int m = 0; m < B_tok; ++m) {
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_base + (size_t)in_r[m] * x_stride + (size_t)col_off));
        float x0 = bf16_to_f32(xv.x & 0xFFFFu), x1 = bf16_to_f32(xv.x >> 16);
        float x2 = bf16_to_f32(xv.y & 0xFFFFu), x3 = bf16_to_f32(xv.y >> 16);
        float x4 = bf16_to_f32(xv.z & 0xFFFFu), x5 = bf16_to_f32(xv.z >> 16);
        float x6 = bf16_to_f32(xv.w & 0xFFFFu), x7 = bf16_to_f32(xv.w >> 16);
        float s0 = w0[0]*x0 + w0[1]*x1 + w0[2]*x2 + w0[3]*x3 + w0[4]*x4 + w0[5]*x5 + w0[6]*x6 + w0[7]*x7;
        float s1 = w1[0]*x0 + w1[1]*x1 + w1[2]*x2 + w1[3]*x3 + w1[4]*x4 + w1[5]*x5 + w1[6]*x6 + w1[7]*x7;
        float s2 = w2[0]*x0 + w2[1]*x1 + w2[2]*x2 + w2[3]*x3 + w2[4]*x4 + w2[5]*x5 + w2[6]*x6 + w2[7]*x7;
        acc0[m] = fmaf(s0, sc, acc0[m]);
        acc1[m] = fmaf(s1, sc, acc1[m]);
        acc2[m] = fmaf(s2, sc, acc2[m]);
    }
}

// =========================================================================
// Kernel 1: GPU-Driven Fused L24S MoE w1 + w3 (10.7 KB SMEM, ILP=2 w1+w3 paired!)
//   Grid: (96, 12, 1), Block: (256, 1, 1) -> 8 tile-rows/block (1 tile-row/warp, 768 total)
//   K = 5120 -> K8 = 640 tiles = exact 20 iters per warp lane!
// =========================================================================
extern "C" __global__ void l24s_moe_gate_up_wl(
    const unsigned short*     __restrict__ x_rot_bf16,  // [S, 5120] bf16
    const unsigned long long* __restrict__ d_lo_w1,     // [n_local] ptrs -> [768, 640] u32
    const unsigned long long* __restrict__ d_hi_w1,     // [n_local] ptrs -> [768, 640] u16
    const unsigned long long* __restrict__ d_g6_w1,     // [n_local] ptrs -> [768, 120] u32
    const unsigned long long* __restrict__ d_gb_w1,     // [n_local] ptrs -> [2] f16
    const unsigned long long* __restrict__ d_lo_w3,     // [n_local] ptrs
    const unsigned long long* __restrict__ d_hi_w3,     // [n_local] ptrs
    const unsigned long long* __restrict__ d_g6_w3,     // [n_local] ptrs
    const unsigned long long* __restrict__ d_gb_w3,     // [n_local] ptrs
    const int*                __restrict__ d_n_uniq,    // [1]
    const int*                __restrict__ d_loc_id,    // [48]
    const int*                __restrict__ d_n_act,     // [48]
    const unsigned int*       __restrict__ d_in_packed, // [48]
    float*                    __restrict__ gate_f32,    // [48, 8, 2304] f32
    float*                    __restrict__ up_f32       // [48, 8, 2304] f32
) {
    const int n_uniq = d_n_uniq[0];
    if (blockIdx.y >= n_uniq) return;

    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_binom[600];
    __shared__ unsigned long long s_off[L24S_M + 1];
    __shared__ L24SMetaCompact s_meta[L24S_M];

    load_l24s_smem_v2(s_glo, s_ghi, s_binom, s_off, s_meta);
    __syncthreads();

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg   = blockIdx.x * 8 + warp;
    if (rg >= 768) return;
    const int r0   = rg * 3;

    for (int u = blockIdx.y; u < n_uniq; u += gridDim.y) {
        const int loc   = d_loc_id[u];
        const int B_tok = d_n_act[u];
        const unsigned int in_p = d_in_packed[u];

        const unsigned int*   lo1 = reinterpret_cast<const unsigned int*>(d_lo_w1[loc]) + (size_t)rg * 640u;
        const unsigned short* hi1 = reinterpret_cast<const unsigned short*>(d_hi_w1[loc]) + (size_t)rg * 640u;
        const unsigned int*   g61 = reinterpret_cast<const unsigned int*>(d_g6_w1[loc]) + (size_t)rg * 120u;
        const unsigned short* gb1 = reinterpret_cast<const unsigned short*>(d_gb_w1[loc]);
        const float gl1 = f16_to_f32(__ldg(&gb1[0]));
        const float gs1 = f16_to_f32(__ldg(&gb1[1]));

        const unsigned int*   lo3 = reinterpret_cast<const unsigned int*>(d_lo_w3[loc]) + (size_t)rg * 640u;
        const unsigned short* hi3 = reinterpret_cast<const unsigned short*>(d_hi_w3[loc]) + (size_t)rg * 640u;
        const unsigned int*   g63 = reinterpret_cast<const unsigned int*>(d_g6_w3[loc]) + (size_t)rg * 120u;
        const unsigned short* gb3 = reinterpret_cast<const unsigned short*>(d_gb_w3[loc]);
        const float gl3 = f16_to_f32(__ldg(&gb3[0]));
        const float gs3 = f16_to_f32(__ldg(&gb3[1]));

        if (B_tok == 1) {
            const int t0 = (int)(in_p & 0xFu);
            const unsigned short* xrow = x_rot_bf16 + (size_t)t0 * 5120u;
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f;
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f;

            for (int s = 0; s < 20; ++s) {
                const int t = s * 32 + lane;
                float x8[8];
                unpack_x8_bf16(xrow + t * 8, x8);

                const unsigned int clo1 = __ldg(&lo1[t]);
                const unsigned short chi1 = __ldg(&hi1[t]);
                const float gain1 = fmaf((float)unpack_gain6(g61, t), gs1, gl1);

                const unsigned int clo3 = __ldg(&lo3[t]);
                const unsigned short chi3 = __ldg(&hi3[t]);
                const float gain3 = fmaf((float)unpack_gain6(g63, t), gs3, gl3);

                unsigned int m1A, m2A, m3A, m4A, m5A, m6A, negA; float invA;
                unsigned int m1B, m2B, m3B, m4B, m5B, m6B, negB; float invB;
                decode_pair_tile_masks(
                    clo1, chi1, clo3, chi3, s_glo, s_ghi, s_binom, s_off, s_meta,
                    m1A, m2A, m3A, m4A, m5A, m6A, negA, invA,
                    m1B, m2B, m3B, m4B, m5B, m6B, negB, invB
                );
                apply_masks_dot3x8_xreg(m1A, m2A, m3A, m4A, m5A, m6A, negA, gain1 * invA, x8, ag0, ag1, ag2);
                apply_masks_dot3x8_xreg(m1B, m2B, m3B, m4B, m5B, m6B, negB, gain3 * invB, x8, au0, au1, au2);
            }

            ag0 = warp_reduce_sum(ag0); ag1 = warp_reduce_sum(ag1); ag2 = warp_reduce_sum(ag2);
            au0 = warp_reduce_sum(au0); au1 = warp_reduce_sum(au1); au2 = warp_reduce_sum(au2);
            if (lane == 0) {
                size_t dst_off = ((size_t)u * 8u) * 2304u + (size_t)r0;
                gate_f32[dst_off + 0] = ag0; gate_f32[dst_off + 1] = ag1; gate_f32[dst_off + 2] = ag2;
                up_f32[dst_off + 0]   = au0; up_f32[dst_off + 1]   = au1; up_f32[dst_off + 2]   = au2;
            }
        } else {
            int in_r[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) in_r[m] = (int)((in_p >> (m * 4)) & 0xFu);

            float ag0[8], ag1[8], ag2[8];
            float au0[8], au1[8], au2[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                ag0[m] = 0.0f; ag1[m] = 0.0f; ag2[m] = 0.0f;
                au0[m] = 0.0f; au1[m] = 0.0f; au2[m] = 0.0f;
            }

            for (int s = 0; s < 20; ++s) {
                const int t = s * 32 + lane;
                const unsigned int clo1 = __ldg(&lo1[t]);
                const unsigned short chi1 = __ldg(&hi1[t]);
                const float gain1 = fmaf((float)unpack_gain6(g61, t), gs1, gl1);

                const unsigned int clo3 = __ldg(&lo3[t]);
                const unsigned short chi3 = __ldg(&hi3[t]);
                const float gain3 = fmaf((float)unpack_gain6(g63, t), gs3, gl3);

                unsigned int m1A, m2A, m3A, m4A, m5A, m6A, negA; float invA;
                unsigned int m1B, m2B, m3B, m4B, m5B, m6B, negB; float invB;
                decode_pair_tile_masks(
                    clo1, chi1, clo3, chi3, s_glo, s_ghi, s_binom, s_off, s_meta,
                    m1A, m2A, m3A, m4A, m5A, m6A, negA, invA,
                    m1B, m2B, m3B, m4B, m5B, m6B, negB, invB
                );
                apply_masks_dot3x8_multi_bf16(m1A, m2A, m3A, m4A, m5A, m6A, negA, gain1 * invA, x_rot_bf16, 5120u, t * 8, in_r, B_tok, ag0, ag1, ag2);
                apply_masks_dot3x8_multi_bf16(m1B, m2B, m3B, m4B, m5B, m6B, negB, gain3 * invB, x_rot_bf16, 5120u, t * 8, in_r, B_tok, au0, au1, au2);
            }

            for (int m = 0; m < B_tok; ++m) {
                float vg0 = warp_reduce_sum(ag0[m]), vg1 = warp_reduce_sum(ag1[m]), vg2 = warp_reduce_sum(ag2[m]);
                float vu0 = warp_reduce_sum(au0[m]), vu1 = warp_reduce_sum(au1[m]), vu2 = warp_reduce_sum(au2[m]);
                if (lane == 0) {
                    size_t dst_off = ((size_t)u * 8u + (size_t)m) * 2304u + (size_t)r0;
                    gate_f32[dst_off + 0] = vg0; gate_f32[dst_off + 1] = vg1; gate_f32[dst_off + 2] = vg2;
                    up_f32[dst_off + 0]   = vu0; up_f32[dst_off + 1]   = vu1; up_f32[dst_off + 2]   = vu2;
                }
            }
        }
    }
}

// =========================================================================
// Kernel 2: Tiny GPU-Driven SwiGLU + Clamp + Router Weight + FWHT_256 (~15 us!)
//   Grid: (9, 48, 1), Block: (256, 1, 1)
// =========================================================================
extern "C" __global__ void moe_swiglu_clamp_w_fwht256_wl(
    const float*              __restrict__ gate_f32,     // [48, 8, 2304]
    const float*              __restrict__ up_f32,       // [48, 8, 2304]
    const float*              __restrict__ gate_weights, // [S * topk]
    const int*                __restrict__ d_n_uniq,     // [1]
    const int*                __restrict__ d_n_act,      // [48]
    const unsigned long long* __restrict__ d_w_packed,   // [48]
    unsigned short*           __restrict__ h_rot_out,    // [48, 8, 2304] bf16
    float limit
) {
    const int u = blockIdx.y;
    if (u >= d_n_uniq[0]) return;
    __shared__ float s[256];
    const int tid = threadIdx.x;
    const int B_tok = d_n_act[u];
    const unsigned long long w_p = d_w_packed[u];
    const int col_base = blockIdx.x * 256;

    for (int m = 0; m < B_tok; ++m) {
        const size_t idx = ((size_t)u * 8u + (size_t)m) * 2304u + (size_t)(col_base + tid);
        float g = gate_f32[idx];
        float v = up_f32[idx];
        if (limit > 0.0f) {
            if (g > limit) g = limit;
            if (v > limit) v = limit;
            if (v < -limit) v = -limit;
        }
        float wt = gate_weights[(w_p >> (m * 8)) & 0xFFu];
        s[tid] = (g / (1.0f + expf(-g))) * v * wt;
        __syncthreads();
        #pragma unroll
        for (int stride = 1; stride < 256; stride <<= 1) {
            if (tid < 128) {
                int pos = ((tid & ~(stride - 1)) << 1) + (tid & (stride - 1));
                float a = s[pos], b = s[pos + stride];
                s[pos] = a + b;
                s[pos + stride] = a - b;
            }
            __syncthreads();
        }
        h_rot_out[idx] = f32_to_bf16(s[tid] * 0.0625f);
        __syncthreads();
    }
}

// =========================================================================
// Kernel 3: GPU-Driven Fused L24S MoE down_proj Accumulator (10.7 KB SMEM, 0 atomics!)
//   Grid: (214, 1, 1), Block: (256, 1, 1) -> 8 tile-rows/block (1707 total, M=5120!)
//   K = 2304 -> K8 = 288 tiles = 4 ILP=2 pairs + 1 tail tile per warp lane!
// =========================================================================
extern "C" __global__ void l24s_moe_down_accum_wl(
    const unsigned short*     __restrict__ h_rot_in,    // [48, 8, 2304] bf16
    const unsigned long long* __restrict__ d_lo_w2,     // [n_local] ptrs -> [1707, 288] u32
    const unsigned long long* __restrict__ d_hi_w2,     // [n_local] ptrs -> [1707, 288] u16
    const unsigned long long* __restrict__ d_g6_w2,     // [n_local] ptrs -> [1707, 54]  u32
    const unsigned long long* __restrict__ d_gb_w2,     // [n_local] ptrs -> [2] f16
    const int*                __restrict__ d_n_uniq,    // [1]
    const int*                __restrict__ d_loc_id,    // [48]
    const int*                __restrict__ d_n_act,     // [48]
    const unsigned int*       __restrict__ d_in_packed, // [48]
    float*                    __restrict__ y_f32        // [S, 5120] f32 (accumulates +=!)
) {
    const int n_uniq = d_n_uniq[0];
    if (n_uniq == 0) return;

    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_binom[600];
    __shared__ unsigned long long s_off[L24S_M + 1];
    __shared__ L24SMetaCompact s_meta[L24S_M];

    load_l24s_smem_v2(s_glo, s_ghi, s_binom, s_off, s_meta);
    __syncthreads();

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg   = blockIdx.x * 8 + warp;
    if (rg >= 1707) return;
    const int r0   = rg * 3;

    for (int u = 0; u < n_uniq; ++u) {
        const int loc   = d_loc_id[u];
        const int B_tok = d_n_act[u];
        const unsigned int in_p = d_in_packed[u];

        const unsigned int*   lo2 = reinterpret_cast<const unsigned int*>(d_lo_w2[loc]) + (size_t)rg * 288u;
        const unsigned short* hi2 = reinterpret_cast<const unsigned short*>(d_hi_w2[loc]) + (size_t)rg * 288u;
        const unsigned int*   g62 = reinterpret_cast<const unsigned int*>(d_g6_w2[loc]) + (size_t)rg * 54u;
        const unsigned short* gb2 = reinterpret_cast<const unsigned short*>(d_gb_w2[loc]);
        const float gl2 = f16_to_f32(__ldg(&gb2[0]));
        const float gs2 = f16_to_f32(__ldg(&gb2[1]));

        if (B_tok == 1) {
            const int t_id = (int)(in_p & 0xFu);
            const unsigned short* hrow = h_rot_in + ((size_t)u * 8u) * 2304u;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;

            // 4 ILP=2 pairs = 256 tiles
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tA = (p * 2) * 32 + lane;
                const int tB = (p * 2 + 1) * 32 + lane;
                float xA[8], xB[8];
                unpack_x8_bf16(hrow + tA * 8, xA);
                unpack_x8_bf16(hrow + tB * 8, xB);

                const unsigned int cloA = __ldg(&lo2[tA]);
                const unsigned short chiA = __ldg(&hi2[tA]);
                const float gainA = fmaf((float)unpack_gain6(g62, tA), gs2, gl2);

                const unsigned int cloB = __ldg(&lo2[tB]);
                const unsigned short chiB = __ldg(&hi2[tB]);
                const float gainB = fmaf((float)unpack_gain6(g62, tB), gs2, gl2);

                unsigned int m1A, m2A, m3A, m4A, m5A, m6A, negA; float invA;
                unsigned int m1B, m2B, m3B, m4B, m5B, m6B, negB; float invB;
                decode_pair_tile_masks(
                    cloA, chiA, cloB, chiB, s_glo, s_ghi, s_binom, s_off, s_meta,
                    m1A, m2A, m3A, m4A, m5A, m6A, negA, invA,
                    m1B, m2B, m3B, m4B, m5B, m6B, negB, invB
                );
                apply_masks_dot3x8_xreg(m1A, m2A, m3A, m4A, m5A, m6A, negA, gainA * invA, xA, a0, a1, a2);
                apply_masks_dot3x8_xreg(m1B, m2B, m3B, m4B, m5B, m6B, negB, gainB * invB, xB, a0, a1, a2);
            }
            // Final 32 tiles (256..287)
            {
                const int tC = 256 + lane;
                float xC[8];
                unpack_x8_bf16(hrow + tC * 8, xC);
                const unsigned int cloC = __ldg(&lo2[tC]);
                const unsigned short chiC = __ldg(&hi2[tC]);
                const float gainC = fmaf((float)unpack_gain6(g62, tC), gs2, gl2);
                unsigned int m1C, m2C, m3C, m4C, m5C, m6C, negC; float invC;
                decode_one_tile_masks(cloC, chiC, s_glo, s_ghi, s_binom, s_off, s_meta, m1C, m2C, m3C, m4C, m5C, m6C, negC, invC);
                apply_masks_dot3x8_xreg(m1C, m2C, m3C, m4C, m5C, m6C, negC, gainC * invC, xC, a0, a1, a2);
            }

            a0 = warp_reduce_sum(a0); a1 = warp_reduce_sum(a1); a2 = warp_reduce_sum(a2);
            if (lane == 0) {
                float* dst = y_f32 + (size_t)t_id * 5120u;
                dst[r0] += a0;
                if (r0 + 1 < 5120) dst[r0 + 1] += a1;
                if (r0 + 2 < 5120) dst[r0 + 2] += a2;
            }
        } else {
            int seq_m[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            const unsigned short* h_u = h_rot_in + ((size_t)u * 8u) * 2304u;
            float acc0[8], acc1[8], acc2[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; acc2[m] = 0.0f; }

            for (int s = 0; s < 9; ++s) {
                const int t = s * 32 + lane;
                const unsigned int clo = __ldg(&lo2[t]);
                const unsigned short chi = __ldg(&hi2[t]);
                const float gain = fmaf((float)unpack_gain6(g62, t), gs2, gl2);
                unsigned int m1, m2, m3, m4, m5, m6, neg_mask; float inv_n;
                decode_one_tile_masks(clo, chi, s_glo, s_ghi, s_binom, s_off, s_meta, m1, m2, m3, m4, m5, m6, neg_mask, inv_n);
                apply_masks_dot3x8_multi_bf16(m1, m2, m3, m4, m5, m6, neg_mask, gain * inv_n, h_u, 2304u, t * 8, seq_m, B_tok, acc0, acc1, acc2);
            }

            for (int m = 0; m < B_tok; ++m) {
                float v0 = warp_reduce_sum(acc0[m]);
                float v1 = warp_reduce_sum(acc1[m]);
                float v2 = warp_reduce_sum(acc2[m]);
                if (lane == 0) {
                    int t_id = (int)((in_p >> (m * 4)) & 0xFu);
                    float* dst = y_f32 + (size_t)t_id * 5120u;
                    dst[r0] += v0;
                    if (r0 + 1 < 5120) dst[r0 + 1] += v1;
                    if (r0 + 2 < 5120) dst[r0 + 2] += v2;
                }
            }
        }
    }
}

// =========================================================================
// Kernel 4: Fast Prefill / PPL Matrix Decoder: L24S [R3, K8] -> BF16 [M, K]
//   Grid: (R3, 1, 1), Block: (256, 1, 1) -> handles ANY K8 (288, 640, ...)
// =========================================================================
extern "C" __global__ void l24s_decode_matrix_bf16(
    const unsigned int*   __restrict__ in_lo,   // [R3, K8]
    const unsigned short* __restrict__ in_hi,   // [R3, K8]
    const unsigned int*   __restrict__ in_g6,   // [R3, K8 * 3 / 16]
    const unsigned short* __restrict__ in_gb,   // [2] fp16
    unsigned short*       __restrict__ out_bf16,// [M, K]
    int M, int R3, int K8
) {
    __shared__ unsigned short s_glo[64];
    __shared__ unsigned short s_ghi[64];
    __shared__ unsigned int s_binom[600];
    __shared__ unsigned long long s_off[L24S_M + 1];
    __shared__ L24SMetaCompact s_meta[L24S_M];

    load_l24s_smem_v2(s_glo, s_ghi, s_binom, s_off, s_meta);
    __syncthreads();

    const int rg = blockIdx.x;
    if (rg >= R3) return;

    const float g_lo   = f16_to_f32(in_gb[0]);
    const float g_step = f16_to_f32(in_gb[1]);
    const unsigned int* g_row = in_g6 + (size_t)rg * (size_t)((K8 * 3) >> 4);
    const int K  = K8 * 8;
    const int r0 = rg * 3;

    for (int t = threadIdx.x; t < K8; t += 256) {
        const size_t idx = (size_t)rg * (size_t)K8 + (size_t)t;
        const unsigned int clo = in_lo[idx];
        const unsigned short chi = in_hi[idx];
        const float gain = fmaf((float)unpack_gain6(g_row, t), g_step, g_lo);

        unsigned int m1, m2, m3, m4, m5, m6, neg_mask;
        float inv_n;
        decode_one_tile_masks(clo, chi, s_glo, s_ghi, s_binom, s_off, s_meta, m1, m2, m3, m4, m5, m6, neg_mask, inv_n);
        const float sc = gain * inv_n;
        const int c0 = t * 8;

        #pragma unroll
        for (int rr = 0; rr < 3; ++rr) {
            if (r0 + rr >= M) break;
            unsigned short* dst = out_bf16 + (size_t)(r0 + rr) * (size_t)K + (size_t)c0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int bit = rr * 8 + i;
                unsigned int bm = 1u << bit;
                int a = 1 + 2 * (int)(((m1 >> bit) & 1u) + ((m2 >> bit) & 1u) + ((m3 >> bit) & 1u)
                                    + ((m4 >> bit) & 1u) + ((m5 >> bit) & 1u) + ((m6 >> bit) & 1u));
                float w = (neg_mask & bm) ? -(float)a : (float)a;
                dst[i] = f32_to_bf16(w * sc);
            }
        }
    }
}
"""


class DSL24SCudaKernels:
    _by_dev: dict[int, "DSL24SCudaKernels"] = {}

    @classmethod
    def get(cls, device: torch.device) -> "DSL24SCudaKernels":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        inst = cls._by_dev.get(idx)
        if inst is None:
            inst = cls(torch.device(f"cuda:{idx}"))
            cls._by_dev[idx] = inst
        return inst

    def __init__(self, device: torch.device):
        self.device = device
        self.mod = CudaModule(_build_ds_l24s_cuda_source(), device=device, name="ds_l24s_moe_kernels.cu")
        self._launch = self.mod._cuda.cuLaunchKernel
        self.stream_ptr = ctypes.c_void_p(0)

        self.fn_gu_wl = self.mod.get_func("l24s_moe_gate_up_wl")
        self.fn_sw_wl = self.mod.get_func("moe_swiglu_clamp_w_fwht256_wl")
        self.fn_dn_wl = self.mod.get_func("l24s_moe_down_accum_wl")
        self.fn_dec_mat = self.mod.get_func("l24s_decode_matrix_bf16")

        u64, i32, f32 = ctypes.c_uint64, ctypes.c_int32, ctypes.c_float
        self._p_gu = _ArgPack((u64,) * 15)
        self._p_sw = _ArgPack((u64,) * 7 + (f32,))
        self._p_dn = _ArgPack((u64,) * 10)
        self._p_dec = _ArgPack((u64,) * 5 + (i32, i32, i32))

        # Static scratch buffers for GPU-driven L24S MoE (7.08 MB total; prefill _dec_w_buf is lazy!)
        self._gate_f32 = torch.empty((48, 8, 2304), dtype=torch.float32, device=device)
        self._up_f32 = torch.empty((48, 8, 2304), dtype=torch.float32, device=device)
        self._dec_w_buf: torch.Tensor | None = None

    def get_dec_w_buf(self, M: int, K: int) -> torch.Tensor:
        if M * K == 2304 * 5120:
            if self._dec_w_buf is None:
                self._dec_w_buf = torch.empty((2304 * 5120,), dtype=torch.bfloat16, device=self.device)
            return self._dec_w_buf.view(M, K)
        return torch.empty((M, K), dtype=torch.bfloat16, device=self.device)

    def set_stream(self, stream: torch.cuda.Stream):
        self.stream_ptr = ctypes.c_void_p(stream.cuda_stream)

    def decode_matrix_bf16(
        self, lo: torch.Tensor, hi: torch.Tensor, g6: torch.Tensor, gb: torch.Tensor, M: int
    ) -> torch.Tensor:
        R3, K8 = lo.shape
        K = K8 * 8
        out = self.get_dec_w_buf(M, K)
        p = self._p_dec
        v = p.vals
        v[0].value = lo.data_ptr()
        v[1].value = hi.data_ptr()
        v[2].value = g6.data_ptr()
        v[3].value = gb.data_ptr()
        v[4].value = out.data_ptr()
        v[5].value = M
        v[6].value = R3
        v[7].value = K8
        self._launch(self.fn_dec_mat, R3, 1, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out

    def moe_l24s_gpu_driven(
        self,
        cu_e8,  # DSE8CudaKernels instance (reuses exact moe_build_worklist & _wl_* / _moe_h_rot buffers!)
        x_rot: torch.Tensor,
        gate_ids: torch.Tensor,
        gate_weights: torch.Tensor,
        d_lo_w1: torch.Tensor, d_hi_w1: torch.Tensor, d_g6_w1: torch.Tensor, d_gb_w1: torch.Tensor,
        d_lo_w3: torch.Tensor, d_hi_w3: torch.Tensor, d_g6_w3: torch.Tensor, d_gb_w3: torch.Tensor,
        d_lo_w2: torch.Tensor, d_hi_w2: torch.Tensor, d_g6_w2: torch.Tensor, d_gb_w2: torch.Tensor,
        y_f32: torch.Tensor,
        S: int, topk: int, st_e: int, en_e: int, limit: float,
    ):
        # 1. Build GPU-side unique local expert worklist (1 launch, 32 threads)
        pw = cu_e8._p_moe_wl
        vw = pw.vals
        vw[0].value = gate_ids.data_ptr()
        vw[1].value = cu_e8._wl_n_uniq.data_ptr()
        vw[2].value = cu_e8._wl_loc_id.data_ptr()
        vw[3].value = cu_e8._wl_n_act.data_ptr()
        vw[4].value = cu_e8._wl_in_p.data_ptr()
        vw[5].value = cu_e8._wl_w_p.data_ptr()
        vw[6].value = S
        vw[7].value = topk
        vw[8].value = st_e
        vw[9].value = en_e
        cu_e8._launch(cu_e8.fn_moe_wl, 1, 1, 1, 32, 1, 1, 0, cu_e8.stream_ptr, pw.ptrs, None)

        # 2. Fused ILP=2 paired w1 + w3 L24S GEMV/GEMM (96x12 grid, 10.7 KB SMEM!)
        pg = self._p_gu
        vg = pg.vals
        vg[0].value = x_rot.data_ptr()
        vg[1].value = d_lo_w1.data_ptr()
        vg[2].value = d_hi_w1.data_ptr()
        vg[3].value = d_g6_w1.data_ptr()
        vg[4].value = d_gb_w1.data_ptr()
        vg[5].value = d_lo_w3.data_ptr()
        vg[6].value = d_hi_w3.data_ptr()
        vg[7].value = d_g6_w3.data_ptr()
        vg[8].value = d_gb_w3.data_ptr()
        vg[9].value = cu_e8._wl_n_uniq.data_ptr()
        vg[10].value = cu_e8._wl_loc_id.data_ptr()
        vg[11].value = cu_e8._wl_n_act.data_ptr()
        vg[12].value = cu_e8._wl_in_p.data_ptr()
        vg[13].value = self._gate_f32.data_ptr()
        vg[14].value = self._up_f32.data_ptr()
        self._launch(self.fn_gu_wl, 96, 12, 1, 256, 1, 1, 0, self.stream_ptr, pg.ptrs, None)

        # 3. SwiGLU + clamp + router weight + FWHT_256 (~15 us)
        ps = self._p_sw
        vs = ps.vals
        vs[0].value = self._gate_f32.data_ptr()
        vs[1].value = self._up_f32.data_ptr()
        vs[2].value = gate_weights.data_ptr()
        vs[3].value = cu_e8._wl_n_uniq.data_ptr()
        vs[4].value = cu_e8._wl_n_act.data_ptr()
        vs[5].value = cu_e8._wl_w_p.data_ptr()
        vs[6].value = cu_e8._moe_h_rot.data_ptr()
        vs[7].value = float(limit)
        self._launch(self.fn_sw_wl, 9, 48, 1, 256, 1, 1, 0, self.stream_ptr, ps.ptrs, None)

        # 4. Fused L24S w2 down_proj accumulator across all active local experts (0 atomics!)
        pd = self._p_dn
        vd = pd.vals
        vd[0].value = cu_e8._moe_h_rot.data_ptr()
        vd[1].value = d_lo_w2.data_ptr()
        vd[2].value = d_hi_w2.data_ptr()
        vd[3].value = d_g6_w2.data_ptr()
        vd[4].value = d_gb_w2.data_ptr()
        vd[5].value = cu_e8._wl_n_uniq.data_ptr()
        vd[6].value = cu_e8._wl_loc_id.data_ptr()
        vd[7].value = cu_e8._wl_n_act.data_ptr()
        vd[8].value = cu_e8._wl_in_p.data_ptr()
        vd[9].value = y_f32.data_ptr()
        self._launch(self.fn_dn_wl, 214, 1, 1, 256, 1, 1, 0, self.stream_ptr, pd.ptrs, None)


def bench_and_verify():
    import torch.nn.functional as F
    from ds_e8_codec import fwht_block_last_dim
    from ds_nvrtc import DSE8CudaKernels

    dev = torch.device("cuda:0")
    print("=== DeepSeek-V4.1 L24S GPU-Driven CUDA Kernel Parity & Speed Test ===", flush=True)
    codec = DSL24SGPUCodec.get(dev)
    lker = DSL24SCudaKernels.get(dev)
    eker = DSE8CudaKernels.get(dev)

    # Create 8 fake local experts (out of 48) with DeepSeek exact dimensions!
    torch.manual_seed(42)
    E = 8
    W1 = torch.randn((E, 2304, 5120), device=dev, dtype=torch.float32) * 0.02
    W3 = torch.randn((E, 2304, 5120), device=dev, dtype=torch.float32) * 0.02
    W2 = torch.randn((E, 5120, 2304), device=dev, dtype=torch.float32) * 0.02

    def pack_all(W):
        lo_l, hi_l, g6_l, gb_l, wh_l = [], [], [], [], []
        for e in range(E):
            q = codec.encode_matrix_3x8(W[e], n_radii=4, return_what=True)
            lo_l.append(q["codes_lo"])
            hi_l.append(q["codes_hi"])
            g6_l.append(q["gains_6b"])
            gb_l.append(q["g_bounds"])
            wh_l.append(q["W_hat"])
        lo = torch.stack(lo_l).contiguous()
        hi = torch.stack(hi_l).contiguous()
        g6 = torch.stack(g6_l).contiguous()
        gb = torch.stack(gb_l).contiguous()
        wh = torch.stack(wh_l).contiguous()
        def ptrs(t):
            return torch.from_numpy(np.asarray([t[i].data_ptr() for i in range(E)], dtype=np.uint64).view(np.int64)).to(dev)
        return lo, hi, g6, gb, wh, ptrs(lo), ptrs(hi), ptrs(g6), ptrs(gb)

    lo1, hi1, g61, gb1, W1_ref, d_lo1, d_hi1, d_g61, d_gb1 = pack_all(W1)
    lo3, hi3, g63, gb3, W3_ref, d_lo3, d_hi3, d_g63, d_gb3 = pack_all(W3)
    lo2, hi2, g62, gb2, W2_ref, d_lo2, d_hi2, d_g62, d_gb2 = pack_all(W2)

    # 1. Verify decode_matrix_bf16 (Prefill / PPL path)
    W1_dec = lker.decode_matrix_bf16(lo1[0], hi1[0], g61[0], gb1[0], M=2304)
    W2_dec = lker.decode_matrix_bf16(lo2[0], hi2[0], g62[0], gb2[0], M=5120)
    r1 = float(torch.linalg.norm(W1_dec.float() - W1_ref[0]) / torch.linalg.norm(W1_ref[0]))
    r2 = float(torch.linalg.norm(W2_dec.float() - W2_ref[0]) / torch.linalg.norm(W2_ref[0]))
    print(f"[PARITY] decode_matrix_bf16: w1={r1:.2e}, w2={r2:.2e} (bf16)", flush=True)
    assert r1 < 5e-3 and r2 < 5e-3

    # 2. Verify full S=6 GPU-driven MoE parity (mix of B_tok=1, B_tok=2, B_tok=3 experts!)
    S, topk = 6, 6
    x_rot = torch.randn((S, 5120), device=dev, dtype=torch.bfloat16)
    # Local experts are [0..7]; put some local (0..7) and some remote (8..383)
    gate_ids = torch.tensor([
        [0, 1, 50, 100, 200, 300],
        [0, 2, 60, 110, 210, 310],
        [1, 3, 70, 120, 220, 320],
        [0, 4, 80, 130, 230, 330],
        [5, 90, 140, 240, 340, 350],
        [6, 7, 150, 250, 360, 370],
    ], dtype=torch.int32, device=dev)
    gate_w = torch.rand((S, topk), dtype=torch.float32, device=dev) * 0.4 + 0.1
    limit = 10.0

    y_gpu = torch.zeros((S, 5120), dtype=torch.float32, device=dev)
    lker.moe_l24s_gpu_driven(
        eker, x_rot, gate_ids, gate_w,
        d_lo1, d_hi1, d_g61, d_gb1,
        d_lo3, d_hi3, d_g63, d_gb3,
        d_lo2, d_hi2, d_g62, d_gb2,
        y_gpu, S, topk, 0, E, limit,
    )

    y_ref = torch.zeros((S, 5120), dtype=torch.float32, device=dev)
    for t in range(S):
        for k in range(topk):
            eid = int(gate_ids[t, k].item())
            if eid < E:
                g = F.linear(x_rot[t : t + 1].float(), W1_ref[eid]).clamp(max=limit)
                u = F.linear(x_rot[t : t + 1].float(), W3_ref[eid]).clamp(-limit, limit)
                h = (F.silu(g) * u) * float(gate_w[t, k].item())
                h_rot = fwht_block_last_dim(h, 256).to(torch.bfloat16).float()
                y_ref[t] += F.linear(h_rot, W2_ref[eid])[0]

    rel_s6 = float(torch.linalg.norm(y_gpu - y_ref) / torch.linalg.norm(y_ref))
    print(f"[PARITY] moe_l24s_gpu_driven (S=6, B_tok=1/2/3 mix): rel_err = {rel_s6:.2e}", flush=True)
    assert rel_s6 < 2e-3, f"Parity failed: {rel_s6}"

    # 3. Benchmark S=6 (avg 4.5 local unique experts/GPU -> test 5 unique: 4x B_tok=1 + 1x B_tok=2!)
    gate_ids_b = torch.tensor([
        [0, 50, 100, 150, 200, 250],
        [1, 51, 101, 151, 201, 251],
        [2, 52, 102, 152, 202, 252],
        [3, 53, 103, 153, 203, 253],
        [4, 54, 104, 154, 204, 254],
        [0, 55, 105, 155, 205, 255],
    ], dtype=torch.int32, device=dev)

    # Also benchmark E8S 2-bit on the EXACT same workload for apples-to-apples comparison!
    c1_e8 = torch.randint(-32768, 32767, (E, 2304, 640), dtype=torch.int16, device=dev)
    sc_e8 = torch.ones((E, 2304, 80), dtype=torch.uint8, device=dev)
    c2_e8 = torch.randint(-32768, 32767, (E, 5120, 288), dtype=torch.int16, device=dev)
    s2_e8 = torch.ones((E, 5120, 36), dtype=torch.uint8, device=dev)
    sg_e8 = torch.ones((E,), dtype=torch.float32, device=dev)
    def ptrs(t):
        return torch.from_numpy(np.asarray([t[i].data_ptr() for i in range(E)], dtype=np.uint64).view(np.int64)).to(dev)
    dc1, dsc1, dc2, dsc2 = ptrs(c1_e8), ptrs(sc_e8), ptrs(c2_e8), ptrs(s2_e8)

    for _ in range(10):
        lker.moe_l24s_gpu_driven(eker, x_rot, gate_ids_b, gate_w, d_lo1, d_hi1, d_g61, d_gb1, d_lo3, d_hi3, d_g63, d_gb3, d_lo2, d_hi2, d_g62, d_gb2, y_gpu, S, topk, 0, E, limit)
        eker.moe_e8s_2bit_gpu_driven(x_rot, gate_ids_b, gate_w, dc1, dsc1, sg_e8, dc1, dsc1, sg_e8, dc2, dsc2, sg_e8, y_gpu, S, topk, 0, E, limit)
    torch.cuda.synchronize()

    n_it = 100
    t0 = time.perf_counter()
    for _ in range(n_it):
        lker.moe_l24s_gpu_driven(eker, x_rot, gate_ids_b, gate_w, d_lo1, d_hi1, d_g61, d_gb1, d_lo3, d_hi3, d_g63, d_gb3, d_lo2, d_hi2, d_g62, d_gb2, y_gpu, S, topk, 0, E, limit)
    torch.cuda.synchronize()
    dt_l24 = (time.perf_counter() - t0) * 1000.0 / n_it

    t1 = time.perf_counter()
    for _ in range(n_it):
        eker.moe_e8s_2bit_gpu_driven(x_rot, gate_ids_b, gate_w, dc1, dsc1, sg_e8, dc1, dsc1, sg_e8, dc2, dsc2, sg_e8, y_gpu, S, topk, 0, E, limit)
    torch.cuda.synchronize()
    dt_e8 = (time.perf_counter() - t1) * 1000.0 / n_it

    print(f"\n[SPEED sm_86 RTX A4000 — S=6 Verify, 5 unique local experts/GPU (177M wts)]", flush=True)
    print(f"  E8S  2.125-bit: {dt_e8:.3f} ms/layer -> 40 layers = {dt_e8*40:.1f} ms", flush=True)
    print(f"  L24S 2.250-bit: {dt_l24:.3f} ms/layer -> 40 layers = {dt_l24*40:.1f} ms ({dt_e8/dt_l24:.2f}x vs E8S!)", flush=True)


if __name__ == "__main__":
    bench_and_verify()
