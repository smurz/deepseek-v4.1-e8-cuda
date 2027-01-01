"""
Exact 48-Bit Algebraic Spherical Odd-Leech (L24S) Codec (2.250 bpp) for DeepSeek-V4.1-Flash-1214.

Ported from Qwen4 v2.0 Leech-24D architecture (`leech24_codec.py`) and optimized for Ampere sm_86
8x RTX A4000 streaming compression & multi-GPU inference:
  - Codebook: 173 odd Leech multisets (ALL 157 multisets of shells m=2..13 + top 16 of m=14)
              = 68,719,442,440 shapes (99.99995% of 2^36) x 4,096 Extended Binary Golay G_24
              = 281,474,836,234,240 exact Leech lattice points (2.000 bpp).
  - Gain:     6-bit per-24D radial gain (6 / 24 = 0.250 bpp, 16x6b packed into 3x int32)
              with per-expert FP16 [g_lo, g_step].
  - Tiling:   3 rows x 8 cols = 24D (EXACT alignment on DeepSeek w1/w3 [2304, 5120] -> [768, 640],
              0.02% pad on w2 [5120, 2304] -> [1707, 288]; 100% Block-8 LDLQ compatible!).
  - Encoder v2 optimization: 256-byte Linear Golay in SMEM (s_glo[64] ^ s_ghi[64]) + hoisted
              systematic byte-0 lookup (cw & 0xFF == tid across all 16 Golay steps) -> 0 global
              Golay reads during encoding!
"""

from __future__ import annotations

import ctypes
import math
import time
from functools import lru_cache

import numpy as np
import torch

from ds_nvrtc import CudaModule

L24S_VALS = (1, 3, 5, 7, 9, 11, 13)


# ---------------------------------------------------------------------------
# 1. Exact Extended Binary Golay Code G_24 & L24S 173-Multiset Table
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def build_golay24_u32() -> np.ndarray:
    """Exact [24, 12, 8] extended binary Golay code G_24 = [I_12 | B] packed as uint32[4096]."""
    nres = {0, 2, 6, 7, 8, 10}
    B = np.zeros((12, 12), dtype=np.int32)
    for i in range(11):
        for j in range(11):
            if (j - i) % 11 in nres:
                B[i, j] = 1
        B[i, 11] = 1
    B[11, :11] = 1
    B[11, 11] = 0
    G = np.concatenate([np.eye(12, dtype=np.int32), B], axis=1)
    msgs = (np.arange(4096, dtype=np.int32)[:, None] >> np.arange(12, dtype=np.int32)[None, :]) & 1
    cw = (msgs @ G) & 1
    w = cw.sum(axis=1)
    vals, cnts = np.unique(w, return_counts=True)
    assert dict(zip(vals.tolist(), cnts.tolist())) == {0: 1, 8: 759, 12: 2576, 16: 759, 24: 1}
    return np.sum(cw.astype(np.uint32) << np.arange(24, dtype=np.uint32)[None, :], axis=1, dtype=np.uint32)


def _multinomial(counts: list[int]) -> int:
    res = math.factorial(sum(counts))
    for c in counts:
        res //= math.factorial(c)
    return res


def _pack_ms_key(c3: int, c5: int, c7: int, c9: int, c11: int, c13: int) -> int:
    return c3 | (c5 << 5) | (c7 << 9) | (c9 << 12) | (c11 << 14) | (c13 << 16)


@lru_cache(maxsize=1)
def build_l24s_tables() -> dict[str, np.ndarray]:
    """Build exact deterministic tables for the 173-multiset 48-bit L24S codec (<= 2^36 shapes)."""
    vals = L24S_VALS
    raw = []

    def rec(idx: int, rem: int, cur_n2: int, cur_s8: int, cnts: list[int]):
        if idx == len(vals) - 1:
            v = vals[idx]
            n2 = cur_n2 + rem * v * v
            if n2 <= 224:
                sgn_v = -v if ((v >> 1) & 1) else v
                if ((cur_s8 + rem * sgn_v) & 7) == 4:
                    cf = cnts + [rem]
                    raw.append((n2, _multinomial(cf), cf))
            return
        v = vals[idx]
        sgn_v = -v if ((v >> 1) & 1) else v
        v_next = vals[idx + 1]
        for c in range(rem, -1, -1):
            n2_c = cur_n2 + c * v * v
            if n2_c + (rem - c) * v_next * v_next > 224:
                break
            rec(idx + 1, rem - c, n2_c, cur_s8 + c * sgn_v, cnts + [c])

    rec(0, 24, 0, 0, [])
    raw.sort(key=lambda x: (x[0], -x[1], x[2]))

    limit_36 = 1 << 36
    kept = []
    cum = 0
    for n2, np_cnt, cf in raw:
        if cum + np_cnt <= limit_36:
            kept.append((n2, np_cnt, cf, cum))
            cum += np_cnt

    M = len(kept)
    assert M == 173 and cum <= limit_36, f"Unexpected M={M}, cum={cum}"

    offsets = np.zeros(M + 1, dtype=np.uint64)
    inv_norm = np.zeros(M, dtype=np.float32)
    n2_arr = np.zeros(M, dtype=np.uint16)
    k_arr = np.zeros((M, 6), dtype=np.uint8)
    d1_arr = np.zeros(M, dtype=np.uint32)
    m1_arr = np.zeros(M, dtype=np.uint64)
    d_sub = np.zeros((M, 4), dtype=np.uint32)
    m_sub = np.zeros((M, 4), dtype=np.uint32)
    keys = np.zeros(M, dtype=np.uint32)

    for i, (n2, np_cnt, cf, off) in enumerate(kept):
        offsets[i] = off
        n2_arr[i] = n2
        inv_norm[i] = 1.0 / math.sqrt(float(n2))
        c1, c3, c5, c7, c9, c11, c13 = cf
        keys[i] = _pack_ms_key(c3, c5, c7, c9, c11, c13)

        k1 = 24 - c1
        k2 = k1 - c3
        k3 = k2 - c5
        k4 = k3 - c7
        k5 = k4 - c9
        k6 = c13
        assert k5 - c11 == k6
        k_arr[i] = [k1, k2, k3, k4, k5, k6]

        n1 = math.comb(24, k1)
        n2c = math.comb(k1, k2)
        n3c = math.comb(k2, k3)
        n4c = math.comb(k3, k4)
        n5c = math.comb(k4, k5)
        n6c = math.comb(k5, k6)
        assert n1 * n2c * n3c * n4c * n5c * n6c == np_cnt

        d5 = n6c
        d4 = n5c * d5
        d3 = n4c * d4
        d2 = n3c * d3
        d1 = n2c * d2
        assert d1 <= 4096

        d1_arr[i] = d1
        m1 = ((1 << 64) + d1 - 1) // d1 if d1 > 1 else 0
        m1_arr[i] = m1
        if d1 > 1:
            for test_x in (0, 1, d1 - 1, d1, np_cnt - 1):
                assert ((test_x * m1) >> 64) == test_x // d1

        for s_i, dv in enumerate((d2, d3, d4, d5)):
            d_sub[i, s_i] = dv
            mv = ((1 << 32) + dv - 1) // dv if dv > 1 else 0
            m_sub[i, s_i] = mv
            if dv > 1:
                for test_x in (0, 1, dv - 1, dv, d1 - 1):
                    assert ((test_x * mv) >> 32) == test_x // dv

    offsets[M] = cum

    order = np.argsort(keys)
    sorted_keys = keys[order].astype(np.uint32)
    sorted_ms_id = order.astype(np.int32)

    binom_unrank = np.zeros((25, 25), dtype=np.uint32)
    for n in range(25):
        binom_unrank[n, 0] = 0xFFFFFFFF
        for k in range(1, n + 1):
            binom_unrank[n, k] = math.comb(n, k)

    binom_rank = np.zeros((25, 25), dtype=np.uint32)
    for n in range(25):
        for k in range(n + 1):
            binom_rank[n, k] = math.comb(n, k)

    golay_u32 = build_golay24_u32()
    g_lo_tab = np.array([(int(golay_u32[i]) >> 12) & 0xFFF for i in range(64)], dtype=np.uint16)
    g_hi_tab = np.array([(int(golay_u32[i << 6]) >> 12) & 0xFFF for i in range(64)], dtype=np.uint16)
    for m in range(4096):
        par = int(g_lo_tab[m & 63]) ^ int(g_hi_tab[m >> 6])
        assert (m | (par << 12)) == int(golay_u32[m])

    return {
        "M": M,
        "total_shapes": cum,
        "offsets": offsets,
        "inv_norm": inv_norm,
        "n2": n2_arr,
        "k_arr": k_arr,
        "d1": d1_arr,
        "m1": m1_arr,
        "d_sub": d_sub,
        "m_sub": m_sub,
        "sorted_keys": sorted_keys,
        "sorted_ms_id": sorted_ms_id,
        "binom_unrank": binom_unrank,
        "binom_rank": binom_rank,
        "golay_u32": golay_u32,
        "g_lo_tab": g_lo_tab,
        "g_hi_tab": g_hi_tab,
    }


# ---------------------------------------------------------------------------
# 2. Fused NVRTC CUDA L24S Encoder (256B Linear Golay SMEM!) & Decoder
# ---------------------------------------------------------------------------

def _build_l24s_codec_cuda_source() -> str:
    tb = build_l24s_tables()
    M = tb["M"]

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
__constant__ unsigned int c_ms_d1[{M}] = {{ {arr_u32(tb['d1'])} }};
__constant__ unsigned long long c_ms_m1[{M}] = {{ {arr_u64(tb['m1'])} }};
__constant__ unsigned int c_ms_dsub[{M * 4}] = {{ {arr_u32(tb['d_sub'])} }};
__constant__ unsigned int c_ms_msub[{M * 4}] = {{ {arr_u32(tb['m_sub'])} }};
__constant__ unsigned int c_sorted_keys[{M}] = {{ {arr_u32(tb['sorted_keys'])} }};
__constant__ int c_sorted_ms_id[{M}] = {{ {', '.join(str(int(x)) for x in tb['sorted_ms_id'])} }};
__constant__ unsigned int c_binom_unrank[625] = {{ {arr_u32(tb['binom_unrank'])} }};
__constant__ unsigned int c_binom_rank[625] = {{ {arr_u32(tb['binom_rank'])} }};
"""
    return header + _L24S_CODEC_BODY


_L24S_CODEC_BODY = r"""
__device__ __forceinline__ unsigned int decode_golay_256b(
    unsigned int g_idx,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi
) {
    unsigned int par = (unsigned int)(s_glo[g_idx & 63u] ^ s_ghi[g_idx >> 6]);
    return g_idx | (par << 12);
}

__device__ __forceinline__ int lookup_ms_id(unsigned int key) {
    int lo = 0, hi = L24S_M - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        unsigned int km = c_sorted_keys[mid];
        if (km == key) return c_sorted_ms_id[mid];
        if (km < key) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

__device__ __forceinline__ unsigned long long encode_l24s_point_48b(
    const int* __restrict__ pt, int ms_id
) {
    unsigned int g_idx = 0u;
    int a[24];
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        int v = pt[i];
        int av = (v < 0) ? -v : v;
        a[i] = av;
        if (i < 12) {
            unsigned int bit = ((v < 0) ? 1u : 0u) ^ (((unsigned int)av >> 1) & 1u);
            g_idx |= (bit << i);
        }
    }

    unsigned int r1 = 0u;
    int p1[24];
    int n1 = 0;
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        if (a[i] >= 3) { p1[n1] = i; n1++; r1 += c_binom_rank[i * 25 + n1]; }
    }

    unsigned int r2 = 0u;
    int p2[16];
    int n2 = 0;
    for (int j = 0; j < n1; ++j) {
        if (a[p1[j]] >= 5) { p2[n2] = p1[j]; n2++; r2 += c_binom_rank[j * 25 + n2]; }
    }

    unsigned int r3 = 0u;
    int p3[8];
    int n3 = 0;
    for (int j = 0; j < n2; ++j) {
        if (a[p2[j]] >= 7) { p3[n3] = p2[j]; n3++; r3 += c_binom_rank[j * 25 + n3]; }
    }

    unsigned int r4 = 0u;
    int p4[4];
    int n4 = 0;
    for (int j = 0; j < n3; ++j) {
        if (a[p3[j]] >= 9) { p4[n4] = p3[j]; n4++; r4 += c_binom_rank[j * 25 + n4]; }
    }

    unsigned int r5 = 0u;
    int p5[2];
    int n5 = 0;
    for (int j = 0; j < n4; ++j) {
        if (a[p4[j]] >= 11) { p5[n5] = p4[j]; n5++; r5 += c_binom_rank[j * 25 + n5]; }
    }

    unsigned int r6 = 0u;
    int n6 = 0;
    for (int j = 0; j < n5; ++j) {
        if (a[p5[j]] >= 13) { n6++; r6 += c_binom_rank[j * 25 + n6]; }
    }

    unsigned int d2 = c_ms_dsub[ms_id * 4 + 0];
    unsigned int d3 = c_ms_dsub[ms_id * 4 + 1];
    unsigned int d4 = c_ms_dsub[ms_id * 4 + 2];
    unsigned int d5 = c_ms_dsub[ms_id * 4 + 3];
    unsigned int r_rest = r2 * d2 + r3 * d3 + r4 * d4 + r5 * d5 + r6;
    unsigned long long R = c_ms_off[ms_id] + (unsigned long long)r1 * (unsigned long long)c_ms_d1[ms_id] + (unsigned long long)r_rest;
    return (R << 12) | (unsigned long long)g_idx;
}

__device__ __forceinline__ float decode_l24s_48b_masks(
    unsigned int code_lo,
    unsigned short code_hi,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi,
    const unsigned int* __restrict__ s_binom,
    const unsigned long long* __restrict__ s_off,
    unsigned int& m1, unsigned int& m2, unsigned int& m3,
    unsigned int& m4, unsigned int& m5, unsigned int& m6,
    unsigned int& neg_mask
) {
    unsigned int g_idx = code_lo & 0xFFFu;
    unsigned long long R = ((unsigned long long)(code_lo >> 12)) | (((unsigned long long)code_hi) << 20);

    int lo = 0, hi = L24S_M - 1;
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int mid = (lo + hi + 1) >> 1;
        if (R >= s_off[mid]) lo = mid;
        else hi = mid - 1;
    }
    int ms = lo;
    unsigned long long rem = R - s_off[ms];

    unsigned int d1 = c_ms_d1[ms];
    unsigned int r1, r_rest;
    if (d1 == 1u) {
        r1 = (unsigned int)rem;
        r_rest = 0u;
    } else {
        unsigned long long q = __umul64hi(rem, c_ms_m1[ms]);
        r1 = (unsigned int)q;
        r_rest = (unsigned int)(rem - q * (unsigned long long)d1);
    }

    int k1 = (int)c_ms_k[ms * 8 + 0];
    int k2 = (int)c_ms_k[ms * 8 + 1];
    int k3 = (int)c_ms_k[ms * 8 + 2];
    int k4 = (int)c_ms_k[ms * 8 + 3];
    int k5 = (int)c_ms_k[ms * 8 + 4];
    int k6 = (int)c_ms_k[ms * 8 + 5];

    m1 = 0u;
    int rk = k1;
    #pragma unroll
    for (int i = 23; i >= 0; --i) {
        unsigned int c = s_binom[i * 25 + rk];
        unsigned int take = (r1 >= c) ? 1u : 0u;
        r1 -= take ? c : 0u;
        rk -= (int)take;
        m1 |= (take << i);
    }

    m2 = 0u; m3 = 0u; m4 = 0u; m5 = 0u; m6 = 0u;
    if (k2 > 0) {
        unsigned int d2 = c_ms_dsub[ms * 4 + 0];
        unsigned int r2 = (d2 == 1u) ? r_rest : __umulhi(r_rest, c_ms_msub[ms * 4 + 0]);
        unsigned int t2 = r_rest - r2 * d2;
        unsigned int tmp = m1;
        rk = k2;
        for (int j = k1 - 1; j >= 0; --j) {
            int idx = 31 - __clz(tmp);
            tmp ^= (1u << idx);
            unsigned int c = s_binom[j * 25 + rk];
            unsigned int take = (r2 >= c) ? 1u : 0u;
            r2 -= take ? c : 0u;
            rk -= (int)take;
            m2 |= (take << idx);
        }
        if (k3 > 0) {
            unsigned int d3 = c_ms_dsub[ms * 4 + 1];
            unsigned int r3 = (d3 == 1u) ? t2 : __umulhi(t2, c_ms_msub[ms * 4 + 1]);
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
            if (k4 > 0) {
                unsigned int d4 = c_ms_dsub[ms * 4 + 2];
                unsigned int r4 = (d4 == 1u) ? t3 : __umulhi(t3, c_ms_msub[ms * 4 + 2]);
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
                if (k5 > 0) {
                    unsigned int d5 = c_ms_dsub[ms * 4 + 3];
                    unsigned int r5 = (d5 == 1u) ? t4 : __umulhi(t4, c_ms_msub[ms * 4 + 3]);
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
                    if (k6 > 0) {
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
                }
            }
        }
    }

    neg_mask = decode_golay_256b(g_idx, s_glo, s_ghi) ^ m1 ^ m2 ^ m3 ^ m4 ^ m5 ^ m6;
    return c_ms_inv_norm[ms];
}

// =========================================================================
// Fast 0-Global-Read Linear-Golay SMEM Byte-LUT Odd-Leech ML Decoder!
// Exploits systematic G_24 = [I_12 | B]:
//   - Byte 0 of codeword cid = tid + step*256 is ALWAYS tid (hoisted!)
//   - Low 6 bits of cid = tid & 63 (s_glo[tid & 63] hoisted!)
// =========================================================================
__device__ __forceinline__ void decode_leech_odd_block_fast(
    const float* __restrict__ s_y,
    const unsigned short* __restrict__ s_glo,
    const unsigned short* __restrict__ s_ghi,
    float* __restrict__ s_e0, float* __restrict__ s_e1,
    float* __restrict__ s_p0, float* __restrict__ s_p1,
    float* __restrict__ s_q0, float* __restrict__ s_q1,
    float* __restrict__ s_q0a, float* __restrict__ s_q1a,
    unsigned char* __restrict__ s_par0, unsigned char* __restrict__ s_par1,
    float* __restrict__ s_d, float* __restrict__ s_p, unsigned char* __restrict__ s_par,
    float* __restrict__ s_wd, int* __restrict__ s_wc,
    int* __restrict__ s_best_pt
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    if (tid < 24) {
        float y = s_y[tid];
        float u0 = rintf((y - 1.0f) * 0.25f);
        float q0 = 4.0f * u0 + 1.0f;
        float r0 = y - q0;
        float e0 = r0 * r0;
        float q0a = q0 + ((r0 >= 0.0f) ? 4.0f : -4.0f);
        float d0a = y - q0a;
        s_e0[tid] = e0;
        s_p0[tid] = fmaxf(0.0f, d0a * d0a - e0);
        s_q0[tid] = q0;
        s_q0a[tid] = q0a;
        s_par0[tid] = (unsigned char)(((int)u0) & 1);

        float u1 = rintf((y - 3.0f) * 0.25f);
        float q1 = 4.0f * u1 + 3.0f;
        float r1 = y - q1;
        float e1 = r1 * r1;
        float q1a = q1 + ((r1 >= 0.0f) ? 4.0f : -4.0f);
        float d1a = y - q1a;
        s_e1[tid] = e1;
        s_p1[tid] = fmaxf(0.0f, d1a * d1a - e1);
        s_q1[tid] = q1;
        s_q1a[tid] = q1a;
        s_par1[tid] = (unsigned char)(((int)u1) & 1);
    }
    __syncthreads();

    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float dsum = 0.0f, pmin = 1e30f;
        unsigned int par = 0u;
        const int base = k * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int idx = base + j;
            const unsigned int bit = ((unsigned int)tid >> j) & 1u;
            dsum += bit ? s_e1[idx] : s_e0[idx];
            pmin = fminf(pmin, bit ? s_p1[idx] : s_p0[idx]);
            par ^= bit ? (unsigned int)s_par1[idx] : (unsigned int)s_par0[idx];
        }
        s_d[k * 256 + tid] = dsum;
        s_p[k * 256 + tid] = pmin;
        s_par[k * 256 + tid] = (unsigned char)par;
    }
    __syncthreads();

    // Byte 0 is ALWAYS tid, low 6 bits of cid are ALWAYS tid & 63!
    const float d0_base = s_d[tid];
    const float p0_base = s_p[tid];
    const unsigned int par0_base = (unsigned int)s_par[tid];
    const unsigned int par_lo = (unsigned int)s_glo[tid & 63];
    const unsigned int hi_base = (unsigned int)(tid >> 6);

    float my_d = 1e30f;
    int my_c = 0;
    #pragma unroll
    for (int step = 0; step < 16; ++step) {
        const unsigned int par_cw = par_lo ^ (unsigned int)s_ghi[hi_base + (step << 2)];
        const unsigned int b1 = (unsigned int)step | ((par_cw & 0xFu) << 4);
        const unsigned int b2 = (par_cw >> 4) & 0xFFu;
        float d = d0_base + s_d[256u + b1] + s_d[512u + b2];
        unsigned int par = par0_base ^ (unsigned int)s_par[256u + b1] ^ (unsigned int)s_par[512u + b2];
        if (par != 1u) {
            d += fminf(p0_base, fminf(s_p[256u + b1], s_p[512u + b2]));
        }
        if (d < my_d) { my_d = d; my_c = tid + (step << 8); }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float od = __shfl_down_sync(0xFFFFFFFFu, my_d, off);
        int oc = __shfl_down_sync(0xFFFFFFFFu, my_c, off);
        if (od < my_d || (od == my_d && oc < my_c)) { my_d = od; my_c = oc; }
    }
    if (lane == 0) { s_wd[warp] = my_d; s_wc[warp] = my_c; }
    __syncthreads();

    if (warp == 0) {
        float wd = (lane < 8) ? s_wd[lane] : 1e30f;
        int wc = (lane < 8) ? s_wc[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float od = __shfl_down_sync(0xFFFFFFFFu, wd, off);
            int oc = __shfl_down_sync(0xFFFFFFFFu, wc, off);
            if (od < wd || (od == wd && oc < wc)) { wd = od; wc = oc; }
        }
        int win_c = __shfl_sync(0xFFFFFFFFu, wc, 0);
        unsigned int cw = decode_golay_256b((unsigned int)win_c, s_glo, s_ghi);
        unsigned int bit = (lane < 24) ? ((cw >> lane) & 1u) : 0u;
        float val = (lane < 24) ? (bit ? s_q1[lane] : s_q0[lane]) : 0.0f;
        float alt = (lane < 24) ? (bit ? s_q1a[lane] : s_q0a[lane]) : 0.0f;
        float pv  = (lane < 24) ? (bit ? s_p1[lane] : s_p0[lane]) : 1e30f;
        unsigned int pbit = (lane < 24) ? (bit ? (unsigned int)s_par1[lane] : (unsigned int)s_par0[lane]) : 0u;
        unsigned int tot_par = __popc(__ballot_sync(0xFFFFFFFFu, (lane < 24) && (pbit != 0u))) & 1u;
        if (tot_par != 1u) {
            float mp = pv; int mj = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float op = __shfl_down_sync(0xFFFFFFFFu, mp, off);
                int oj = __shfl_down_sync(0xFFFFFFFFu, mj, off);
                if (op < mp || (op == mp && oj < mj)) { mp = op; mj = oj; }
            }
            int flip_j = __shfl_sync(0xFFFFFFFFu, mj, 0);
            if (lane == flip_j) val = alt;
        }
        if (lane < 24) s_best_pt[lane] = (int)rintf(val);
    }
    __syncthreads();
}

extern "C" __global__ void l24s_encode_kernel(
    const float* __restrict__ in_x,      // [N, 24]
    const float* __restrict__ radii,     // [n_radii]
    unsigned int* __restrict__ out_lo,   // [N]
    unsigned short* __restrict__ out_hi, // [N]
    float* __restrict__ out_p_unit,      // [N, 24] (nullable!)
    float* __restrict__ out_g,           // [N]
    int n_radii,
    int N
) {
    int v = blockIdx.x;
    if (v >= N) return;

    __shared__ unsigned short s_glo[64], s_ghi[64];
    __shared__ float s_x[24], s_u[24], s_y[24], s_best_cos[1];
    __shared__ int s_best_pt[24], s_win_pt[24], s_win_ms[1];
    __shared__ float s_e0[24], s_e1[24], s_p0[24], s_p1[24];
    __shared__ float s_q0[24], s_q1[24], s_q0a[24], s_q1a[24];
    __shared__ unsigned char s_par0[24], s_par1[24];
    __shared__ float s_d[768], s_p[768];
    __shared__ unsigned char s_par[768];
    __shared__ float s_wd[8];
    __shared__ int s_wc[8];

    const int tid = threadIdx.x;
    if (tid < 64) {
        s_glo[tid] = c_glo[tid];
        s_ghi[tid] = c_ghi[tid];
    }
    if (tid < 24) {
        s_x[tid] = in_x[(size_t)v * 24u + tid];
        s_win_pt[tid] = (tid == 0) ? -3 : 1;
    }
    if (tid == 0) {
        s_best_cos[0] = -2.0f;
        s_win_ms[0] = 0;
    }
    __syncthreads();

    if (tid < 32) {
        float xv = (tid < 24) ? s_x[tid] : 0.0f;
        float sq = xv * xv;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        float inv_n = rsqrtf(fmaxf(sq, 1e-24f));
        if (tid < 24) s_u[tid] = xv * inv_n;
    }
    __syncthreads();

    for (int ri = 0; ri < n_radii; ++ri) {
        float rad = radii[ri];
        if (tid < 24) s_y[tid] = s_u[tid] * rad;
        __syncthreads();

        decode_leech_odd_block_fast(
            s_y, s_glo, s_ghi, s_e0, s_e1, s_p0, s_p1, s_q0, s_q1, s_q0a, s_q1a,
            s_par0, s_par1, s_d, s_p, s_par, s_wd, s_wc, s_best_pt
        );

        if (tid < 32) {
            int pv = (tid < 24) ? s_best_pt[tid] : 0;
            int av = (pv < 0) ? -pv : pv;
            float uv = (tid < 24) ? s_u[tid] : 0.0f;
            float dp = uv * (float)pv;
            int n2_i = pv * pv;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                dp += __shfl_xor_sync(0xFFFFFFFFu, dp, off);
                n2_i += __shfl_xor_sync(0xFFFFFFFFu, n2_i, off);
            }
            unsigned int bad_abs = __ballot_sync(0xFFFFFFFFu, (tid < 24) && (av > 13));
            if (bad_abs == 0u && n2_i > 0 && n2_i <= 224) {
                unsigned int c3  = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 3)));
                unsigned int c5  = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 5)));
                unsigned int c7  = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 7)));
                unsigned int c9  = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 9)));
                unsigned int c11 = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 11)));
                unsigned int c13 = __popc(__ballot_sync(0xFFFFFFFFu, (tid < 24) && (av == 13)));
                unsigned int key = c3 | (c5 << 5) | (c7 << 9) | (c9 << 12) | (c11 << 14) | (c13 << 16);
                int ms_id = (tid == 0) ? lookup_ms_id(key) : 0;
                ms_id = __shfl_sync(0xFFFFFFFFu, ms_id, 0);
                if (ms_id >= 0) {
                    float cos_v = dp * c_ms_inv_norm[ms_id];
                    if (cos_v > s_best_cos[0]) {
                        if (tid < 24) s_win_pt[tid] = pv;
                        if (tid == 0) {
                            s_best_cos[0] = cos_v;
                            s_win_ms[0] = ms_id;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        unsigned long long code48 = encode_l24s_point_48b(s_win_pt, s_win_ms[0]);
        out_lo[v] = (unsigned int)(code48 & 0xFFFFFFFFULL);
        out_hi[v] = (unsigned short)((code48 >> 32) & 0xFFFFULL);
    }
    if (tid < 32) {
        float inv_n = c_ms_inv_norm[s_win_ms[0]];
        float wp = (tid < 24) ? ((float)s_win_pt[tid] * inv_n) : 0.0f;
        float xv = (tid < 24) ? s_x[tid] : 0.0f;
        float g = xv * wp;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) g += __shfl_xor_sync(0xFFFFFFFFu, g, off);
        if (out_p_unit != nullptr && tid < 24) out_p_unit[(size_t)v * 24u + tid] = wp;
        if (tid == 0) out_g[v] = g;
    }
}

extern "C" __global__ void l24s_decode_kernel(
    const unsigned int* __restrict__ in_lo,
    const unsigned short* __restrict__ in_hi,
    float* __restrict__ out_p_unit,
    int N
) {
    __shared__ unsigned short s_glo[64], s_ghi[64];
    __shared__ unsigned int s_binom[625];
    __shared__ unsigned long long s_off[L24S_M + 1];
    if (threadIdx.x < 64) { s_glo[threadIdx.x] = c_glo[threadIdx.x]; s_ghi[threadIdx.x] = c_ghi[threadIdx.x]; }
    for (int i = threadIdx.x; i < 625; i += blockDim.x) s_binom[i] = c_binom_unrank[i];
    for (int i = threadIdx.x; i <= L24S_M; i += blockDim.x) s_off[i] = c_ms_off[i];
    __syncthreads();

    int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= N) return;

    unsigned int m1, m2, m3, m4, m5, m6, neg_mask;
    float inv_n = decode_l24s_48b_masks(in_lo[v], in_hi[v], s_glo, s_ghi, s_binom, s_off, m1, m2, m3, m4, m5, m6, neg_mask);
    float* dst = out_p_unit + (size_t)v * 24u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        int a = 1 + 2 * (int)(((m1 >> i) & 1u) + ((m2 >> i) & 1u) + ((m3 >> i) & 1u)
                            + ((m4 >> i) & 1u) + ((m5 >> i) & 1u) + ((m6 >> i) & 1u));
        float w = ((neg_mask >> i) & 1u) ? -(float)a : (float)a;
        dst[i] = w * inv_n;
    }
}
"""


# ---------------------------------------------------------------------------
# 3. 6-Bit Gain Packing / Unpacking (16 x 6 bits = 96 bits = 3 x int32)
# ---------------------------------------------------------------------------

def pack_6bit_gains(g_idx: torch.Tensor) -> torch.Tensor:
    orig = g_idx.shape
    G = orig[-1]
    assert G % 16 == 0, f"Gain last dim must be multiple of 16, got {G}"
    x = g_idx.to(torch.int64).reshape(-1, G // 16, 16) & 63
    w0 = (
        x[..., 0]
        | (x[..., 1] << 6)
        | (x[..., 2] << 12)
        | (x[..., 3] << 18)
        | (x[..., 4] << 24)
        | ((x[..., 5] & 3) << 30)
    )
    w1 = (
        (x[..., 5] >> 2)
        | (x[..., 6] << 4)
        | (x[..., 7] << 10)
        | (x[..., 8] << 16)
        | (x[..., 9] << 22)
        | ((x[..., 10] & 15) << 28)
    )
    w2 = (
        (x[..., 10] >> 4)
        | (x[..., 11] << 2)
        | (x[..., 12] << 8)
        | (x[..., 13] << 14)
        | (x[..., 14] << 20)
        | (x[..., 15] << 26)
    )
    packed = torch.stack([w0, w1, w2], dim=-1).to(torch.uint32).view(torch.int32)
    return packed.reshape(*orig[:-1], (G // 16) * 3)


def unpack_6bit_gains(packed: torch.Tensor) -> torch.Tensor:
    orig = packed.shape
    n3 = orig[-1]
    assert n3 % 3 == 0
    w = packed.view(torch.uint32).to(torch.int64).reshape(-1, n3 // 3, 3)
    w0, w1, w2 = w[..., 0], w[..., 1], w[..., 2]
    vals = [
        w0 & 63,
        (w0 >> 6) & 63,
        (w0 >> 12) & 63,
        (w0 >> 18) & 63,
        (w0 >> 24) & 63,
        ((w0 >> 30) & 3) | ((w1 & 15) << 2),
        (w1 >> 4) & 63,
        (w1 >> 10) & 63,
        (w1 >> 16) & 63,
        (w1 >> 22) & 63,
        ((w1 >> 28) & 15) | ((w2 & 3) << 4),
        (w2 >> 2) & 63,
        (w2 >> 8) & 63,
        (w2 >> 14) & 63,
        (w2 >> 20) & 63,
        (w2 >> 26) & 63,
    ]
    return torch.stack(vals, dim=-1).to(torch.int32).reshape(*orig[:-1], (n3 // 3) * 16)


# ---------------------------------------------------------------------------
# 4. Multi-GPU High-Level L24S Codec Class
# ---------------------------------------------------------------------------

class DSL24SGPUCodec:
    _by_dev: dict[int, "DSL24SGPUCodec"] = {}

    @classmethod
    def get(cls, device: torch.device | str = "cuda") -> "DSL24SGPUCodec":
        dev = torch.device(device)
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        inst = cls._by_dev.get(idx)
        if inst is None:
            inst = cls(torch.device(f"cuda:{idx}"))
            cls._by_dev[idx] = inst
        return inst

    def __init__(self, device: torch.device):
        self.device = device
        self.tables = build_l24s_tables()
        self.mod = CudaModule(_build_l24s_codec_cuda_source(), device=device, name="ds_l24s_codec.cu")
        self._launch = self.mod._cuda.cuLaunchKernel
        self.fn_enc = self.mod.get_func("l24s_encode_kernel")
        self.fn_dec = self.mod.get_func("l24s_decode_kernel")
        self._radii_cache: dict[tuple[int, float, float], torch.Tensor] = {}

    def _get_radii(self, n_radii: int = 6, lo_frac: float = 0.72, hi_frac: float = 1.04) -> torch.Tensor:
        key = (n_radii, lo_frac, hi_frac)
        t = self._radii_cache.get(key)
        if t is None:
            r_hi = math.sqrt(224.0) * hi_frac
            r_lo = math.sqrt(224.0) * lo_frac
            if n_radii <= 1:
                arr = np.array([math.sqrt(224.0) * 0.94], dtype=np.float32)
            else:
                arr = np.linspace(r_lo, r_hi, n_radii, dtype=np.float32)
            t = torch.from_numpy(arr).to(self.device).contiguous()
            self._radii_cache[key] = t
        return t

    def _launch_enc(self, x_ptr: int, radii_ptr: int, lo_ptr: int, hi_ptr: int, p_ptr: int, g_ptr: int, n_radii: int, cnt: int):
        vals = [
            ctypes.c_uint64(x_ptr),
            ctypes.c_uint64(radii_ptr),
            ctypes.c_uint64(lo_ptr),
            ctypes.c_uint64(hi_ptr),
            ctypes.c_uint64(p_ptr),
            ctypes.c_uint64(g_ptr),
            ctypes.c_int32(n_radii),
            ctypes.c_int32(cnt),
        ]
        ptrs = (ctypes.c_void_p * 8)(*(ctypes.addressof(v) for v in vals))
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._launch(self.fn_enc, cnt, 1, 1, 256, 1, 1, 0, stream, ptrs, None)
        if rc != 0:
            raise RuntimeError(f"l24s_encode_kernel launch failed: {rc}")

    @torch.no_grad()
    def encode_vectors(
        self,
        X: torch.Tensor,
        n_radii: int = 6,
        g_bounds: tuple[float, float] | None = None,
        return_xhat: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[float, float]]:
        x_c = X.to(device=self.device, dtype=torch.float32).contiguous()
        N = x_c.numel() // 24
        out_lo = torch.empty((N,), dtype=torch.int32, device=self.device)
        out_hi = torch.empty((N,), dtype=torch.int16, device=self.device)
        p_unit = torch.empty_like(x_c) if return_xhat else None
        g = torch.empty((N,), dtype=torch.float32, device=self.device)
        radii = self._get_radii(n_radii=n_radii)

        chunk = 1_048_576
        for st in range(0, N, chunk):
            en = min(st + chunk, N)
            cnt = en - st
            self._launch_enc(
                x_c.data_ptr() + st * 24 * 4,
                radii.data_ptr(),
                out_lo.data_ptr() + st * 4,
                out_hi.data_ptr() + st * 2,
                (p_unit.data_ptr() + st * 24 * 4) if p_unit is not None else 0,
                g.data_ptr() + st * 4,
                n_radii,
                cnt,
            )

        if g_bounds is None:
            gs = g[:: max(1, N // 262144)]
            g_lo = float(torch.quantile(gs, 0.001).to(torch.float16).item())
            g_hi = float(torch.quantile(gs, 0.999).item())
            g_step = float(torch.tensor(max((g_hi - g_lo) / 63.0, 1e-6), dtype=torch.float16).item())
        else:
            g_lo, g_step = g_bounds

        g_idx = torch.clamp(torch.round((g - g_lo) / g_step), 0.0, 63.0).to(torch.int32)
        x_hat = None
        if p_unit is not None:
            gq = g_lo + g_idx.to(torch.float32) * g_step
            x_hat = p_unit * gq.view(*x_c.shape[:-1], 1)
        return out_lo, out_hi, g_idx, x_hat, (g_lo, g_step)

    @torch.no_grad()
    def encode_matrix_3x8(
        self,
        W_rot: torch.Tensor,
        n_radii: int = 6,
        return_what: bool = True,
    ) -> dict[str, torch.Tensor]:
        """
        Encode FWHT-rotated matrix W_rot [M, K] -> 3x8 tiled L24S (2.250 bpp):
          codes_lo: [R3, K8] int32
          codes_hi: [R3, K8] int16
          gains_6b: [R3, (K8 * 3) // 16] int32
          g_bounds: [2] float16
          W_hat:    [M, K] float32 (optional)
        """
        M, K = W_rot.shape
        assert K % 128 == 0, f"K must be divisible by 128 (K8 divisible by 16), got {K}"
        M_pad = ((M + 2) // 3) * 3
        R3 = M_pad // 3
        K8 = K // 8
        if M_pad > M:
            Wp = torch.zeros((M_pad, K), dtype=torch.float32, device=self.device)
            Wp[:M] = W_rot
        else:
            Wp = W_rot.to(device=self.device, dtype=torch.float32)
        V = Wp.view(R3, 3, K8, 8).permute(0, 2, 1, 3).reshape(-1, 24).contiguous()
        lo, hi, g_idx, x_hat, (gl, gs) = self.encode_vectors(V, n_radii=n_radii, return_xhat=return_what)
        g6 = pack_6bit_gains(g_idx.view(R3, K8))
        gb = torch.tensor([gl, gs], dtype=torch.float16, device=self.device)
        out = {
            "codes_lo": lo.view(R3, K8),
            "codes_hi": hi.view(R3, K8),
            "gains_6b": g6,
            "g_bounds": gb,
        }
        if x_hat is not None:
            out["W_hat"] = x_hat.view(R3, K8, 3, 8).permute(0, 2, 1, 3).reshape(M_pad, K)[:M]
        return out

    @torch.no_grad()
    def decode_unit_vectors(self, codes_lo: torch.Tensor, codes_hi: torch.Tensor) -> torch.Tensor:
        orig = codes_lo.shape
        lo_c = codes_lo.to(device=self.device, dtype=torch.int32).contiguous()
        hi_c = codes_hi.to(device=self.device, dtype=torch.int16).contiguous()
        N = lo_c.numel()
        out = torch.empty((N, 24), dtype=torch.float32, device=self.device)
        vals = [
            ctypes.c_uint64(lo_c.data_ptr()),
            ctypes.c_uint64(hi_c.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int32(N),
        ]
        ptrs = (ctypes.c_void_p * 4)(*(ctypes.addressof(v) for v in vals))
        stream = ctypes.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        rc = self._launch(self.fn_dec, (N + 255) >> 8, 1, 1, 256, 1, 1, 0, stream, ptrs, None)
        if rc != 0:
            raise RuntimeError(f"l24s_decode_kernel launch failed: {rc}")
        return out.reshape(*orig, 24)


if __name__ == "__main__":
    codec = DSL24SGPUCodec.get("cuda:0")
    tb = codec.tables
    print(f"[OK] Built L24S table: {tb['M']} multisets, {tb['total_shapes']:,d} shapes ({tb['total_shapes']/(1<<36)*100:.5f}% of 2^36)", flush=True)
    torch.manual_seed(2026)
    N = 262_144
    X = torch.randn((N, 24), device="cuda:0", dtype=torch.float32)
    X[:1024, 0] *= 8.0
    X[1024:2048, :3] *= 5.0
    # Warmup
    _ = codec.encode_vectors(X[:4096], n_radii=4)
    torch.cuda.synchronize()
    for nr in (2, 3, 4, 6):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lo, hi, gi, xh, (gl, gs) = codec.encode_vectors(X, n_radii=nr)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        pd = codec.decode_unit_vectors(lo, hi)
        xd = pd * (gl + unpack_6bit_gains(pack_6bit_gains(gi)).float() * gs).unsqueeze(1)
        rt_err = float((xh - xd).abs().max().item())
        rel = float(torch.linalg.norm(X - xd) / torch.linalg.norm(X))
        print(f"  n_radii={nr}: {N/dt/1e6:5.2f} M vec24/s ({N*24/dt/1e6:6.1f} M wts/s) | rel_err={rel:.5f} | rt_err={rt_err:.2e}", flush=True)
        assert rt_err < 1e-5
