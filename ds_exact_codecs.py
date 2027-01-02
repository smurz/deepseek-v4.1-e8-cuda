r"""
Exact Golay-Exhaustive Odd-Leech ($\Lambda_{24}$) GPU Codecs for DeepSeek-V4.1-Flash-1214:
  - DSExactL24A38: Exhaustive Batcher 24-sort search across all 4,096 Extended Binary Golay G_24
                   codewords x all 22 odd-Leech multisets (m <= 7) + batched 32-bit decoder.
  - DSExactL24S48: Exhaustive Batcher 24-sort search across all 4,096 G_24 codewords x all 173
                   odd-Leech multisets (m <= 14) with 64-bit warp-ballot combinadic ranking.
"""
from __future__ import annotations

import ctypes
import numpy as np
import torch

from ds_leech24_codec import build_l24s_tables, DSL24SGPUCodec
from ds_leech24_1p5_codec import build_l24a38_tables, DSL24A38GPUCodec
from ds_nvrtc import CudaModule


def _batcher_sort_24_cuda() -> str:
    pairs = []

    def _merge(i, n, k):
        if k * 2 < n:
            _merge(i, n, k * 2)
            _merge(i + k, n, k * 2)
            for j in range(i + k, i + n - k, k * 2):
                pairs.append((j, j + k))
        else:
            pairs.append((i, i + k))

    def _sort(i, n):
        if n > 1:
            _sort(i, n // 2)
            _sort(i + n // 2, n // 2)
            _merge(i, n, 1)

    _sort(0, 32)
    return "\n        ".join(f"swap2_f(y[{a}], y[{b}]);" for a, b in pairs if b < 24)


def _build_l24a38_exact_src() -> str:
    tb = build_l24a38_tables()
    M = int(tb["M"])
    u32 = lambda a: ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())
    u16 = lambda a: ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())
    u8 = lambda a: ", ".join(str(int(x)) for x in np.asarray(a).ravel())
    f32 = lambda a: ", ".join(f"{float(x):.8f}f" for x in np.asarray(a).ravel())
    score_lines = []
    for i in range(M):
        k1, k2, k3, k4 = map(int, tb["k_arr"][i])
        n9, n7, n5, n3 = k4, k3 - k4, k2 - k3, k1 - k2
        expr = f"(base + 4.0f * (low[{n3+n7}] + low[{n7}] + high[{n5+n9}] + high[{n9}])) * c_ms_inv_norm[{i}]"
        if i < int(tb["M_small"]):
            score_lines.append(f"{{ float sc = {expr}; if (sc > best_s) {{ best_s = sc; key_s = ({i} << 12) | g; }} }}")
        else:
            score_lines.append(f"{{ float sc = {expr}; if (sc > best_l) {{ best_l = sc; key_l = ({i} << 12) | g; }} }}")
    hdr = f"""
#define L24A_M {M}
#define L24A_OFF1 {int(tb['bin_off'][1])}u
#define L24A_OFF2 {int(tb['bin_off'][2])}u
#define L24A_OFF3 {int(tb['bin_off'][3])}u
__constant__ unsigned short c_glo[64] = {{ {u16(tb['g_lo_tab'])} }};
__constant__ unsigned short c_ghi[64] = {{ {u16(tb['g_hi_tab'])} }};
__constant__ unsigned int c_ms_off[{M+1}] = {{ {u32(tb['offsets'])} }};
__constant__ unsigned int c_bin_off[4] = {{ {u32(tb['bin_off'][:4])} }};
__constant__ float c_ms_inv_norm[{M}] = {{ {f32(tb['inv_norm'])} }};
__constant__ unsigned char c_ms_k[{M*4}] = {{ {u8(tb['k_arr'])} }};
__constant__ unsigned int c_ms_d1[{M}] = {{ {u32(tb['d1'])} }};
__constant__ unsigned int c_ms_m1[{M}] = {{ {u32(tb['m1'])} }};
__constant__ unsigned int c_ms_dsub[{M*3}] = {{ {u32(tb['d_sub'])} }};
__constant__ unsigned int c_ms_msub[{M*3}] = {{ {u32(tb['m_sub'])} }};
__constant__ unsigned int c_binom_unrank[625] = {{ {u32(tb['binom_unrank'])} }};
__constant__ unsigned int c_binom_rank[625] = {{ {u32(tb['binom_rank'])} }};
"""
    body = r"""
__device__ __forceinline__ unsigned int decode_golay_256b(unsigned int g_idx, const unsigned short* s_glo, const unsigned short* s_ghi) {
    return g_idx | ((unsigned int)(s_glo[g_idx & 63u] ^ s_ghi[g_idx >> 6]) << 12);
}
__device__ __forceinline__ void swap2_f(float& a, float& b) { float lo = fminf(a, b), hi = fmaxf(a, b); a = lo; b = hi; }
__device__ __forceinline__ void warp_reduce_max_fk(float& v, int& k) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float nv = __shfl_down_sync(0xFFFFFFFFu, v, off);
        int nk = __shfl_down_sync(0xFFFFFFFFu, k, off);
        if (nv > v) { v = nv; k = nk; }
    }
}
extern "C" __global__ void l24a38_encode_dual_exact_kernel(
    const float* __restrict__ in_x,
    unsigned int* __restrict__ out_gs, unsigned int* __restrict__ out_rs, float* __restrict__ out_dots,
    unsigned int* __restrict__ out_gl, unsigned int* __restrict__ out_rl, float* __restrict__ out_dotl,
    int N
) {
    int v = blockIdx.x; if (v >= N) return;
    __shared__ unsigned short s_glo[64], s_ghi[64];
    __shared__ float s_x[24], s_ws[8], s_wl[8];
    __shared__ int s_ks[8], s_kl[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 64) { s_glo[tid] = c_glo[tid]; s_ghi[tid] = c_ghi[tid]; }
    if (tid < 24) s_x[tid] = in_x[(size_t)v * 24u + tid];
    __syncthreads();
    float best_s = -1e30f, best_l = -1e30f; int key_s = 0, key_l = 0;
    #pragma unroll 1
    for (int g = tid; g < 4096; g += 256) {
        unsigned int cw = decode_golay_256b((unsigned int)g, s_glo, s_ghi);
        float y[24], base = 0.0f;
        #pragma unroll
        for (int j = 0; j < 24; ++j) { y[j] = ((cw >> j) & 1u) ? -s_x[j] : s_x[j]; base += y[j]; }
        /* SORT */
        float low[12], high[4]; low[0] = 0.0f; high[0] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 11; ++j) low[j + 1] = low[j] - y[j];
        #pragma unroll
        for (int j = 0; j < 3; ++j) high[j + 1] = high[j] + y[23 - j];
        /* SCORE */
    }
    if (best_s > best_l) { best_l = best_s; key_l = key_s; }
    warp_reduce_max_fk(best_s, key_s); warp_reduce_max_fk(best_l, key_l);
    if (lane == 0) { s_ws[warp] = best_s; s_ks[warp] = key_s; s_wl[warp] = best_l; s_kl[warp] = key_l; }
    __syncthreads();
    if (warp >= 2) return;
    float wv = (lane < 8) ? (warp == 0 ? s_ws[lane] : s_wl[lane]) : -1e30f;
    int wk = (lane < 8) ? (warp == 0 ? s_ks[lane] : s_kl[lane]) : 0;
    warp_reduce_max_fk(wv, wk);
    float win_dot = __shfl_sync(0xFFFFFFFFu, wv, 0);
    int win_key = __shfl_sync(0xFFFFFFFFu, wk, 0);
    unsigned int g_idx = (unsigned int)(win_key & 4095); int ms = win_key >> 12;
    unsigned int cw = decode_golay_256b(g_idx, s_glo, s_ghi);
    float z = (lane < 24) ? (((cw >> lane) & 1u) ? -s_x[lane] : s_x[lane]) : 1e30f;
    int order = 0;
    #pragma unroll
    for (int j = 0; j < 24; ++j) { float other = __shfl_sync(0xFFFFFFFFu, z, j); order += (other < z || (other == z && j < lane)); }
    int k1 = c_ms_k[ms*4+0], k2 = c_ms_k[ms*4+1], k3 = c_ms_k[ms*4+2], k4 = c_ms_k[ms*4+3];
    int level = (lane >= 24) ? 0 : (order < k3-k4) ? 3 : (order < k3-k4+k1-k2) ? 1 : (order >= 24-k4) ? 4 : (order >= 24-k4-k2+k3) ? 2 : 0;
    int prev = lane; unsigned int rank = 0u;
    #pragma unroll
    for (int j = 1; j <= 4; ++j) {
        unsigned int mask = __ballot_sync(0xFFFFFFFFu, (lane < 24) && (level >= j));
        int prior = __popc(mask & ((1u << lane) - 1u));
        unsigned int sc_j = (j == 1) ? c_ms_d1[ms] : c_ms_dsub[ms*3 + (j - 2)];
        if (lane < 24 && level >= j) rank += sc_j * c_binom_rank[prev * 25 + prior + 1];
        prev = prior;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rank += __shfl_down_sync(0xFFFFFFFFu, rank, off);
    if (lane == 0) {
        unsigned int R_loc = c_ms_off[ms] + rank;
        if (warp == 0) { out_gs[v] = g_idx; out_rs[v] = R_loc; out_dots[v] = win_dot; }
        else           { out_gl[v] = g_idx; out_rl[v] = R_loc; out_dotl[v] = win_dot; }
    }
}
extern "C" __global__ void l24a38_decode_batched_kernel(
    const unsigned int* __restrict__ in_lo, const unsigned int* __restrict__ in_hi6_u8,
    const float* __restrict__ g_lut_f32, float* __restrict__ out_vec, int vecs_per_exp, int N
) {
    __shared__ unsigned short s_glo[64], s_ghi[64]; __shared__ unsigned int s_binom[625], s_off[L24A_M + 1];
    for (int i = threadIdx.x; i < 64; i += blockDim.x) { s_glo[i] = c_glo[i]; s_ghi[i] = c_ghi[i]; }
    for (int i = threadIdx.x; i < 625; i += blockDim.x) s_binom[i] = c_binom_unrank[i];
    for (int i = threadIdx.x; i <= L24A_M; i += blockDim.x) s_off[i] = c_ms_off[i];
    __syncthreads();
    int v = blockIdx.x * blockDim.x + threadIdx.x; if (v >= N) return;
    unsigned int clo = in_lo[v], g_idx = clo & 0xFFFu, R = (clo >> 12) | ((in_hi6_u8[v] & 63u) << 20);
    int bin = (R >= L24A_OFF1) + (R >= L24A_OFF2) + (R >= L24A_OFF3);
    unsigned int R_loc = R - c_bin_off[bin];
    int lo = 0, hi = L24A_M - 1;
    #pragma unroll
    for (int it = 0; it < 5; ++it) { int mid = (lo + hi + 1) >> 1; if (R_loc >= s_off[mid]) lo = mid; else hi = mid - 1; }
    int ms = lo; unsigned int rem = R_loc - s_off[ms], d1 = c_ms_d1[ms];
    unsigned int r1 = (d1 == 1u) ? rem : __umulhi(rem, c_ms_m1[ms]), rr = rem - r1 * d1;
    int k1 = c_ms_k[ms*4+0], k2 = c_ms_k[ms*4+1], k3 = c_ms_k[ms*4+2], k4 = c_ms_k[ms*4+3];
    unsigned int m1 = 0u, m2 = 0u, m3 = 0u, m4 = 0u; int rk = k1;
    #pragma unroll
    for (int i = 23; i >= 0; --i) { unsigned int c = s_binom[i*25+rk], t = (r1 >= c) ? 1u : 0u; r1 -= t ? c : 0u; rk -= (int)t; m1 |= (t << i); }
    if (k2 > 0) {
        unsigned int d2 = c_ms_dsub[ms*3+0], r2 = (d2 == 1u) ? rr : __umulhi(rr, c_ms_msub[ms*3+0]), t2 = rr - r2 * d2, tmp = m1; rk = k2;
        for (int j = k1 - 1; j >= 0; --j) { int idx = 31 - __clz(tmp); tmp ^= (1u << idx); unsigned int c = s_binom[j*25+rk], t = (r2 >= c) ? 1u : 0u; r2 -= t ? c : 0u; rk -= (int)t; m2 |= (t << idx); }
        if (k3 > 0) {
            unsigned int d3 = c_ms_dsub[ms*3+1], r3 = (d3 == 1u) ? t2 : __umulhi(t2, c_ms_msub[ms*3+1]), r4 = t2 - r3 * d3; tmp = m2; rk = k3;
            for (int j = k2 - 1; j >= 0; --j) { int idx = 31 - __clz(tmp); tmp ^= (1u << idx); unsigned int c = s_binom[j*25+rk], t = (r3 >= c) ? 1u : 0u; r3 -= t ? c : 0u; rk -= (int)t; m3 |= (t << idx); }
            if (k4 > 0) {
                tmp = m3; rk = k4;
                for (int j = k3 - 1; j >= 0; --j) { int idx = 31 - __clz(tmp); tmp ^= (1u << idx); unsigned int c = s_binom[j*25+rk], t = (r4 >= c) ? 1u : 0u; r4 -= t ? c : 0u; rk -= (int)t; m4 |= (t << idx); }
            }
        }
    }
    int e = v / vecs_per_exp;
    unsigned int neg_mask = decode_golay_256b(g_idx, s_glo, s_ghi) ^ m1 ^ m2 ^ m3 ^ m4;
    float sc = g_lut_f32[e * 4 + bin] * c_ms_inv_norm[ms];
    float* dst = out_vec + (size_t)v * 24u;
    #pragma unroll
    for (int i = 0; i < 24; ++i) {
        int a = 1 + 2 * (int)(((m1 >> i) & 1u) + ((m2 >> i) & 1u) + ((m3 >> i) & 1u) + ((m4 >> i) & 1u));
        dst[i] = (((neg_mask >> i) & 1u) ? -(float)a : (float)a) * sc;
    }
}
"""
    return hdr + body.replace("/* SORT */", _batcher_sort_24_cuda()).replace("/* SCORE */", "\n        ".join(score_lines))


def _build_l24s48_exact_src() -> str:
    tb = build_l24s_tables()
    M = int(tb["M"])
    u32 = lambda a: ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())
    u16 = lambda a: ", ".join(f"{int(x)}u" for x in np.asarray(a).ravel())
    u64 = lambda a: ", ".join(f"{int(x)}ULL" for x in np.asarray(a).ravel())
    u8 = lambda a: ", ".join(str(int(x)) for x in np.asarray(a).ravel())
    f32 = lambda a: ", ".join(f"{float(x):.8f}f" for x in np.asarray(a).ravel())
    ms_idx = np.zeros((M, 6), dtype=np.uint8)
    for i in range(M):
        k1, k2, k3, k4, k5, k6 = map(int, tb["k_arr"][i])
        n13, n11, n9, n7, n5, n3 = k6, k5 - k6, k4 - k5, k3 - k4, k2 - k3, k1 - k2
        ms_idx[i] = [n3 + n7 + n11, n7 + n11, n11, n5 + n9 + n13, n9 + n13, n13]
        assert ms_idx[i, 0] <= 24 and ms_idx[i, 3] <= 9
    k_pad = np.zeros((M, 8), dtype=np.uint8)
    k_pad[:, :6] = tb["k_arr"]
    hdr = f"""
#define L24S_M {M}
__constant__ unsigned short c_glo[64] = {{ {u16(tb['g_lo_tab'])} }};
__constant__ unsigned short c_ghi[64] = {{ {u16(tb['g_hi_tab'])} }};
__constant__ unsigned long long c_ms_off[{M+1}] = {{ {u64(tb['offsets'])} }};
__constant__ float c_ms_inv_norm[{M}] = {{ {f32(tb['inv_norm'])} }};
__constant__ unsigned char c_ms_k[{M*8}] = {{ {u8(k_pad)} }};
__constant__ unsigned char c_ms_idx[{M*6}] = {{ {u8(ms_idx)} }};
__constant__ unsigned int c_ms_d1[{M}] = {{ {u32(tb['d1'])} }};
__constant__ unsigned int c_ms_dsub[{M*4}] = {{ {u32(tb['d_sub'])} }};
__constant__ unsigned int c_binom_rank[625] = {{ {u32(tb['binom_rank'])} }};
"""
    body = r"""
__device__ __forceinline__ unsigned int decode_golay_256b(unsigned int g_idx, const unsigned short* s_glo, const unsigned short* s_ghi) {
    return g_idx | ((unsigned int)(s_glo[g_idx & 63u] ^ s_ghi[g_idx >> 6]) << 12);
}
__device__ __forceinline__ void swap2_f(float& a, float& b) { float lo = fminf(a, b), hi = fmaxf(a, b); a = lo; b = hi; }
__device__ __forceinline__ void warp_reduce_max_fk(float& v, int& k) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float nv = __shfl_down_sync(0xFFFFFFFFu, v, off);
        int nk = __shfl_down_sync(0xFFFFFFFFu, k, off);
        if (nv > v) { v = nv; k = nk; }
    }
}
extern "C" __global__ void l24s48_encode_exact_kernel(
    const float* __restrict__ in_x,
    unsigned int* __restrict__ out_lo,
    unsigned short* __restrict__ out_hi,
    float* __restrict__ out_dot,
    int N
) {
    int v = blockIdx.x; if (v >= N) return;
    __shared__ unsigned short s_glo[64], s_ghi[64];
    __shared__ unsigned char s_idx[L24S_M * 6];
    __shared__ float s_inv[L24S_M], s_x[24], s_w[8];
    __shared__ int s_k[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (tid < 64) { s_glo[tid] = c_glo[tid]; s_ghi[tid] = c_ghi[tid]; }
    if (tid < 24) s_x[tid] = in_x[(size_t)v * 24u + tid];
    if (tid < L24S_M) s_inv[tid] = c_ms_inv_norm[tid];
    for (int i = tid; i < L24S_M * 6; i += 256) s_idx[i] = c_ms_idx[i];
    __syncthreads();

    float best = -1e30f; int key = 0;
    #pragma unroll 1
    for (int g = tid; g < 4096; g += 256) {
        unsigned int cw = decode_golay_256b((unsigned int)g, s_glo, s_ghi);
        float y[24], base = 0.0f;
        #pragma unroll
        for (int j = 0; j < 24; ++j) { y[j] = ((cw >> j) & 1u) ? -s_x[j] : s_x[j]; base += y[j]; }
        /* SORT */
        float low[25], high[10]; low[0] = 0.0f; high[0] = 0.0f;
        #pragma unroll
        for (int j = 0; j < 24; ++j) low[j + 1] = low[j] - y[j];
        #pragma unroll
        for (int j = 0; j < 9; ++j) high[j + 1] = high[j] + y[23 - j];
        #pragma unroll 4
        for (int m = 0; m < L24S_M; ++m) {
            const unsigned char* q = s_idx + m * 6;
            float sc = (base + 4.0f * (low[q[0]] + low[q[1]] + low[q[2]] + high[q[3]] + high[q[4]] + high[q[5]])) * s_inv[m];
            if (sc > best) { best = sc; key = (m << 12) | g; }
        }
    }
    warp_reduce_max_fk(best, key);
    if (lane == 0) { s_w[warp] = best; s_k[warp] = key; }
    __syncthreads();
    if (warp != 0) return;
    float wv = (lane < 8) ? s_w[lane] : -1e30f;
    int wk = (lane < 8) ? s_k[lane] : 0;
    warp_reduce_max_fk(wv, wk);
    float win_dot = __shfl_sync(0xFFFFFFFFu, wv, 0);
    int win_key = __shfl_sync(0xFFFFFFFFu, wk, 0);
    unsigned int g_idx = (unsigned int)(win_key & 4095); int ms = win_key >> 12;
    unsigned int cw = decode_golay_256b(g_idx, s_glo, s_ghi);
    float z = (lane < 24) ? (((cw >> lane) & 1u) ? -s_x[lane] : s_x[lane]) : 1e30f;
    int order = 0;
    #pragma unroll
    for (int j = 0; j < 24; ++j) { float other = __shfl_sync(0xFFFFFFFFu, z, j); order += (other < z || (other == z && j < lane)); }
    int k1 = c_ms_k[ms*8+0], k2 = c_ms_k[ms*8+1], k3 = c_ms_k[ms*8+2], k4 = c_ms_k[ms*8+3], k5 = c_ms_k[ms*8+4], k6 = c_ms_k[ms*8+5];
    int n13 = k6, n11 = k5-k6, n9 = k4-k5, n7 = k3-k4, n5 = k2-k3, n3 = k1-k2;
    int level = 0;
    if (lane < 24) {
        if (order < n11) level = 5;
        else if (order < n11 + n7) level = 3;
        else if (order < n11 + n7 + n3) level = 1;
        else if (order >= 24 - n13) level = 6;
        else if (order >= 24 - n13 - n9) level = 4;
        else if (order >= 24 - n13 - n9 - n5) level = 2;
    }
    int prev = lane; unsigned long long rank = 0ULL;
    #pragma unroll
    for (int j = 1; j <= 6; ++j) {
        unsigned int mask = __ballot_sync(0xFFFFFFFFu, (lane < 24) && (level >= j));
        int prior = __popc(mask & ((1u << lane) - 1u));
        unsigned long long sc_j = (j == 1) ? (unsigned long long)c_ms_d1[ms]
                                : (j <= 5) ? (unsigned long long)c_ms_dsub[ms*4 + (j - 2)]
                                : 1ULL;
        if (lane < 24 && level >= j) rank += sc_j * (unsigned long long)c_binom_rank[prev * 25 + prior + 1];
        prev = prior;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rank += __shfl_down_sync(0xFFFFFFFFu, rank, off);
    if (lane == 0) {
        unsigned long long R = c_ms_off[ms] + rank;
        unsigned long long code48 = (R << 12) | (unsigned long long)g_idx;
        out_lo[v] = (unsigned int)(code48 & 0xFFFFFFFFULL);
        out_hi[v] = (unsigned short)(code48 >> 32);
        out_dot[v] = win_dot;
    }
}
"""
    return hdr + body.replace("/* SORT */", _batcher_sort_24_cuda())


class DSExactL24A38:
    def __init__(self, device: torch.device):
        self.device = device
        self.tables = build_l24a38_tables()
        self.bin_off_i64 = torch.tensor(self.tables["bin_off"][:4].astype(np.int64), dtype=torch.int64, device=device)
        self.mod = CudaModule(_build_l24a38_exact_src(), device=device, name="ds_l24a38_exact.cu")
        self._launch = self.mod._cuda.cuLaunchKernel
        self.fn_enc = self.mod.get_func("l24a38_encode_dual_exact_kernel")
        self.fn_dec = self.mod.get_func("l24a38_decode_batched_kernel")
        self.base = DSL24A38GPUCodec.get(device)

    @torch.no_grad()
    def encode_dual(self, V: torch.Tensor, exact: bool = True):
        N = V.shape[0]
        dev = self.device
        gs = torch.empty((N,), dtype=torch.int32, device=dev)
        rs = torch.empty((N,), dtype=torch.int32, device=dev)
        dots = torch.empty((N,), dtype=torch.float32, device=dev)
        gl = torch.empty((N,), dtype=torch.int32, device=dev)
        rl = torch.empty((N,), dtype=torch.int32, device=dev)
        dotl = torch.empty((N,), dtype=torch.float32, device=dev)
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        if exact:
            vals = [ctypes.c_uint64(t.data_ptr()) for t in (V, gs, rs, dots, gl, rl, dotl)] + [ctypes.c_int32(N)]
            ptrs = (ctypes.c_void_p * 8)(*(ctypes.addressof(vv) for vv in vals))
            rc = self._launch(self.fn_enc, N, 1, 1, 256, 1, 1, 0, stream, ptrs, None)
        else:
            vals = (
                [ctypes.c_uint64(V.data_ptr()), ctypes.c_uint64(self.base.radii_6.data_ptr())]
                + [ctypes.c_uint64(t.data_ptr()) for t in (gs, rs, dots, gl, rl, dotl)]
                + [ctypes.c_int32(6), ctypes.c_int32(N)]
            )
            ptrs = (ctypes.c_void_p * 10)(*(ctypes.addressof(vv) for vv in vals))
            rc = self._launch(self.base.fn_enc, N, 1, 1, 256, 1, 1, 0, stream, ptrs, None)
        if rc != 0:
            raise RuntimeError(f"encode_dual rc={rc}")
        return gs, rs, dots, gl, rl, dotl

    @torch.no_grad()
    def decode_batched(self, lo: torch.Tensor, hi6: torch.Tensor, g_lut: torch.Tensor, vecs_per_exp: int):
        N = lo.numel()
        dev = self.device
        out = torch.empty((N, 24), dtype=torch.float32, device=dev)
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        vals = [
            ctypes.c_uint64(lo.data_ptr()),
            ctypes.c_uint64(hi6.data_ptr()),
            ctypes.c_uint64(g_lut.data_ptr()),
            ctypes.c_uint64(out.data_ptr()),
            ctypes.c_int32(vecs_per_exp),
            ctypes.c_int32(N),
        ]
        ptrs = (ctypes.c_void_p * 6)(*(ctypes.addressof(vv) for vv in vals))
        rc = self._launch(self.fn_dec, (N + 255) >> 8, 1, 1, 256, 1, 1, 0, stream, ptrs, None)
        if rc != 0:
            raise RuntimeError(f"decode_batched rc={rc}")
        return out


class DSExactL24S48:
    def __init__(self, device: torch.device):
        self.device = device
        self.base = DSL24SGPUCodec.get(device)
        self.mod = CudaModule(_build_l24s48_exact_src(), device=device, name="ds_l24s48_exact.cu")
        self._launch = self.mod._cuda.cuLaunchKernel
        self.fn_enc = self.mod.get_func("l24s48_encode_exact_kernel")

    @torch.no_grad()
    def encode_exact(self, V: torch.Tensor):
        N = V.shape[0]
        dev = self.device
        lo = torch.empty((N,), dtype=torch.int32, device=dev)
        hi = torch.empty((N,), dtype=torch.int16, device=dev)
        dot = torch.empty((N,), dtype=torch.float32, device=dev)
        stream = ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)
        vals = [
            ctypes.c_uint64(V.data_ptr()),
            ctypes.c_uint64(lo.data_ptr()),
            ctypes.c_uint64(hi.data_ptr()),
            ctypes.c_uint64(dot.data_ptr()),
            ctypes.c_int32(N),
        ]
        ptrs = (ctypes.c_void_p * 5)(*(ctypes.addressof(vv) for vv in vals))
        rc = self._launch(self.fn_enc, N, 1, 1, 256, 1, 1, 0, stream, ptrs, None)
        if rc != 0:
            raise RuntimeError(f"l24s48_encode_exact rc={rc}")
        return lo, hi, dot
