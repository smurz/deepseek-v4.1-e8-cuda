"""
Zero-GCC, Zero-TileLang NVRTC CUDA C++ Kernels (v6, sm_86 Ampere+) for DeepSeek-V4.1-Flash-1214 E8.

Stage 1 Ultra-Low-Dispatch Kernels (eliminating 95%+ of 1.5 GHz host Python overhead):
  1. `e8s_2bit_fp8sc_matvec_smem`: 44 KB SMEM factorized E8S 2.125-bit matvec (VRAM + Zero-Copy PCIe DMA)
  2. `fp8_block32_matvec`: 272 GB/s vectorized uint4 32x32 MXFP8 matvec
  3. `bf16_matvec_f32`: fast vectorized BF16 weight x BF16 input -> FP32 output (for Gate & wo_a!)
  4. `gate_sqrtsoftplus_topk6`: 1-launch exact MoE router (sqrtsoftplus + bias + top6 + norm * route_scale)
  5. `hc_mixes_fused_hc4` / `hc_split_sinkhorn_hc4` / `hc_pre_rmsnorm_bf16` / `hc_post_bf16`
  6. `kv_norm_rope_aq_store_bf16`: 1-launch RMSNorm + RoPE + 1x32 MXFP8 act_quant + ring-buffer store!
  7. `sparse_attn_dual_invrope_aq_d512`: zero-cat dual-KV (window + compressed) sparse attn + fused
     inverse-RoPE + fused 1x32 MXFP8 act_quant epilogue!
  8. `indexer_score_decode`: 1-launch long-context (>512) Indexer scoring
  9. `engram_decode_fwht256_bf16` & `engram_gate_inject_bf16`: 2-launch entire Engram layer!
 10. `rmsnorm_bf16`, `rope_tail_inplace_bf16`, `act_quant_inplace_bf16`, `fp4_act_quant_inplace_bf16`,
     `fwht256_bf16`, `swiglu_clamp_fwht256_f32`, `swiglu_clamp_bf16`
"""

import ctypes
import math
import sys
from pathlib import Path
import numpy as np
import torch

from ds_e8_codec import E8S_COMP_A, E8S_COMP_P, build_e8s_tables


class CudaModule:
    _nvrtc = None
    _cuda = None

    @classmethod
    def _init_libs(cls):
        if cls._nvrtc is not None:
            return
        torch_root = Path(torch.__file__).parent
        site_pkgs = torch_root.parent
        search_dirs = [
            torch_root / "lib",
            site_pkgs / "nvidia" / "cuda_nvrtc" / "lib",
            site_pkgs / "nvidia" / "cu12" / "lib",
            site_pkgs / "nvidia" / "cu13" / "lib",
        ]
        if sys.platform == "win32":
            for d in search_dirs:
                if not d.exists():
                    continue
                for dll in ("nvrtc-builtins64_128.dll", "nvrtc-builtins64_126.dll", "nvrtc64_120_0.dll"):
                    p = d / dll
                    if p.exists():
                        lib = ctypes.WinDLL(str(p))
                        if dll.startswith("nvrtc64"):
                            cls._nvrtc = lib
            cls._cuda = ctypes.WinDLL("nvcuda.dll")
        else:
            for d in search_dirs:
                if not d.exists():
                    continue
                for pat in ("libnvrtc-builtins.so*", "libnvrtc.so*"):
                    for p in sorted(d.glob(pat)):
                        lib = ctypes.CDLL(str(p), mode=ctypes.RTLD_GLOBAL)
                        if "builtins" not in p.name and cls._nvrtc is None:
                            cls._nvrtc = lib
            if cls._nvrtc is None:
                for cand in ("libnvrtc.so.12", "libnvrtc.so.13", "libnvrtc.so"):
                    try:
                        cls._nvrtc = ctypes.CDLL(cand, mode=ctypes.RTLD_GLOBAL)
                        break
                    except OSError:
                        pass
            if cls._nvrtc is None:
                raise RuntimeError(f"libnvrtc.so not found in {[str(d) for d in search_dirs]}")
            cls._cuda = ctypes.CDLL("libcuda.so.1")

        nvrtc = cls._nvrtc
        nvrtc.nvrtcCreateProgram.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
            ctypes.c_int, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_char_p),
        ]
        nvrtc.nvrtcCreateProgram.restype = ctypes.c_int
        nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        nvrtc.nvrtcCompileProgram.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetProgramLogSize.restype = ctypes.c_int
        nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcGetProgramLog.restype = ctypes.c_int
        nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
        nvrtc.nvrtcGetPTXSize.restype = ctypes.c_int
        nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        nvrtc.nvrtcGetPTX.restype = ctypes.c_int
        nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        nvrtc.nvrtcDestroyProgram.restype = ctypes.c_int

        cuda = cls._cuda
        cuda.cuModuleLoadDataEx.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cuda.cuModuleLoadDataEx.restype = ctypes.c_int
        cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
        cuda.cuModuleGetFunction.restype = ctypes.c_int
        cuda.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        cuda.cuFuncSetAttribute.restype = ctypes.c_int
        cuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p,
        ]
        cuda.cuLaunchKernel.restype = ctypes.c_int
        cuda.cuMemHostRegister_v2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
        cuda.cuMemHostRegister_v2.restype = ctypes.c_int
        cuda.cuMemHostGetDevicePointer_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint]
        cuda.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int

    @classmethod
    def register_zero_copy(cls, cpu_tensor: torch.Tensor) -> int | None:
        cls._init_libs()
        ptr = cpu_tensor.data_ptr()
        nbytes = cpu_tensor.numel() * cpu_tensor.element_size()
        rc = cls._cuda.cuMemHostRegister_v2(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), ctypes.c_uint(2))
        if rc != 0:
            return None
        dptr = ctypes.c_uint64(0)
        rc2 = cls._cuda.cuMemHostGetDevicePointer_v2(ctypes.byref(dptr), ctypes.c_void_p(ptr), ctypes.c_uint(0))
        if rc2 != 0 or dptr.value == 0:
            return None
        return int(dptr.value)

    def __init__(self, source: str, device: torch.device, name: str = "ds_e8_kernels.cu"):
        self._init_libs()
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
        major, minor = torch.cuda.get_device_capability(device)

        ptx_bytes = None
        import hashlib as _hashlib
        import os as _os
        h = _hashlib.sha256(source.encode("utf-8")).hexdigest()[:16]
        cache_path = Path(f"/tmp/ds_nvrtc_{h}_sm{major}{minor}.ptx")
        if cache_path.exists():
            try:
                ptx_bytes = cache_path.read_bytes()
            except OSError:
                ptx_bytes = None

        if ptx_bytes is None:
            nvrtc = self._nvrtc
            prog = ctypes.c_void_p()
            rc = nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode("utf-8"), name.encode("utf-8"), 0, None, None)
            if rc != 0:
                raise RuntimeError(f"nvrtcCreateProgram failed: {rc}")

            opts = [
                f"--gpu-architecture=compute_{major}{minor}".encode("utf-8"),
                b"--use_fast_math",
                b"--std=c++17",
                b"-default-device",
            ]
            arr_opts = (ctypes.c_char_p * len(opts))(*opts)
            rc = nvrtc.nvrtcCompileProgram(prog, len(opts), arr_opts)
            if rc != 0:
                log_sz = ctypes.c_size_t()
                nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_sz))
                buf = ctypes.create_string_buffer(log_sz.value)
                nvrtc.nvrtcGetProgramLog(prog, buf)
                nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
                raise RuntimeError(f"NVRTC compile failed ({rc}):\n{buf.value.decode('utf-8', errors='replace')}")

            ptx_sz = ctypes.c_size_t()
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(ptx_sz))
            ptx_buf = ctypes.create_string_buffer(ptx_sz.value)
            nvrtc.nvrtcGetPTX(prog, ptx_buf)
            nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
            ptx_bytes = ptx_buf.raw
            try:
                tmp_p = Path(f"/tmp/ds_nvrtc_{h}_sm{major}{minor}.ptx.{_os.getpid()}")
                tmp_p.write_bytes(ptx_bytes)
                tmp_p.replace(cache_path)
            except OSError:
                pass

        ptx = ctypes.create_string_buffer(ptx_bytes)
        self.module = ctypes.c_void_p()
        rc = self._cuda.cuModuleLoadDataEx(ctypes.byref(self.module), ptx, 0, None, None)
        if rc != 0:
            raise RuntimeError(f"cuModuleLoadDataEx failed: {rc}")
        self._funcs: dict[str, ctypes.c_void_p] = {}

    def get_func(self, fn_name: str, max_dynamic_smem: int = 0) -> ctypes.c_void_p:
        fn = self._funcs.get(fn_name)
        if fn is None:
            fn = ctypes.c_void_p()
            rc = self._cuda.cuModuleGetFunction(ctypes.byref(fn), self.module, fn_name.encode("utf-8"))
            if rc != 0:
                raise RuntimeError(f"cuModuleGetFunction({fn_name}) failed: {rc}")
            if max_dynamic_smem > 48 * 1024:
                rc = self._cuda.cuFuncSetAttribute(fn, 8, max_dynamic_smem)
                if rc != 0:
                    raise RuntimeError(f"cuFuncSetAttribute failed: {rc}")
            self._funcs[fn_name] = fn
        return fn


def _build_cuda_source() -> str:
    h8, _, _, _, _, _ = build_e8s_tables(4096)
    h8_masks = [sum(int(h8[i, j]) << j for j in range(8)) for i in range(16)]
    shell_scales = [0.0] * 13
    for k in range(1, 13):
        rp = math.sqrt(k * 8) * 0.5
        shell_scales[k] = 0.5 * ((rp / E8S_COMP_A) ** (1.0 / E8S_COMP_P) / rp)

    fp8_vals = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float().tolist()
    fp8_strs = ["0.0f" if (math.isnan(v) or math.isinf(v)) else f"{v:.9e}f" for v in fp8_vals]

    header = (
        f"__constant__ unsigned int c_h8[16] = {{ {', '.join(str(x) for x in h8_masks)} }};\n"
        f"__constant__ float c_shell[13] = {{ {', '.join(f'{x:.8e}f' for x in shell_scales)} }};\n"
        f"__constant__ float c_fp8[256] = {{ {', '.join(fp8_strs)} }};\n"
    )
    return header + _CUDA_BODY


_CUDA_BODY = r"""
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

__device__ __forceinline__ float e8m0_to_f32(unsigned char u) {
    return (u == 255u) ? 0.0f : __uint_as_float(((unsigned int)u) << 23);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ float round_fp8_e4m3fn(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabsf(x);
    if (a >= 448.0f) return sign * 448.0f;
    if (a < 0.0009765625f) return 0.0f;
    if (a < 0.015625f) {
        return sign * (rintf(a * 512.0f) * (1.0f / 512.0f));
    }
    unsigned int u = __float_as_uint(a);
    int exp = (int)((u >> 23) & 0xFFu) - 127;
    float step = ldexpf(1.0f, exp - 3);
    float q = rintf(a / step) * step;
    if (q > 448.0f) q = 448.0f;
    return sign * q;
}

__device__ __forceinline__ float round_fp4_e2m1(float v) {
    float sign = (v < 0.0f) ? -1.0f : 1.0f;
    float a = fabsf(v);
    float q;
    if (a <= 0.25f)      q = 0.0f;
    else if (a < 0.75f)  q = 0.5f;
    else if (a <= 1.25f) q = 1.0f;
    else if (a < 1.75f)  q = 1.5f;
    else if (a <= 2.5f)  q = 2.0f;
    else if (a < 3.5f)   q = 3.0f;
    else if (a <= 5.0f)  q = 4.0f;
    else                 q = 6.0f;
    return sign * q;
}

__device__ __forceinline__ float warp_aq_fp8_e8m0(float v) {
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    amax = fmaxf(amax, 1e-4f);
    unsigned int bits = __float_as_uint(amax * (1.0f / 448.0f));
    unsigned int exp_u = (bits >> 23) & 0xFFu;
    unsigned int man_u = bits & 0x7FFFFFu;
    float s = __uint_as_float((exp_u + (man_u != 0u ? 1u : 0u)) << 23);
    return round_fp8_e4m3fn(v / s) * s;
}

__device__ __forceinline__ float dot8_smem_e8_bf16(
    unsigned int code,
    const uint2* __restrict__ s_abs,
    const unsigned int* __restrict__ s_h8,
    const float* __restrict__ s_shell,
    const unsigned short* __restrict__ sx
) {
    uint2 ap = s_abs[code >> 4];
    unsigned int hm = s_h8[code & 15u];
    unsigned int lo = ap.x, hi = ap.y;
    int a0 = lo & 0xFFu, a1 = (lo >> 8) & 0xFFu, a2 = (lo >> 16) & 0xFFu, a3 = (lo >> 24);
    int a4 = hi & 0xFFu, a5 = (hi >> 8) & 0xFFu, a6 = (hi >> 16) & 0xFFu, a7 = (hi >> 24);
    int n2 = a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4 + a5*a5 + a6*a6 + a7*a7;
    float s0 = (((hm     ) ^ (a0 >> 1)) & 1u) ? (float)a0 : -(float)a0;
    float s1 = (((hm >> 1) ^ (a1 >> 1)) & 1u) ? (float)a1 : -(float)a1;
    float s2 = (((hm >> 2) ^ (a2 >> 1)) & 1u) ? (float)a2 : -(float)a2;
    float s3 = (((hm >> 3) ^ (a3 >> 1)) & 1u) ? (float)a3 : -(float)a3;
    float s4 = (((hm >> 4) ^ (a4 >> 1)) & 1u) ? (float)a4 : -(float)a4;
    float s5 = (((hm >> 5) ^ (a5 >> 1)) & 1u) ? (float)a5 : -(float)a5;
    float s6 = (((hm >> 6) ^ (a6 >> 1)) & 1u) ? (float)a6 : -(float)a6;
    float s7 = (((hm >> 7) ^ (a7 >> 1)) & 1u) ? (float)a7 : -(float)a7;
    float acc = s0*bf16_to_f32(sx[0]) + s1*bf16_to_f32(sx[1]) + s2*bf16_to_f32(sx[2]) + s3*bf16_to_f32(sx[3])
              + s4*bf16_to_f32(sx[4]) + s5*bf16_to_f32(sx[5]) + s6*bf16_to_f32(sx[6]) + s7*bf16_to_f32(sx[7]);
    return acc * s_shell[n2 >> 3];
}

// =========================================================================
// Kernel 1: High-Occupancy 44KB-SMEM Factorized E8S 2.125-bit MatVec
// =========================================================================
extern "C" __global__ void e8s_2bit_fp8sc_matvec_smem(
    const unsigned short* __restrict__ x_bf16,
    const unsigned short* __restrict__ c1,
    const unsigned char*  __restrict__ sc_u8,
    const uint2*          __restrict__ g_abs,
    float*                __restrict__ out_f32,
    float s_global,
    int M,
    int K,
    int accumulate
) {
    extern __shared__ unsigned char smem_raw[];
    uint2*          s_abs   = reinterpret_cast<uint2*>(smem_raw);
    float*          s_fp8   = reinterpret_cast<float*>(smem_raw + 32768);
    unsigned int*   s_h8    = reinterpret_cast<unsigned int*>(smem_raw + 32768 + 1024);
    float*          s_shell = reinterpret_cast<float*>(smem_raw + 32768 + 1024 + 64);
    unsigned short* s_x     = reinterpret_cast<unsigned short*>(smem_raw + 32768 + 1024 + 128);

    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += blockDim.x) s_abs[i] = g_abs[i];
    s_fp8[tid] = c_fp8[tid];
    if (tid < 16) s_h8[tid] = c_h8[tid];
    if (tid < 13) s_shell[tid] = c_shell[tid];
    for (int i = tid; i < K; i += blockDim.x) s_x[i] = x_bf16[i];
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_grp   = K >> 6;
    const int n_c1    = K >> 3;
    const int row0    = blockIdx.x * 64 + warp_id * 8;

    #pragma unroll
    for (int r_off = 0; r_off < 8; ++r_off) {
        int row = row0 + r_off;
        if (row >= M) continue;
        const unsigned short* c_row = c1 + (size_t)row * n_c1;
        const unsigned char*  s_row = sc_u8 + (size_t)row * n_grp;
        float acc = 0.0f;

        for (int g = lane; g < n_grp; g += 32) {
            float sc = s_fp8[s_row[g]] * s_global;
            uint4 cpack = reinterpret_cast<const uint4*>(c_row)[g];
            const unsigned short* gx = s_x + (g << 6);
            float gsum = 0.0f;
            gsum += dot8_smem_e8_bf16(cpack.x & 0xFFFFu, s_abs, s_h8, s_shell, gx +  0);
            gsum += dot8_smem_e8_bf16(cpack.x >> 16,     s_abs, s_h8, s_shell, gx +  8);
            gsum += dot8_smem_e8_bf16(cpack.y & 0xFFFFu, s_abs, s_h8, s_shell, gx + 16);
            gsum += dot8_smem_e8_bf16(cpack.y >> 16,     s_abs, s_h8, s_shell, gx + 24);
            gsum += dot8_smem_e8_bf16(cpack.z & 0xFFFFu, s_abs, s_h8, s_shell, gx + 32);
            gsum += dot8_smem_e8_bf16(cpack.z >> 16,     s_abs, s_h8, s_shell, gx + 40);
            gsum += dot8_smem_e8_bf16(cpack.w & 0xFFFFu, s_abs, s_h8, s_shell, gx + 48);
            gsum += dot8_smem_e8_bf16(cpack.w >> 16,     s_abs, s_h8, s_shell, gx + 56);
            acc += gsum * sc;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if (accumulate) out_f32[row] += acc;
            else            out_f32[row]  = acc;
        }
    }
}

// =========================================================================
// Kernel 1b: Batched Small-M (B_tok <= 8) E8S 2.125-bit GEMM (VRAM + Zero-Copy DMA!)
// Reads each E8S weight row ONCE for all B_tok active tokens routed to this expert!
// Supports optional nibble-packed token row gather (in_idx_packed) & scatter-add (out_idx_packed)!
// Grid: (ceil(M / 32), 1, 1), Block: (256, 1, 1), SMEM: 33920 bytes
// =========================================================================
extern "C" __global__ void e8s_2bit_fp8sc_gemm_small_m(
    const unsigned short* __restrict__ x_bf16,
    const unsigned short* __restrict__ c1,
    const unsigned char*  __restrict__ sc_u8,
    const uint2*          __restrict__ g_abs,
    float*                __restrict__ out_f32,
    float s_global,
    int M,
    int K,
    int B_tok,
    int accumulate,
    unsigned int in_idx_packed,
    unsigned int out_idx_packed
) {
    extern __shared__ unsigned char smem_e8m[];
    uint2*        s_abs   = reinterpret_cast<uint2*>(smem_e8m);
    float*        s_fp8   = reinterpret_cast<float*>(smem_e8m + 32768);
    unsigned int* s_h8    = reinterpret_cast<unsigned int*>(smem_e8m + 32768 + 1024);
    float*        s_shell = reinterpret_cast<float*>(smem_e8m + 32768 + 1024 + 64);

    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) s_abs[i] = g_abs[i];
    s_fp8[tid] = c_fp8[tid];
    if (tid < 16) s_h8[tid] = c_h8[tid];
    if (tid < 13) s_shell[tid] = c_shell[tid];
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_grp   = K >> 6;
    const int n_c1    = K >> 3;
    const int row0    = blockIdx.x * 32 + warp_id * 4;

    int in_r[8], out_r[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        in_r[m]  = (in_idx_packed  == 0xFFFFFFFFu) ? m : (int)((in_idx_packed  >> (m * 4)) & 0xFu);
        out_r[m] = (out_idx_packed == 0xFFFFFFFFu) ? m : (int)((out_idx_packed >> (m * 4)) & 0xFu);
    }

    #pragma unroll
    for (int r_off = 0; r_off < 4; ++r_off) {
        int row = row0 + r_off;
        if (row >= M) continue;
        const unsigned short* c_row = c1 + (size_t)row * n_c1;
        const unsigned char*  s_row = sc_u8 + (size_t)row * n_grp;
        float acc[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

        for (int g = lane; g < n_grp; g += 32) {
            float sc = s_fp8[s_row[g]] * s_global;
            uint4 cpack = reinterpret_cast<const uint4*>(c_row)[g];
            unsigned int codes[8] = {
                cpack.x & 0xFFFFu, cpack.x >> 16,
                cpack.y & 0xFFFFu, cpack.y >> 16,
                cpack.z & 0xFFFFu, cpack.z >> 16,
                cpack.w & 0xFFFFu, cpack.w >> 16
            };
            float gsum[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) gsum[m] = 0.0f;

            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                unsigned int code = codes[u];
                uint2 ap = s_abs[code >> 4];
                unsigned int hm = s_h8[code & 15u];
                unsigned int lo = ap.x, hi = ap.y;
                int a0 = lo & 0xFFu, a1 = (lo >> 8) & 0xFFu, a2 = (lo >> 16) & 0xFFu, a3 = (lo >> 24);
                int a4 = hi & 0xFFu, a5 = (hi >> 8) & 0xFFu, a6 = (hi >> 16) & 0xFFu, a7 = (hi >> 24);
                int n2 = a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4 + a5*a5 + a6*a6 + a7*a7;
                float sh = s_shell[n2 >> 3];
                float w0 = (((hm     ) ^ (a0 >> 1)) & 1u) ? (float)a0 : -(float)a0;
                float w1 = (((hm >> 1) ^ (a1 >> 1)) & 1u) ? (float)a1 : -(float)a1;
                float w2 = (((hm >> 2) ^ (a2 >> 1)) & 1u) ? (float)a2 : -(float)a2;
                float w3 = (((hm >> 3) ^ (a3 >> 1)) & 1u) ? (float)a3 : -(float)a3;
                float w4 = (((hm >> 4) ^ (a4 >> 1)) & 1u) ? (float)a4 : -(float)a4;
                float w5 = (((hm >> 5) ^ (a5 >> 1)) & 1u) ? (float)a5 : -(float)a5;
                float w6 = (((hm >> 6) ^ (a6 >> 1)) & 1u) ? (float)a6 : -(float)a6;
                float w7 = (((hm >> 7) ^ (a7 >> 1)) & 1u) ? (float)a7 : -(float)a7;
                int x_off = (g << 6) + (u << 3);
                for (int m = 0; m < B_tok; ++m) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_bf16 + (size_t)in_r[m] * K + x_off));
                    float d8 = w0 * bf16_to_f32(xv.x & 0xFFFFu) + w1 * bf16_to_f32(xv.x >> 16)
                             + w2 * bf16_to_f32(xv.y & 0xFFFFu) + w3 * bf16_to_f32(xv.y >> 16)
                             + w4 * bf16_to_f32(xv.z & 0xFFFFu) + w5 * bf16_to_f32(xv.z >> 16)
                             + w6 * bf16_to_f32(xv.w & 0xFFFFu) + w7 * bf16_to_f32(xv.w >> 16);
                    gsum[m] += d8 * sh;
                }
            }
            for (int m = 0; m < B_tok; ++m) acc[m] += gsum[m] * sc;
        }
        for (int m = 0; m < B_tok; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                size_t dst = (size_t)out_r[m] * M + row;
                if (accumulate) out_f32[dst] += v;
                else            out_f32[dst]  = v;
            }
        }
    }
}

// =========================================================================
// Kernel 2: Branchless SMEM-LUT Vectorized uint4 32x32 MXFP8 MatVec (272 GB/s!)
//   out_mode: 0 -> write bf16 to out_ptr; 1 -> write f32; 2 -> add f32 to out_ptr!
// =========================================================================
extern "C" __global__ void fp8_block32_matvec(
    const unsigned short* __restrict__ x_bf16,
    const unsigned char*  __restrict__ w_fp8,
    const unsigned char*  __restrict__ sc_e8m0,
    void*                 __restrict__ out_ptr,
    int N,
    int K,
    int out_mode
) {
    extern __shared__ float smem_f[];
    float* s_fp8 = smem_f;
    float* s_x   = smem_f + 256;
    const int tid = threadIdx.x;
    s_fp8[tid] = c_fp8[tid];
    for (int i = tid; i < K; i += blockDim.x) {
        s_x[i] = bf16_to_f32(x_bf16[i]);
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_kblk  = K >> 5;
    const int n_u4    = K >> 4;
    const int row0    = blockIdx.x * 16 + warp_id * 2;

    #pragma unroll
    for (int r_off = 0; r_off < 2; ++r_off) {
        int row = row0 + r_off;
        if (row >= N) continue;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_fp8 + (size_t)row * K);
        const unsigned char* s_row = sc_e8m0 + (size_t)(row >> 5) * n_kblk;
        float acc = 0.0f;
        for (int b = lane; b < n_u4; b += 32) {
            uint4 pack = w_u4[b];
            float sc = e8m0_to_f32(s_row[b >> 1]);
            const float* bx = s_x + (b << 4);
            unsigned int u0 = pack.x, u1 = pack.y, u2 = pack.z, u3 = pack.w;
            float s = 0.0f;
            s += s_fp8[(u0      ) & 0xFFu] * bx[ 0];
            s += s_fp8[(u0 >>  8) & 0xFFu] * bx[ 1];
            s += s_fp8[(u0 >> 16) & 0xFFu] * bx[ 2];
            s += s_fp8[(u0 >> 24)        ] * bx[ 3];
            s += s_fp8[(u1      ) & 0xFFu] * bx[ 4];
            s += s_fp8[(u1 >>  8) & 0xFFu] * bx[ 5];
            s += s_fp8[(u1 >> 16) & 0xFFu] * bx[ 6];
            s += s_fp8[(u1 >> 24)        ] * bx[ 7];
            s += s_fp8[(u2      ) & 0xFFu] * bx[ 8];
            s += s_fp8[(u2 >>  8) & 0xFFu] * bx[ 9];
            s += s_fp8[(u2 >> 16) & 0xFFu] * bx[10];
            s += s_fp8[(u2 >> 24)        ] * bx[11];
            s += s_fp8[(u3      ) & 0xFFu] * bx[12];
            s += s_fp8[(u3 >>  8) & 0xFFu] * bx[13];
            s += s_fp8[(u3 >> 16) & 0xFFu] * bx[14];
            s += s_fp8[(u3 >> 24)        ] * bx[15];
            acc += s * sc;
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if (out_mode == 0)      reinterpret_cast<unsigned short*>(out_ptr)[row] = f32_to_bf16(acc);
            else if (out_mode == 1) reinterpret_cast<float*>(out_ptr)[row] = acc;
            else                    reinterpret_cast<float*>(out_ptr)[row] += acc;
        }
    }
}

// =========================================================================
// Kernel 2b: Tiled Small-M (B_tok <= 8) MXFP8 32x32 GEMM (ANY K % 32 == 0, incl. K=15360!)
// Pre-converts s_x to f32 ONCE per tile (2x less inner ALU!), reads w_fp8 ONCE for all B_tok!
// Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1), SMEM: 1024 + B_tok * 4096 bytes (<= 33 KB)
// =========================================================================
extern "C" __global__ void fp8_block32_gemm_small_m(
    const unsigned short* __restrict__ x_bf16,  // [B_tok, K]
    const unsigned char*  __restrict__ w_fp8,   // [N, K]
    const unsigned char*  __restrict__ sc_e8m0, // [N/32, K/32]
    void*                 __restrict__ out_ptr, // [B_tok, N]
    int N,
    int K,
    int B_tok,
    int out_mode
) {
    extern __shared__ float smem_fp8m[];
    float* s_fp8 = smem_fp8m;
    float* s_x   = smem_fp8m + 256;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + warp_id;
    const int n_kblk  = K >> 5;

    s_fp8[tid] = c_fp8[tid];
    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const uint4* w_u4 = (row < N) ? reinterpret_cast<const uint4*>(w_fp8 + (size_t)row * K) : nullptr;
    const unsigned char* s_row = (row < N) ? (sc_e8m0 + (size_t)(row >> 5) * n_kblk) : nullptr;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        int k_len = (K - k0 < 1024) ? (K - k0) : 1024;
        for (int m = 0; m < B_tok; ++m) {
            const unsigned short* xsrc = x_bf16 + (size_t)m * K + k0;
            float* xdst = s_x + (size_t)m * 1024;
            for (int k = tid; k < k_len; k += 256) xdst[k] = bf16_to_f32(xsrc[k]);
        }
        __syncthreads();

        if (row < N) {
            int n_u4 = k_len >> 4;
            int u4_base = k0 >> 4;
            int kb_base = k0 >> 5;
            for (int b = lane; b < n_u4; b += 32) {
                uint4 pack = w_u4[u4_base + b];
                float sc = e8m0_to_f32(s_row[kb_base + (b >> 1)]);
                unsigned int u0 = pack.x, u1 = pack.y, u2 = pack.z, u3 = pack.w;
                float w0  = s_fp8[(u0      ) & 0xFFu], w1  = s_fp8[(u0 >>  8) & 0xFFu];
                float w2  = s_fp8[(u0 >> 16) & 0xFFu], w3  = s_fp8[(u0 >> 24)        ];
                float w4  = s_fp8[(u1      ) & 0xFFu], w5  = s_fp8[(u1 >>  8) & 0xFFu];
                float w6  = s_fp8[(u1 >> 16) & 0xFFu], w7  = s_fp8[(u1 >> 24)        ];
                float w8  = s_fp8[(u2      ) & 0xFFu], w9  = s_fp8[(u2 >>  8) & 0xFFu];
                float w10 = s_fp8[(u2 >> 16) & 0xFFu], w11 = s_fp8[(u2 >> 24)        ];
                float w12 = s_fp8[(u3      ) & 0xFFu], w13 = s_fp8[(u3 >>  8) & 0xFFu];
                float w14 = s_fp8[(u3 >> 16) & 0xFFu], w15 = s_fp8[(u3 >> 24)        ];
                int bx_off = b << 4;
                for (int m = 0; m < B_tok; ++m) {
                    const float* bx = s_x + (size_t)m * 1024 + bx_off;
                    float s = w0  * bx[ 0] + w1  * bx[ 1] + w2  * bx[ 2] + w3  * bx[ 3]
                            + w4  * bx[ 4] + w5  * bx[ 5] + w6  * bx[ 6] + w7  * bx[ 7]
                            + w8  * bx[ 8] + w9  * bx[ 9] + w10 * bx[10] + w11 * bx[11]
                            + w12 * bx[12] + w13 * bx[13] + w14 * bx[14] + w15 * bx[15];
                    acc[m] += s * sc;
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        for (int m = 0; m < B_tok; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                size_t dst = (size_t)m * N + row;
                if (out_mode == 0)      reinterpret_cast<unsigned short*>(out_ptr)[dst] = f32_to_bf16(v);
                else if (out_mode == 1) reinterpret_cast<float*>(out_ptr)[dst] = v;
                else                    reinterpret_cast<float*>(out_ptr)[dst] += v;
            }
        }
    }
}

// =========================================================================
// Kernel 3: Vectorized BF16 Weight MatVec (for Gate [384,5120] & wo_a [1024,4096]!)
// Grid: (ceil(N / 16), 1, 1), Block: (256, 1, 1), SMEM: K * 4
// out_f32_flag: 1 -> f32 output, 0 -> bf16 output
// =========================================================================
extern "C" __global__ void bf16_matvec(
    const unsigned short* __restrict__ x_bf16,
    const unsigned short* __restrict__ w_bf16,
    void*                 __restrict__ out_ptr,
    int N,
    int K,
    int out_f32_flag
) {
    extern __shared__ float s_x_bf16mv[];
    const int tid = threadIdx.x;
    for (int i = tid; i < K; i += blockDim.x) s_x_bf16mv[i] = bf16_to_f32(x_bf16[i]);
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int n_u4    = K >> 3; // 8 bf16 = 16 bytes = 1 uint4!
    const int row0    = blockIdx.x * 16 + warp_id * 2;

    #pragma unroll
    for (int r_off = 0; r_off < 2; ++r_off) {
        int row = row0 + r_off;
        if (row >= N) continue;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_bf16 + (size_t)row * K);
        float acc = 0.0f;
        for (int b = lane; b < n_u4; b += 32) {
            uint4 p = w_u4[b];
            const float* bx = s_x_bf16mv + (b << 3);
            acc += bf16_to_f32(p.x & 0xFFFFu) * bx[0] + bf16_to_f32(p.x >> 16) * bx[1]
                 + bf16_to_f32(p.y & 0xFFFFu) * bx[2] + bf16_to_f32(p.y >> 16) * bx[3]
                 + bf16_to_f32(p.z & 0xFFFFu) * bx[4] + bf16_to_f32(p.z >> 16) * bx[5]
                 + bf16_to_f32(p.w & 0xFFFFu) * bx[6] + bf16_to_f32(p.w >> 16) * bx[7];
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if (out_f32_flag) reinterpret_cast<float*>(out_ptr)[row] = acc;
            else              reinterpret_cast<unsigned short*>(out_ptr)[row] = f32_to_bf16(acc);
        }
    }
}

// =========================================================================
// Kernel 3b: Tiled Small-M (B_tok <= 8) BF16 GEMM (Gate, wo_a, Compressor, Markov!)
// Grid: (ceil(N / 8), 1, 1), Block: (256, 1, 1), SMEM: B_tok * 2048 bytes
// =========================================================================
extern "C" __global__ void bf16_gemm_small_m(
    const unsigned short* __restrict__ x_bf16,  // [B_tok, K]
    const unsigned short* __restrict__ w_bf16,  // [N, K]
    void*                 __restrict__ out_ptr, // [B_tok, N]
    int N,
    int K,
    int B_tok,
    int out_f32_flag
) {
    extern __shared__ unsigned short s_x_bf16m[];
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = blockIdx.x * 8 + warp_id;

    float acc[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    const uint4* w_u4 = (row < N) ? reinterpret_cast<const uint4*>(w_bf16 + (size_t)row * K) : nullptr;

    for (int k0 = 0; k0 < K; k0 += 1024) {
        int k_len = (K - k0 < 1024) ? (K - k0) : 1024;
        for (int m = 0; m < B_tok; ++m) {
            const unsigned short* xsrc = x_bf16 + (size_t)m * K + k0;
            unsigned short* xdst = s_x_bf16m + (size_t)m * 1024;
            for (int k = tid; k < k_len; k += 256) xdst[k] = xsrc[k];
        }
        __syncthreads();

        if (row < N) {
            int n_u4 = k_len >> 3;
            int u4_base = k0 >> 3;
            for (int b = lane; b < n_u4; b += 32) {
                uint4 p = w_u4[u4_base + b];
                float w0 = bf16_to_f32(p.x & 0xFFFFu), w1 = bf16_to_f32(p.x >> 16);
                float w2 = bf16_to_f32(p.y & 0xFFFFu), w3 = bf16_to_f32(p.y >> 16);
                float w4 = bf16_to_f32(p.z & 0xFFFFu), w5 = bf16_to_f32(p.z >> 16);
                float w6 = bf16_to_f32(p.w & 0xFFFFu), w7 = bf16_to_f32(p.w >> 16);
                int bx_off = b << 3;
                for (int m = 0; m < B_tok; ++m) {
                    const unsigned short* bx = s_x_bf16m + (size_t)m * 1024 + bx_off;
                    acc[m] += w0 * bf16_to_f32(bx[0]) + w1 * bf16_to_f32(bx[1])
                            + w2 * bf16_to_f32(bx[2]) + w3 * bf16_to_f32(bx[3])
                            + w4 * bf16_to_f32(bx[4]) + w5 * bf16_to_f32(bx[5])
                            + w6 * bf16_to_f32(bx[6]) + w7 * bf16_to_f32(bx[7]);
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
        for (int m = 0; m < B_tok; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                size_t dst = (size_t)m * N + row;
                if (out_f32_flag) reinterpret_cast<float*>(out_ptr)[dst] = v;
                else              reinterpret_cast<unsigned short*>(out_ptr)[dst] = f32_to_bf16(v);
            }
        }
    }
}

// =========================================================================
// Kernel 4: Single-Launch MoE Gate Top-K (S=1..8 via blockIdx.x!)
// Grid: (S, 1, 1), Block: (384, 1, 1) -> handles n_experts <= 384 (384 main, 128 MTP)!
// =========================================================================
extern "C" __global__ void gate_sqrtsoftplus_topk(
    const float* __restrict__ logits,     // [S, E]
    const float* __restrict__ bias,       // [E]
    int*         __restrict__ out_ids,    // [S, topk]
    float*       __restrict__ out_weights,// [S, topk]
    int E,
    int topk,
    float inv_temp,
    float route_scale
) {
    __shared__ float s_score[384];
    __shared__ float s_key[384];
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const float* lrow = logits + (size_t)tok * E;
    if (tid < E) {
        float v = lrow[tid] * inv_temp;
        float sp = (v > 20.0f) ? v : log1pf(expf(v));
        float sc = sqrtf(fmaxf(sp, 0.0f));
        s_score[tid] = sc;
        s_key[tid] = sc + bias[tid];
    }
    __syncthreads();

    if (tid == 0) {
        int* oid = out_ids + (size_t)tok * topk;
        float* ow = out_weights + (size_t)tok * topk;
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            int best_i = 0;
            float best_v = -1e30f;
            for (int e = 0; e < E; ++e) {
                float kv = s_key[e];
                if (kv > best_v) {
                    best_v = kv;
                    best_i = e;
                }
            }
            s_key[best_i] = -1e30f;
            oid[k] = best_i;
            float w = s_score[best_i];
            ow[k] = w;
            wsum += w;
        }
        float inv_sum = route_scale / (wsum + 1e-20f);
        for (int k = 0; k < topk; ++k) {
            ow[k] *= inv_sum;
        }
    }
}

// =========================================================================
// Kernel 5: Fully Fused HC-Mixes (S=1..8 via blockIdx.x: RMS + [24,20480] GEMV + Sinkhorn!)
// =========================================================================
extern "C" __global__ void hc_mixes_fused_hc4(
    const unsigned short* __restrict__ x_hc,
    const float*          __restrict__ hc_fn,
    const float*          __restrict__ hc_scale,
    const float*          __restrict__ hc_base,
    float*                __restrict__ pre_out,
    float*                __restrict__ post_out,
    float*                __restrict__ comb_out,
    int hc_dim,
    int sinkhorn_iters,
    float norm_eps,
    float hc_eps
) {
    extern __shared__ unsigned short s_x_hc[];
    __shared__ float s_wsum[24];
    __shared__ float s_mix[24];
    __shared__ float C[4][4];

    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned short* xt = x_hc + (size_t)tok * hc_dim;

    float ss = 0.0f;
    for (int i = tid; i < hc_dim; i += 768) {
        unsigned short h = xt[i];
        s_x_hc[i] = h;
        float v = bf16_to_f32(h);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_wsum[warp_id] = ss;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 24; ++w) tot += s_wsum[w];
    float rsqrt_v = rsqrtf(tot / (float)hc_dim + norm_eps);

    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn + (size_t)warp_id * hc_dim);
    const int n_f4 = hc_dim >> 2;
    float dot = 0.0f;
    for (int i = lane; i < n_f4; i += 32) {
        float4 wv = fn_f4[i];
        int base = i << 2;
        dot += wv.x * bf16_to_f32(s_x_hc[base + 0])
             + wv.y * bf16_to_f32(s_x_hc[base + 1])
             + wv.z * bf16_to_f32(s_x_hc[base + 2])
             + wv.w * bf16_to_f32(s_x_hc[base + 3]);
    }
    dot = warp_reduce_sum(dot);
    if (lane == 0) s_mix[warp_id] = dot * rsqrt_v;
    __syncthreads();

    if (warp_id == 0) {
        if (lane < 4) {
            float vp = s_mix[lane] * hc_scale[0] + hc_base[lane];
            pre_out[tok * 4 + lane] = (1.0f / (1.0f + expf(-vp))) + hc_eps;
            float vq = s_mix[4 + lane] * hc_scale[1] + hc_base[4 + lane];
            post_out[tok * 4 + lane] = 2.0f / (1.0f + expf(-vq));
        }
        if (lane < 16) {
            int r = lane >> 2;
            int c = lane & 3;
            C[r][c] = s_mix[8 + lane] * hc_scale[2] + hc_base[8 + lane];
        }
        __syncwarp();
        if (lane < 16) {
            int r = lane >> 2;
            int c = lane & 3;
            float rmax = fmaxf(fmaxf(C[r][0], C[r][1]), fmaxf(C[r][2], C[r][3]));
            float e = expf(C[r][c] - rmax);
            C[r][c] = e;
            __syncwarp();
            float rsum = C[r][0] + C[r][1] + C[r][2] + C[r][3];
            C[r][c] = e / rsum + hc_eps;
            __syncwarp();
            float csum = C[0][c] + C[1][c] + C[2][c] + C[3][c];
            C[r][c] = C[r][c] / (csum + hc_eps);
            __syncwarp();
            for (int it = 1; it < sinkhorn_iters; ++it) {
                float rs = C[r][0] + C[r][1] + C[r][2] + C[r][3];
                C[r][c] = C[r][c] / (rs + hc_eps);
                __syncwarp();
                float cs = C[0][c] + C[1][c] + C[2][c] + C[3][c];
                C[r][c] = C[r][c] / (cs + hc_eps);
                __syncwarp();
            }
            comb_out[tok * 16 + lane] = C[r][c];
        }
    }
}

extern "C" __global__ void hc_mixes_gemm_small_m(
    const unsigned short* __restrict__ x_hc,    // [S, hc_dim] bf16
    const float*          __restrict__ hc_fn,   // [24, hc_dim] f32
    float*                __restrict__ mixes,   // [S, 24] f32
    int hc_dim,
    int S,
    float norm_eps
) {
    __shared__ float s_dot[8][8];
    __shared__ float s_ss[8][8];
    const int row = blockIdx.x; // 0..23
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_f4 = hc_dim >> 2;
    const float4* fn_f4 = reinterpret_cast<const float4*>(hc_fn + (size_t)row * hc_dim);
    const uint2* x_u2 = reinterpret_cast<const uint2*>(x_hc);

    float dot[8], ss[8];
    #pragma unroll
    for (int m = 0; m < 8; ++m) { dot[m] = 0.0f; ss[m] = 0.0f; }

    for (int i = tid; i < n_f4; i += 256) {
        float4 wv = fn_f4[i];
        for (int m = 0; m < S; ++m) {
            uint2 xv = __ldg(x_u2 + (size_t)m * n_f4 + i);
            float x0 = bf16_to_f32(xv.x & 0xFFFFu), x1 = bf16_to_f32(xv.x >> 16);
            float x2 = bf16_to_f32(xv.y & 0xFFFFu), x3 = bf16_to_f32(xv.y >> 16);
            dot[m] += wv.x * x0 + wv.y * x1 + wv.z * x2 + wv.w * x3;
            ss[m]  += x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        }
    }
    for (int m = 0; m < S; ++m) {
        float d_w = warp_reduce_sum(dot[m]);
        float s_w = warp_reduce_sum(ss[m]);
        if (lane == 0) {
            s_dot[m][warp_id] = d_w;
            s_ss[m][warp_id]  = s_w;
        }
    }
    __syncthreads();
    if (tid < S) {
        float dtot = 0.0f, stot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { dtot += s_dot[tid][w]; stot += s_ss[tid][w]; }
        mixes[tid * 24 + row] = dtot * rsqrtf(stot / (float)hc_dim + norm_eps);
    }
}

extern "C" __global__ void hc_split_sinkhorn_hc4(
    const float* __restrict__ mixes,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float*       __restrict__ pre_out,
    float*       __restrict__ post_out,
    float*       __restrict__ comb_out,
    int sinkhorn_iters,
    float eps
) {
    __shared__ float C[4][4];
    const int tok  = blockIdx.x;
    const int lane = threadIdx.x;
    const float* m = mixes + tok * 24;

    if (lane < 4) {
        float vp = m[lane] * hc_scale[0] + hc_base[lane];
        pre_out[tok * 4 + lane] = (1.0f / (1.0f + expf(-vp))) + eps;
        float vq = m[4 + lane] * hc_scale[1] + hc_base[4 + lane];
        post_out[tok * 4 + lane] = 2.0f / (1.0f + expf(-vq));
    }
    if (lane < 16) {
        int r = lane >> 2;
        int c = lane & 3;
        C[r][c] = m[8 + lane] * hc_scale[2] + hc_base[8 + lane];
    }
    __syncwarp();

    if (lane < 16) {
        int r = lane >> 2;
        int c = lane & 3;
        float rmax = fmaxf(fmaxf(C[r][0], C[r][1]), fmaxf(C[r][2], C[r][3]));
        float e = expf(C[r][c] - rmax);
        C[r][c] = e;
        __syncwarp();
        float rsum = C[r][0] + C[r][1] + C[r][2] + C[r][3];
        C[r][c] = e / rsum + eps;
        __syncwarp();
        float csum = C[0][c] + C[1][c] + C[2][c] + C[3][c];
        C[r][c] = C[r][c] / (csum + eps);
        __syncwarp();
        for (int it = 1; it < sinkhorn_iters; ++it) {
            float rs = C[r][0] + C[r][1] + C[r][2] + C[r][3];
            C[r][c] = C[r][c] / (rs + eps);
            __syncwarp();
            float cs = C[0][c] + C[1][c] + C[2][c] + C[3][c];
            C[r][c] = C[r][c] / (cs + eps);
            __syncwarp();
        }
        comb_out[tok * 16 + lane] = C[r][c];
    }
}

extern "C" __global__ void hc_pre_rmsnorm_bf16(
    const unsigned short* __restrict__ x_hc,
    const float*          __restrict__ pre_mix,
    const unsigned short* __restrict__ norm_w,
    unsigned short*       __restrict__ out_bf16,
    int D,
    float eps
) {
    __shared__ float s_wsum[8];
    const int tok = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float p0 = pre_mix[tok * 4 + 0];
    const float p1 = pre_mix[tok * 4 + 1];
    const float p2 = pre_mix[tok * 4 + 2];
    const float p3 = pre_mix[tok * 4 + 3];
    const unsigned short* x0 = x_hc + (size_t)tok * 4 * D;
    const unsigned short* x1 = x0 + D;
    const unsigned short* x2 = x1 + D;
    const unsigned short* x3 = x2 + D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = p0 * bf16_to_f32(x0[d]) + p1 * bf16_to_f32(x1[d])
                + p2 * bf16_to_f32(x2[d]) + p3 * bf16_to_f32(x3[d]);
        float vb = bf16_to_f32(f32_to_bf16(v));
        ss += vb * vb;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_wsum[warp_id] = ss;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_wsum[w];
    float rstd = rsqrtf(tot / (float)D + eps);

    unsigned short* o = out_bf16 + (size_t)tok * D;
    for (int d = tid; d < D; d += 256) {
        float v = p0 * bf16_to_f32(x0[d]) + p1 * bf16_to_f32(x1[d])
                + p2 * bf16_to_f32(x2[d]) + p3 * bf16_to_f32(x3[d]);
        float vb = bf16_to_f32(f32_to_bf16(v));
        o[d] = f32_to_bf16(vb * rstd * bf16_to_f32(norm_w[d]));
    }
}

extern "C" __global__ void hc_post_bf16(
    const unsigned short* __restrict__ x_sub,
    const unsigned short* __restrict__ res_hc,
    const float*          __restrict__ post,
    const float*          __restrict__ comb,
    unsigned short*       __restrict__ out_hc,
    int D
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int tok = blockIdx.y;
    if (d >= D) return;

    const float xv = bf16_to_f32(x_sub[(size_t)tok * D + d]);
    const unsigned short* rbase = res_hc + (size_t)tok * 4 * D;
    const float r0 = bf16_to_f32(rbase[0 * D + d]);
    const float r1 = bf16_to_f32(rbase[1 * D + d]);
    const float r2 = bf16_to_f32(rbase[2 * D + d]);
    const float r3 = bf16_to_f32(rbase[3 * D + d]);
    const float* p = post + tok * 4;
    const float* C = comb + tok * 16;
    unsigned short* obase = out_hc + (size_t)tok * 4 * D;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float y = p[j] * xv + C[0 * 4 + j] * r0 + C[1 * 4 + j] * r1 + C[2 * 4 + j] * r2 + C[3 * 4 + j] * r3;
        obase[j * D + d] = f32_to_bf16(y);
    }
}

// =========================================================================
// Kernel 6: Single-Launch KV RMSNorm + RoPE(64) + 1x32 MXFP8 act_quant + Store (S=1..8, D=512!)
// Grid: (S, 1, 1), Block: (512, 1, 1) -> 16 warps, 1 warp = exact 32-elem act_quant block!
// =========================================================================
extern "C" __global__ void kv_norm_rope_aq_store_d512(
    const unsigned short* __restrict__ kv_raw,    // [S, 512] bf16
    const unsigned short* __restrict__ norm_w,    // [512] bf16
    const float*          __restrict__ freqs_cs,  // [S, 32, 2] f32
    unsigned short*       __restrict__ cache_row, // [S, 512] bf16 (target ring slot or staging buf)
    float eps
) {
    __shared__ float s_wsum[16];
    const int tok = blockIdx.x;
    const int d = threadIdx.x;        // 0..511
    const int warp_id = d >> 5;       // 0..15
    const int lane = d & 31;

    float v_in = bf16_to_f32(kv_raw[(size_t)tok * 512 + d]);
    float ss = warp_reduce_sum(v_in * v_in);
    if (lane == 0) s_wsum[warp_id] = ss;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) tot += s_wsum[w];
    float rstd = rsqrtf(tot * (1.0f / 512.0f) + eps);
    float v = bf16_to_f32(f32_to_bf16(v_in * rstd * bf16_to_f32(norm_w[d])));

    if (d >= 448) {
        int pair = (d - 448) >> 1;
        const float* fcs = freqs_cs + (size_t)tok * 64;
        float c = fcs[pair * 2];
        float s = fcs[pair * 2 + 1];
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float rot = ((d & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        v = bf16_to_f32(f32_to_bf16(rot));
    }

    float vq = warp_aq_fp8_e8m0(v);
    cache_row[(size_t)tok * 512 + d] = f32_to_bf16(vq);
}

// =========================================================================
// Kernel 7b: Multi-Query (S=1..8) Zero-Cat Dual-KV Sparse Attention + InvRoPE + AQ!
// Handles BOTH Main Causal Verify (is_causal=1, uncommitted new_kv) AND DSpark Draft (is_causal=0)!
// Grid: (H, S, 1), Block: (512, 1, 1), SMEM: (512 + win_cap + S + max_cmp) * 4 bytes
// =========================================================================
extern "C" __global__ void sparse_attn_multi_invrope_aq_d512(
    const unsigned short* __restrict__ q_bf16,    // [S, H, 512]
    const unsigned short* __restrict__ win_kv,    // [win_cap, 512]
    const unsigned short* __restrict__ new_kv,    // [S, 512]
    const unsigned short* __restrict__ cmp_kv,    // [cmp_cap, 512] (nullable)
    const int*            __restrict__ cmp_idxs,  // [S, max_cmp] (nullable -> contiguous causal!)
    const float*          __restrict__ attn_sink, // [H]
    const float*          __restrict__ freqs_cs,  // [S, 32, 2]
    unsigned short*       __restrict__ out_bf16,  // [S, H, 512]
    float scale,
    int H,
    int win_cap,
    int start_pos,
    int S,
    int is_causal,
    int compress_ratio,
    int max_cmp
) {
    extern __shared__ float smem_m[];
    float* s_q = smem_m;
    float* s_p = smem_m + 512;
    __shared__ float s_wmax[16];
    __shared__ float s_wsum[16];

    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    int win_start, n_old, n_new, n_cmp_s;
    if (is_causal) {
        int p_q = start_pos + s;
        win_start = (p_q + 1 > win_cap) ? (p_q + 1 - win_cap) : 0;
        n_old = (start_pos > win_start) ? (start_pos - win_start) : 0;
        n_new = s + 1;
        if (max_cmp == 0 || compress_ratio == 0) {
            n_cmp_s = 0;
        } else if (cmp_idxs == nullptr) {
            n_cmp_s = (p_q + 1) / compress_ratio;
        } else {
            n_cmp_s = max_cmp;
        }
    } else {
        // DSpark bidirectional draft block: start_pos holds total valid window entries (new_pos)
        win_start = 0;
        n_old = (start_pos < win_cap) ? start_pos : win_cap;
        n_new = S;
        n_cmp_s = 0;
    }
    const int n_wn = n_old + n_new;
    const int n_tot = n_wn + n_cmp_s;
    const int* my_cidx = (cmp_idxs != nullptr && n_cmp_s > 0) ? (cmp_idxs + (size_t)s * max_cmp) : nullptr;

    const unsigned short* q_ptr = q_bf16 + ((size_t)s * H + h) * 512;
    s_q[tid] = bf16_to_f32(q_ptr[tid]);
    __syncthreads();

    float local_max = -1e30f;
    for (int k = warp_id; k < n_tot; k += 16) {
        const unsigned short* kv_row;
        if (k < n_old) {
            int slot = (win_start + k) % win_cap;
            kv_row = win_kv + (size_t)slot * 512;
        } else if (k < n_wn) {
            kv_row = new_kv + (size_t)(k - n_old) * 512;
        } else {
            int kc = k - n_wn;
            int cidx = (my_cidx != nullptr) ? my_cidx[kc] : kc;
            if (cidx < 0) {
                if (lane == 0) s_p[k] = -1e30f;
                continue;
            }
            kv_row = cmp_kv + (size_t)cidx * 512;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int d = lane + i * 32;
            dot += s_q[d] * bf16_to_f32(kv_row[d]);
        }
        dot = warp_reduce_sum(dot) * scale;
        if (lane == 0) {
            s_p[k] = dot;
            local_max = fmaxf(local_max, dot);
        }
    }
    if (lane == 0) s_wmax[warp_id] = local_max;
    __syncthreads();

    float m = attn_sink[h];
    #pragma unroll
    for (int w = 0; w < 16; ++w) m = fmaxf(m, s_wmax[w]);

    float psum = 0.0f;
    for (int k = tid; k < n_tot; k += 512) {
        int valid = (k < n_wn) || (my_cidx == nullptr) || (my_cidx[k - n_wn] >= 0);
        float v = valid ? expf(s_p[k] - m) : 0.0f;
        s_p[k] = v;
        psum += v;
    }
    psum = warp_reduce_sum(psum);
    if (lane == 0) s_wsum[warp_id] = psum;
    __syncthreads();

    float denom = expf(attn_sink[h] - m);
    #pragma unroll
    for (int w = 0; w < 16; ++w) denom += s_wsum[w];
    float inv_denom = 1.0f / denom;

    float acc = 0.0f;
    for (int k = 0; k < n_old; ++k) {
        int slot = (win_start + k) % win_cap;
        acc += (s_p[k] * inv_denom) * bf16_to_f32(win_kv[(size_t)slot * 512 + tid]);
    }
    for (int k = 0; k < n_new; ++k) {
        acc += (s_p[n_old + k] * inv_denom) * bf16_to_f32(new_kv[(size_t)k * 512 + tid]);
    }
    for (int kc = 0; kc < n_cmp_s; ++kc) {
        int cidx = (my_cidx != nullptr) ? my_cidx[kc] : kc;
        if (cidx < 0) continue;
        acc += (s_p[n_wn + kc] * inv_denom) * bf16_to_f32(cmp_kv[(size_t)cidx * 512 + tid]);
    }

    float v = bf16_to_f32(f32_to_bf16(acc));
    if (tid >= 448) {
        int pair = (tid - 448) >> 1;
        const float* fcs = freqs_cs + (size_t)s * 64;
        float c = fcs[pair * 2];
        float si = -fcs[pair * 2 + 1];
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float rot = ((tid & 1) == 0) ? (v * c - partner * si) : (partner * si + v * c);
        v = bf16_to_f32(f32_to_bf16(rot));
    }
    float vq = warp_aq_fp8_e8m0(v);
    out_bf16[((size_t)s * H + h) * 512 + tid] = f32_to_bf16(vq);
}

// =========================================================================
// Kernel 7: Zero-Cat Dual-KV Sparse Attention + Fused Inverse-RoPE + Fused 1x32 act_quant!
// Grid: (H, 1, 1), Block: (512, 1, 1) -> 16 warps per head!
// Directly reads `win_kv[0..n_win-1]` AND `cmp_kv[cmp_idxs[k]]` (or `cmp_kv[0..n_cmp-1]` if cmp_idxs==null)!
// Dynamic SMEM: (512 + n_win + n_cmp) * 4 bytes (<= 6 KB!)
// =========================================================================
extern "C" __global__ void sparse_attn_dual_invrope_aq_d512(
    const unsigned short* __restrict__ q_bf16,    // [H, 512]
    const unsigned short* __restrict__ win_kv,    // [win_cap, 512]
    const unsigned short* __restrict__ cmp_kv,    // [cmp_cap, 512] (nullable if n_cmp==0)
    const int*            __restrict__ cmp_idxs,  // [n_cmp] raw indices into cmp_kv (nullable -> 0..n_cmp-1!)
    const float*          __restrict__ attn_sink, // [H]
    const float*          __restrict__ freqs_cs,  // [32, 2] f32 for inverse RoPE!
    unsigned short*       __restrict__ out_bf16,  // [H, 512]
    float scale,
    int n_win,
    int n_cmp
) {
    extern __shared__ float smem[];
    float* s_q = smem;               // [512]
    float* s_p = smem + 512;         // [n_win + n_cmp]
    __shared__ float s_wmax[16];
    __shared__ float s_wsum[16];

    const int h = blockIdx.x;
    const int tid = threadIdx.x;     // 0..511
    const int warp_id = tid >> 5;    // 0..15
    const int lane = tid & 31;
    const int n_tot = n_win + n_cmp;

    const unsigned short* q_ptr = q_bf16 + (size_t)h * 512;
    s_q[tid] = bf16_to_f32(q_ptr[tid]);
    __syncthreads();

    // Step 1: Dot products (16 warps process 16 keys in parallel!)
    float local_max = -1e30f;
    for (int k = warp_id; k < n_tot; k += 16) {
        const unsigned short* kv_row;
        if (k < n_win) {
            kv_row = win_kv + (size_t)k * 512;
        } else {
            int cidx = (cmp_idxs != nullptr) ? cmp_idxs[k - n_win] : (k - n_win);
            if (cidx < 0) {
                if (lane == 0) s_p[k] = -1e30f;
                continue;
            }
            kv_row = cmp_kv + (size_t)cidx * 512;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int d = lane + i * 32;
            dot += s_q[d] * bf16_to_f32(kv_row[d]);
        }
        dot = warp_reduce_sum(dot) * scale;
        if (lane == 0) {
            s_p[k] = dot;
            local_max = fmaxf(local_max, dot);
        }
    }
    if (lane == 0) s_wmax[warp_id] = local_max;
    __syncthreads();

    // Step 2: Global max + attn_sink[h]
    float m = attn_sink[h];
    #pragma unroll
    for (int w = 0; w < 16; ++w) m = fmaxf(m, s_wmax[w]);

    // Step 3: Exp & sum
    float psum = 0.0f;
    for (int k = tid; k < n_tot; k += 512) {
        int valid = (k < n_win) || (cmp_idxs == nullptr) || (cmp_idxs[k - n_win] >= 0);
        float v = valid ? expf(s_p[k] - m) : 0.0f;
        s_p[k] = v;
        psum += v;
    }
    psum = warp_reduce_sum(psum);
    if (lane == 0) s_wsum[warp_id] = psum;
    __syncthreads();

    float denom = expf(attn_sink[h] - m);
    #pragma unroll
    for (int w = 0; w < 16; ++w) denom += s_wsum[w];
    float inv_denom = 1.0f / denom;

    // Step 4: Value weighted sum (thread `tid` owns exact dim `tid`!)
    float acc = 0.0f;
    for (int k = 0; k < n_win; ++k) {
        acc += (s_p[k] * inv_denom) * bf16_to_f32(win_kv[(size_t)k * 512 + tid]);
    }
    for (int kc = 0; kc < n_cmp; ++kc) {
        int cidx = (cmp_idxs != nullptr) ? cmp_idxs[kc] : kc;
        if (cidx < 0) continue;
        acc += (s_p[n_win + kc] * inv_denom) * bf16_to_f32(cmp_kv[(size_t)cidx * 512 + tid]);
    }
    // Match model.py: sparse_attn -> bf16, inverse RoPE -> bf16, 1x32 MXFP8 act_quant -> bf16!
    float v = bf16_to_f32(f32_to_bf16(acc));
    if (tid >= 448) {
        int pair = (tid - 448) >> 1;
        float c = freqs_cs[pair * 2];
        float s = -freqs_cs[pair * 2 + 1]; // inverse = conjugate!
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float rot = ((tid & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        v = bf16_to_f32(f32_to_bf16(rot));
    }
    float vq = warp_aq_fp8_e8m0(v);
    out_bf16[(size_t)h * 512 + tid] = f32_to_bf16(vq);
}

// =========================================================================
// Kernel 8: Single-Launch Long-Context Indexer Scoring (S=1, T > 512)
// Grid: (ceil(T / 8), 1, 1), Block: (256, 1, 1) -> 8 warps, 1 warp per compressed position t!
// =========================================================================
extern "C" __global__ void indexer_score_decode(
    const unsigned short* __restrict__ q_bf16,    // [H_loc, 128]
    const unsigned short* __restrict__ k_bf16,    // [T, 128]
    const float*          __restrict__ weights,   // [H_loc] (already scaled!)
    float*                __restrict__ scores,    // [T]
    int H_loc,
    int T
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int t = blockIdx.x * 8 + warp_id;
    if (t >= T) return;

    const unsigned short* kr = k_bf16 + (size_t)t * 128;
    float k0 = bf16_to_f32(kr[lane +  0]);
    float k1 = bf16_to_f32(kr[lane + 32]);
    float k2 = bf16_to_f32(kr[lane + 64]);
    float k3 = bf16_to_f32(kr[lane + 96]);

    float total = 0.0f;
    for (int h = 0; h < H_loc; ++h) {
        const unsigned short* qr = q_bf16 + (size_t)h * 128;
        float dot = bf16_to_f32(qr[lane +  0]) * k0
                  + bf16_to_f32(qr[lane + 32]) * k1
                  + bf16_to_f32(qr[lane + 64]) * k2
                  + bf16_to_f32(qr[lane + 96]) * k3;
        dot = warp_reduce_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            total += dot * weights[h];
        }
    }
    if (lane == 0) scores[t] = total;
}

// =========================================================================
// Kernel 9 & 10: Fused Engram 1.0625b Decode+FWHT256 + Fused Engram Gate+Inject!
// =========================================================================
extern "C" __global__ void engram_decode_fwht256_bf16(
    const unsigned char*  __restrict__ q_u8,   // [N_rows, 32]
    const unsigned short* __restrict__ d_f16,  // [N_rows]
    const float*          __restrict__ e8_lut, // [256, 8] f32
    unsigned short*       __restrict__ out_bf16// [N_rows, 256]
) {
    __shared__ float s[256];
    const int row = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int sub = tid >> 3;    // 0..31
    const int c   = tid & 7;     // 0..7
    unsigned int code = q_u8[row * 32 + sub];
    float d = f16_to_f32(d_f16[row]);
    s[tid] = e8_lut[code * 8 + c] * d;
    __syncthreads();
    #pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        if (tid < 128) {
            int pos = ((tid & ~(stride - 1)) << 1) + (tid & (stride - 1));
            float a = s[pos];
            float b = s[pos + stride];
            s[pos] = a + b;
            s[pos + stride] = a - b;
        }
        __syncthreads();
    }
    out_bf16[row * 256 + tid] = f32_to_bf16(s[tid] * 0.0625f);
}

extern "C" __global__ void engram_gate_inject_bf16(
    const unsigned short* __restrict__ h_in,     // [S, 4, 5120] bf16
    const unsigned short* __restrict__ kv_bf16,  // [S, 25600] bf16 (4*5120 key + 5120 val per tok)
    const float*          __restrict__ qk_w,     // [4, 5120] f32 (precomputed q_weight * k_weight)
    unsigned short*       __restrict__ h_out,    // [S, 4, 5120] bf16
    int D,
    float eps
) {
    __shared__ float s_h2[8], s_k2[8], s_dot[8];
    const int hc  = blockIdx.x;  // 0..3
    const int tok = blockIdx.y;  // 0..S-1
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const unsigned short* hr = h_in + ((size_t)tok * 4 + hc) * D;
    const unsigned short* kr = kv_bf16 + ((size_t)tok * 5 + hc) * D;
    const unsigned short* vr = kv_bf16 + ((size_t)tok * 5 + 4) * D;
    const float* wr = qk_w + (size_t)hc * D;

    float sh2 = 0.0f, sk2 = 0.0f, sdot = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float hv = bf16_to_f32(hr[d]);
        float kv = bf16_to_f32(kr[d]);
        sh2 += hv * hv;
        sk2 += kv * kv;
        sdot += hv * wr[d] * kv;
    }
    sh2 = warp_reduce_sum(sh2);
    sk2 = warp_reduce_sum(sk2);
    sdot = warp_reduce_sum(sdot);
    if (lane == 0) { s_h2[warp_id] = sh2; s_k2[warp_id] = sk2; s_dot[warp_id] = sdot; }
    __syncthreads();

    float th2 = 0.0f, tk2 = 0.0f, tdot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) { th2 += s_h2[w]; tk2 += s_k2[w]; tdot += s_dot[w]; }
    float invD = 1.0f / (float)D;
    float rstd = rsqrtf(th2 * invD + eps) * rsqrtf(tk2 * invD + eps);
    float dot = tdot * rstd * rsqrtf((float)D);
    float signed_sq = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
    float gate = 1.0f / (1.0f + expf(-signed_sq));

    unsigned short* ho = h_out + ((size_t)tok * 4 + hc) * D;
    for (int d = tid; d < D; d += 256) {
        ho[d] = f32_to_bf16(bf16_to_f32(hr[d]) + gate * bf16_to_f32(vr[d]));
    }
}

// =========================================================================
// Remaining utility kernels (RMSNorm, RoPE, AQ, FP4-AQ, FWHT256, SwiGLU)
// =========================================================================
extern "C" __global__ void rmsnorm_bf16(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short*       __restrict__ out,
    int D,
    float eps
) {
    __shared__ float s_wsum[8];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned short* xr = x + (size_t)row * D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = bf16_to_f32(xr[d]);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) s_wsum[warp_id] = ss;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w_i = 0; w_i < 8; ++w_i) tot += s_wsum[w_i];
    float rstd = rsqrtf(tot / (float)D + eps);

    unsigned short* orow = out + (size_t)row * D;
    for (int d = tid; d < D; d += 256) {
        orow[d] = f32_to_bf16(bf16_to_f32(xr[d]) * rstd * bf16_to_f32(w[d]));
    }
}

extern "C" __global__ void rope_tail_inplace_bf16(
    unsigned short* __restrict__ data,
    const float*    __restrict__ freqs_cos_sin,
    int stride,
    int rd,
    int inverse,
    int vecs_per_tok
) {
    const int vec = blockIdx.x;
    const int i = threadIdx.x;
    if (i * 2 >= rd) return;
    const int tok = vec / vecs_per_tok;
    const float* fcs = freqs_cos_sin + (size_t)tok * rd;
    unsigned short* ptr = data + (size_t)vec * stride + (stride - rd) + i * 2;
    float re = bf16_to_f32(ptr[0]);
    float im = bf16_to_f32(ptr[1]);
    float c = fcs[i * 2];
    float s = fcs[i * 2 + 1];
    if (inverse) s = -s;
    ptr[0] = f32_to_bf16(re * c - im * s);
    ptr[1] = f32_to_bf16(re * s + im * c);
}

extern "C" __global__ void act_quant_inplace_bf16(unsigned short* __restrict__ data, int n_blocks) {
    const int blk = blockIdx.x;
    if (blk >= n_blocks) return;
    const int idx = blk * 32 + threadIdx.x;
    float v = bf16_to_f32(data[idx]);
    data[idx] = f32_to_bf16(warp_aq_fp8_e8m0(v));
}

extern "C" __global__ void fp4_act_quant_inplace_bf16(
    unsigned short* __restrict__ data, int n_blocks, int blk_sz, int is_e4m3_scale
) {
    const int blk = blockIdx.x;
    if (blk >= n_blocks) return;
    const int lane = threadIdx.x;
    float v = (lane < blk_sz) ? bf16_to_f32(data[blk * blk_sz + lane]) : 0.0f;
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float s;
    if (is_e4m3_scale) {
        amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        s = round_fp8_e4m3fn(amax * (1.0f / 6.0f));
    } else {
        amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
        unsigned int bits = __float_as_uint(amax * (1.0f / 6.0f));
        unsigned int exp_u = (bits >> 23) & 0xFFu;
        unsigned int man_u = bits & 0x7FFFFFu;
        s = __uint_as_float((exp_u + (man_u != 0u ? 1u : 0u)) << 23);
    }
    if (lane < blk_sz) {
        data[blk * blk_sz + lane] = f32_to_bf16(round_fp4_e2m1(v / s) * s);
    }
}

extern "C" __global__ void fwht256_bf16(const unsigned short* __restrict__ x_in, unsigned short* __restrict__ x_out) {
    __shared__ float s[256];
    const int tid = threadIdx.x;
    const int base = blockIdx.x * 256;
    s[tid] = bf16_to_f32(x_in[base + tid]);
    __syncthreads();
    #pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        if (tid < 128) {
            int pos = ((tid & ~(stride - 1)) << 1) + (tid & (stride - 1));
            float a = s[pos], b = s[pos + stride];
            s[pos] = a + b; s[pos + stride] = a - b;
        }
        __syncthreads();
    }
    x_out[base + tid] = f32_to_bf16(s[tid] * 0.0625f);
}

extern "C" __global__ void swiglu_clamp_fwht256_f32(
    const float* __restrict__ gate, const float* __restrict__ up,
    const float* __restrict__ w_table, unsigned short* __restrict__ out_bf16,
    float limit, int do_fwht, unsigned long long w_idx_packed
) {
    __shared__ float s[256];
    const int tid = threadIdx.x;
    const int tok = blockIdx.y;
    const int M = gridDim.x * 256;
    const int idx = tok * M + blockIdx.x * 256 + tid;
    float g = gate[idx], u = up[idx];
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    float h = (g / (1.0f + expf(-g))) * u;
    if (w_table != nullptr) {
        int wi = (w_idx_packed == 0xFFFFFFFFFFFFFFFFULL) ? tok : (int)((w_idx_packed >> (tok * 8)) & 0xFFu);
        h *= w_table[wi];
    }
    if (!do_fwht) { out_bf16[idx] = f32_to_bf16(h); return; }
    s[tid] = h;
    __syncthreads();
    #pragma unroll
    for (int stride = 1; stride < 256; stride <<= 1) {
        if (tid < 128) {
            int pos = ((tid & ~(stride - 1)) << 1) + (tid & (stride - 1));
            float a = s[pos], b = s[pos + stride];
            s[pos] = a + b; s[pos + stride] = a - b;
        }
        __syncthreads();
    }
    out_bf16[idx] = f32_to_bf16(s[tid] * 0.0625f);
}

extern "C" __global__ void swiglu_clamp_bf16(
    const unsigned short* __restrict__ gate, const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out_bf16, float limit, int N
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= N) return;
    float g = bf16_to_f32(gate[idx]), u = bf16_to_f32(up[idx]);
    if (limit > 0.0f) {
        if (g > limit) g = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    out_bf16[idx] = f32_to_bf16((g / (1.0f + expf(-g))) * u);
}

// =========================================================================
// v8 Kernel 11: Vectorized uint4 1-Shot Zero-Copy Mapped-SHM BF16 AllReduce!
// 8x fewer PCIe transactions (~9-12 ms for 80x [6, 5120] across 8 PCIe GPUs!)
// 100% CUDA Graph safe via GPU-side monotonic `d_seq` counter + 4 ping-pong slots!
// Grid: (1, 1, 1), Block: (512, 1, 1), N must be multiple of 8!
// =========================================================================
__device__ __forceinline__ uint4 pack8_bf16_from_f32(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7
) {
    uint4 p;
    p.x = (unsigned int)f32_to_bf16(a0) | (((unsigned int)f32_to_bf16(a1)) << 16);
    p.y = (unsigned int)f32_to_bf16(a2) | (((unsigned int)f32_to_bf16(a3)) << 16);
    p.z = (unsigned int)f32_to_bf16(a4) | (((unsigned int)f32_to_bf16(a5)) << 16);
    p.w = (unsigned int)f32_to_bf16(a6) | (((unsigned int)f32_to_bf16(a7)) << 16);
    return p;
}

__device__ __forceinline__ void st_wt_u4(uint4* addr, const uint4& v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint4 ld_cv_u4(const uint4* addr) {
    uint4 v;
    asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void st_wt_u32(unsigned int* addr, unsigned int v) {
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned int ld_cv_u32(const unsigned int* addr) {
    unsigned int v;
    asm volatile("ld.global.cv.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_sys_u32(unsigned int* addr, unsigned int v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ unsigned int ld_acq_sys_u32(const unsigned int* addr) {
    unsigned int v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(addr) : "memory");
    return v;
}

extern "C" __global__ void shm_allreduce_bf16_vec(
    const float*          __restrict__ in_f32,     // [N] f32 (nullable if in_bf16 != null)
    const unsigned short* __restrict__ in_bf16,    // [N] bf16 (nullable)
    unsigned short*       __restrict__ out_bf16,   // [N] bf16
    unsigned short*       __restrict__ shm_data,   // [4, 8, 40960] mapped host bf16
    unsigned int*                      shm_flags,  // [4, 8] mapped host u32
    unsigned int*         __restrict__ d_seq,      // [1] GPU-side monotonic counter (init=1)
    int rank,
    int world_size,
    int N
) {
    const int tid = threadIdx.x;
    const unsigned int seq = *d_seq;
    const unsigned int slot = seq & 3u;
    const int n_u4 = N >> 3;
    const size_t STRIDE_U4 = 40960 >> 3; // 5120 uint4 = 80 KB
    uint4* shm_u4 = reinterpret_cast<uint4*>(shm_data);
    uint4* my_dst = shm_u4 + ((size_t)slot * 8 + rank) * STRIDE_U4;

    if (in_f32 != nullptr) {
        const float4* src_f4 = reinterpret_cast<const float4*>(in_f32);
        for (int i = tid; i < n_u4; i += 512) {
            float4 a = src_f4[i * 2 + 0];
            float4 b = src_f4[i * 2 + 1];
            st_wt_u4(&my_dst[i], pack8_bf16_from_f32(a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w));
        }
    } else {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(in_bf16);
        for (int i = tid; i < n_u4; i += 512) {
            st_wt_u4(&my_dst[i], src_u4[i]);
        }
    }
    // Every writing thread drains its own PCIe writes before CTA sync!
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        // Non-posted PCIe read-back strictly flushes ALL prior posted writes at the Root Complex!
        unsigned int flush_v = ld_cv_u32(reinterpret_cast<unsigned int*>(&my_dst[n_u4 - 1]));
        st_rel_sys_u32(&shm_flags[slot * 8 + rank], seq + (flush_v & 0u));
        for (int r = 0; r < world_size; ++r) {
            while (ld_acq_sys_u32(&shm_flags[slot * 8 + r]) < seq) {}
        }
    }
    __syncthreads();

    const uint4* base = shm_u4 + (size_t)slot * 8 * STRIDE_U4;
    uint4* dst_u4 = reinterpret_cast<uint4*>(out_bf16);
    for (int i = tid; i < n_u4; i += 512) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < world_size) {
                uint4 p = ld_cv_u4(&base[(size_t)r * STRIDE_U4 + i]);
                s0 += bf16_to_f32(p.x & 0xFFFFu); s1 += bf16_to_f32(p.x >> 16);
                s2 += bf16_to_f32(p.y & 0xFFFFu); s3 += bf16_to_f32(p.y >> 16);
                s4 += bf16_to_f32(p.z & 0xFFFFu); s5 += bf16_to_f32(p.z >> 16);
                s6 += bf16_to_f32(p.w & 0xFFFFu); s7 += bf16_to_f32(p.w >> 16);
            }
        }
        dst_u4[i] = pack8_bf16_from_f32(s0, s1, s2, s3, s4, s5, s6, s7);
    }
    __syncthreads();
    if (tid == 0) *d_seq = seq + 1u;
}

// =========================================================================
// v8 Kernel 12: Local BF16 Argmax (+ optional Markov bias) + 1-Shot SHM Global Argmax!
// Zero NCCL, 100% CUDA Graph safe for BOTH Main verify (S=6) and 5-step Markov loop!
// =========================================================================
extern "C" __global__ void local_argmax_bf16(
    const unsigned short* __restrict__ logits_a, // [S, V_part] bf16
    const unsigned short* __restrict__ logits_b, // [V_part] bf16 (nullable Markov bias)
    float*                __restrict__ out_val,  // [S] f32
    int*                  __restrict__ out_idx,  // [S] i32 (global token id = local + v_off)
    int V_part,
    int v_off
) {
    __shared__ float s_val[16];
    __shared__ int   s_idx[16];
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const unsigned short* row = logits_a + (size_t)s * V_part;

    float best_v = -1e30f;
    int best_i = 0;
    for (int i = tid; i < V_part; i += 512) {
        float v = bf16_to_f32(row[i]);
        if (logits_b != nullptr) v += bf16_to_f32(logits_b[i]);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_val[warp_id] = best_v; s_idx[warp_id] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float gv = s_val[0];
        int gi = s_idx[0];
        for (int w = 1; w < 16; ++w) {
            if (s_val[w] > gv || (s_val[w] == gv && s_idx[w] < gi)) { gv = s_val[w]; gi = s_idx[w]; }
        }
        out_val[s] = gv;
        out_idx[s] = gi + v_off;
    }
}

extern "C" __global__ void shm_reduce_argmax(
    const float*           __restrict__ loc_val,   // [S] f32
    const int*             __restrict__ loc_idx,   // [S] i32
    long long*             __restrict__ out_ids,   // [S] i64 (writes out_ids[out_offset + s])
    long long*             __restrict__ mirror_id, // nullable [1] i64 (writes out_ids[0] for Markov chaining!)
    unsigned short*        __restrict__ shm_data,  // unused (uses dedicated region inside shm_flags+256!)
    unsigned int*                       shm_flags, // [4, 8] flags at [0..31], argmax data at [256 + (slot*8+r)*16]
    unsigned int*          __restrict__ d_seq,
    int rank,
    int world_size,
    int S,
    int out_offset
) {
    if (threadIdx.x != 0) return;
    const unsigned int seq = *d_seq;
    const unsigned int slot = seq & 3u;
    unsigned int* am_base = shm_flags + 256; // dedicated 2 KB region, NEVER aliased with BF16 shm_data!
    unsigned int* my_dst = am_base + ((size_t)slot * 8 + rank) * 16;

    for (int s = 0; s < S; ++s) {
        st_wt_u32(&my_dst[s * 2 + 0], __float_as_uint(loc_val[s]));
        st_wt_u32(&my_dst[s * 2 + 1], (unsigned int)loc_idx[s]);
    }
    __threadfence_system();
    // Strict PCIe read-back flush before releasing flag!
    unsigned int flush_v = ld_cv_u32(&my_dst[(S - 1) * 2 + 1]);
    st_rel_sys_u32(&shm_flags[slot * 8 + rank], seq + (flush_v & 0u));
    for (int r = 0; r < world_size; ++r) {
        while (ld_acq_sys_u32(&shm_flags[slot * 8 + r]) < seq) {}
    }

    const unsigned int* base = am_base + (size_t)slot * 8 * 16;
    for (int s = 0; s < S; ++s) {
        float bv = -1e30f;
        int bi = 0;
        for (int r = 0; r < world_size; ++r) {
            const unsigned int* rp = base + (size_t)r * 16;
            float rv = __uint_as_float(ld_cv_u32(&rp[s * 2 + 0]));
            int   ri = (int)ld_cv_u32(&rp[s * 2 + 1]);
            if (rv > bv || (rv == bv && ri < bi)) { bv = rv; bi = ri; }
        }
        out_ids[out_offset + s] = (long long)bi;
        if (s == 0 && mirror_id != nullptr) mirror_id[0] = (long long)bi;
    }
    *d_seq = seq + 1u;
}

// =========================================================================
// v8 Kernel 13: Zero-Sync GPU-Driven Fused E8S 2.125-bit MoE (3 fixed-grid launches!)
//   13a: `moe_build_worklist`: reads gate_ids on GPU, builds compact local expert list!
//   13b: `e8s_2bit_moe_gate_up_swiglu_fwht`: FUSED w1 + w3 + SwiGLU + clamp + weight + FWHT_256!
//   13c: `e8s_2bit_moe_down_accum`: FUSED w2 for ALL active local experts (1x s_abs load, 0 atomics!)
// Works identically on VRAM and Zero-Copy PCIe DMA pointers, 100% CUDA Graph compatible!
// =========================================================================
extern "C" __global__ void moe_build_worklist(
    const int*          __restrict__ gate_ids,    // [S, topk]
    int*                __restrict__ d_n_uniq,    // [1]
    int*                __restrict__ d_loc_id,    // [48]
    int*                __restrict__ d_n_act,     // [48]
    unsigned int*       __restrict__ d_in_packed, // [48]
    unsigned long long* __restrict__ d_w_packed,  // [48]
    int S,
    int topk,
    int st_e,
    int en_e
) {
    if (threadIdx.x != 0) return;
    int map_slot[48];
    #pragma unroll
    for (int i = 0; i < 48; ++i) map_slot[i] = -1;
    int n_u = 0;
    for (int t = 0; t < S; ++t) {
        for (int k = 0; k < topk; ++k) {
            int gid = gate_ids[t * topk + k];
            if (gid >= st_e && gid < en_e) {
                int loc = gid - st_e;
                int u = map_slot[loc];
                if (u < 0) {
                    u = n_u++;
                    map_slot[loc] = u;
                    d_loc_id[u] = loc;
                    d_n_act[u] = 0;
                    d_in_packed[u] = 0u;
                    d_w_packed[u] = 0ULL;
                }
                int m = d_n_act[u];
                if (m < 8) {
                    d_n_act[u] = m + 1;
                    d_in_packed[u] |= ((unsigned int)(t & 0xFu)) << (m * 4);
                    d_w_packed[u]  |= ((unsigned long long)((t * topk + k) & 0xFFu)) << (m * 8);
                }
            }
        }
    }
    d_n_uniq[0] = n_u;
}

__device__ __forceinline__ unsigned int get_u16_from_u4(const uint4& p, int idx) {
    unsigned int w = (idx < 4) ? ((idx < 2) ? p.x : p.y) : ((idx < 6) ? p.z : p.w);
    return (idx & 1) ? (w >> 16) : (w & 0xFFFFu);
}

extern "C" __global__ void e8s_2bit_moe_gate_up_swiglu_fwht(
    const unsigned short*     __restrict__ x_rot_bf16,  // [S, 5120] bf16
    const float*              __restrict__ gate_weights,// [S * topk] f32
    const unsigned long long* __restrict__ d_c1_w1,     // [n_local] ptrs
    const unsigned long long* __restrict__ d_sc_w1,     // [n_local] ptrs
    const float*              __restrict__ d_sg_w1,     // [n_local] f32
    const unsigned long long* __restrict__ d_c1_w3,     // [n_local] ptrs
    const unsigned long long* __restrict__ d_sc_w3,     // [n_local] ptrs
    const float*              __restrict__ d_sg_w3,     // [n_local] f32
    const uint2*              __restrict__ g_abs,       // [4096]
    const int*                __restrict__ d_n_uniq,    // [1]
    const int*                __restrict__ d_loc_id,    // [48]
    const int*                __restrict__ d_n_act,     // [48]
    const unsigned int*       __restrict__ d_in_packed, // [48]
    const unsigned long long* __restrict__ d_w_packed,  // [48]
    unsigned short*           __restrict__ h_rot_out,   // [48, 8, 2304] bf16
    float limit
) {
    const int n_uniq = d_n_uniq[0];
    if (blockIdx.y >= n_uniq) return;

    extern __shared__ unsigned char smem_moe_gu[];
    uint2*        s_abs   = reinterpret_cast<uint2*>(smem_moe_gu);
    float*        s_fp8   = reinterpret_cast<float*>(smem_moe_gu + 32768);
    unsigned int* s_h8    = reinterpret_cast<unsigned int*>(smem_moe_gu + 32768 + 1024);
    float*        s_shell = reinterpret_cast<float*>(smem_moe_gu + 32768 + 1024 + 64);
    float*        s_fwht  = reinterpret_cast<float*>(smem_moe_gu + 33920); // [8, 256] = 8192 bytes

    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) s_abs[i] = g_abs[i];
    s_fp8[tid] = c_fp8[tid];
    if (tid < 16) s_h8[tid] = c_h8[tid];
    if (tid < 13) s_shell[tid] = c_shell[tid];
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int K       = 5120;
    const int n_grp   = 80;
    const int n_c1    = 640;

    for (int u = blockIdx.y; u < n_uniq; u += gridDim.y) {
        const int loc = d_loc_id[u];
        const int B_tok = d_n_act[u];
        const unsigned int in_p = d_in_packed[u];
        const unsigned long long w_p = d_w_packed[u];
        const unsigned short* c1_1 = reinterpret_cast<const unsigned short*>(d_c1_w1[loc]);
        const unsigned char*  sc_1 = reinterpret_cast<const unsigned char*>(d_sc_w1[loc]);
        const float           sg_1 = d_sg_w1[loc];
        const unsigned short* c1_3 = reinterpret_cast<const unsigned short*>(d_c1_w3[loc]);
        const unsigned char*  sc_3 = reinterpret_cast<const unsigned char*>(d_sc_w3[loc]);
        const float           sg_3 = d_sg_w3[loc];

        int in_r[8];
        float wt[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            in_r[m] = (int)((in_p >> (m * 4)) & 0xFu);
            wt[m]   = (m < B_tok) ? gate_weights[(w_p >> (m * 8)) & 0xFFu] : 0.0f;
        }

        for (int r_off = 0; r_off < 32; ++r_off) {
            int local_r = warp_id * 32 + r_off;
            int row = blockIdx.x * 256 + local_r;
            const unsigned short* c1_row = c1_1 + (size_t)row * n_c1;
            const unsigned char*  s1_row = sc_1 + (size_t)row * n_grp;
            const unsigned short* c3_row = c1_3 + (size_t)row * n_c1;
            const unsigned char*  s3_row = sc_3 + (size_t)row * n_grp;

            float acc_g[8], acc_u[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

            for (int g = lane; g < n_grp; g += 32) {
                float scale1 = s_fp8[s1_row[g]] * sg_1;
                float scale3 = s_fp8[s3_row[g]] * sg_3;
                uint4 pk1 = reinterpret_cast<const uint4*>(c1_row)[g];
                uint4 pk3 = reinterpret_cast<const uint4*>(c3_row)[g];
                float gs1[8], gs3[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) { gs1[m] = 0.0f; gs3[m] = 0.0f; }

                #pragma unroll 1
                for (int sub = 0; sub < 8; ++sub) {
                    int x_off = (g << 6) + (sub << 3);
                    // Decode w1 sub-group
                    unsigned int code1 = get_u16_from_u4(pk1, sub);
                    uint2 ap1 = s_abs[code1 >> 4];
                    unsigned int hm1 = s_h8[code1 & 15u];
                    unsigned int lo1 = ap1.x, hi1 = ap1.y;
                    int a0 = lo1 & 0xFFu, a1 = (lo1 >> 8) & 0xFFu, a2 = (lo1 >> 16) & 0xFFu, a3 = (lo1 >> 24);
                    int a4 = hi1 & 0xFFu, a5 = (hi1 >> 8) & 0xFFu, a6 = (hi1 >> 16) & 0xFFu, a7 = (hi1 >> 24);
                    float sh1 = s_shell[(a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4 + a5*a5 + a6*a6 + a7*a7) >> 3];
                    float p0 = (((hm1     ) ^ (a0 >> 1)) & 1u) ? (float)a0 : -(float)a0;
                    float p1 = (((hm1 >> 1) ^ (a1 >> 1)) & 1u) ? (float)a1 : -(float)a1;
                    float p2 = (((hm1 >> 2) ^ (a2 >> 1)) & 1u) ? (float)a2 : -(float)a2;
                    float p3 = (((hm1 >> 3) ^ (a3 >> 1)) & 1u) ? (float)a3 : -(float)a3;
                    float p4 = (((hm1 >> 4) ^ (a4 >> 1)) & 1u) ? (float)a4 : -(float)a4;
                    float p5 = (((hm1 >> 5) ^ (a5 >> 1)) & 1u) ? (float)a5 : -(float)a5;
                    float p6 = (((hm1 >> 6) ^ (a6 >> 1)) & 1u) ? (float)a6 : -(float)a6;
                    float p7 = (((hm1 >> 7) ^ (a7 >> 1)) & 1u) ? (float)a7 : -(float)a7;

                    // Decode w3 sub-group
                    unsigned int code3 = get_u16_from_u4(pk3, sub);
                    uint2 ap3 = s_abs[code3 >> 4];
                    unsigned int hm3 = s_h8[code3 & 15u];
                    unsigned int lo3 = ap3.x, hi3 = ap3.y;
                    int b0 = lo3 & 0xFFu, b1 = (lo3 >> 8) & 0xFFu, b2 = (lo3 >> 16) & 0xFFu, b3 = (lo3 >> 24);
                    int b4 = hi3 & 0xFFu, b5 = (hi3 >> 8) & 0xFFu, b6 = (hi3 >> 16) & 0xFFu, b7 = (hi3 >> 24);
                    float sh3 = s_shell[(b0*b0 + b1*b1 + b2*b2 + b3*b3 + b4*b4 + b5*b5 + b6*b6 + b7*b7) >> 3];
                    float q0 = (((hm3     ) ^ (b0 >> 1)) & 1u) ? (float)b0 : -(float)b0;
                    float q1 = (((hm3 >> 1) ^ (b1 >> 1)) & 1u) ? (float)b1 : -(float)b1;
                    float q2 = (((hm3 >> 2) ^ (b2 >> 1)) & 1u) ? (float)b2 : -(float)b2;
                    float q3 = (((hm3 >> 3) ^ (b3 >> 1)) & 1u) ? (float)b3 : -(float)b3;
                    float q4 = (((hm3 >> 4) ^ (b4 >> 1)) & 1u) ? (float)b4 : -(float)b4;
                    float q5 = (((hm3 >> 5) ^ (b5 >> 1)) & 1u) ? (float)b5 : -(float)b5;
                    float q6 = (((hm3 >> 6) ^ (b6 >> 1)) & 1u) ? (float)b6 : -(float)b6;
                    float q7 = (((hm3 >> 7) ^ (b7 >> 1)) & 1u) ? (float)b7 : -(float)b7;

                    for (int m = 0; m < B_tok; ++m) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_rot_bf16 + (size_t)in_r[m] * K + x_off));
                        float x0 = bf16_to_f32(xv.x & 0xFFFFu), x1 = bf16_to_f32(xv.x >> 16);
                        float x2 = bf16_to_f32(xv.y & 0xFFFFu), x3 = bf16_to_f32(xv.y >> 16);
                        float x4 = bf16_to_f32(xv.z & 0xFFFFu), x5 = bf16_to_f32(xv.z >> 16);
                        float x6 = bf16_to_f32(xv.w & 0xFFFFu), x7 = bf16_to_f32(xv.w >> 16);
                        gs1[m] += (p0*x0 + p1*x1 + p2*x2 + p3*x3 + p4*x4 + p5*x5 + p6*x6 + p7*x7) * sh1;
                        gs3[m] += (q0*x0 + q1*x1 + q2*x2 + q3*x3 + q4*x4 + q5*x5 + q6*x6 + q7*x7) * sh3;
                    }
                }
                for (int m = 0; m < B_tok; ++m) {
                    acc_g[m] += gs1[m] * scale1;
                    acc_u[m] += gs3[m] * scale3;
                }
            }
            for (int m = 0; m < B_tok; ++m) {
                float gv = warp_reduce_sum(acc_g[m]);
                float uv = warp_reduce_sum(acc_u[m]);
                if (lane == 0) {
                    if (limit > 0.0f) {
                        if (gv > limit) gv = limit;
                        if (uv > limit) uv = limit;
                        if (uv < -limit) uv = -limit;
                    }
                    s_fwht[m * 256 + local_r] = (gv / (1.0f + expf(-gv))) * uv * wt[m];
                }
            }
        }
        __syncthreads();

        for (int m = 0; m < B_tok; ++m) {
            float* buf = s_fwht + m * 256;
            #pragma unroll
            for (int stride = 1; stride < 256; stride <<= 1) {
                if (tid < 128) {
                    int pos = ((tid & ~(stride - 1)) << 1) + (tid & (stride - 1));
                    float a = buf[pos], b = buf[pos + stride];
                    buf[pos] = a + b;
                    buf[pos + stride] = a - b;
                }
                __syncthreads();
            }
            h_rot_out[((size_t)u * 8 + m) * 2304 + blockIdx.x * 256 + tid] = f32_to_bf16(buf[tid] * 0.0625f);
            __syncthreads();
        }
    }
}

extern "C" __global__ void e8s_2bit_moe_down_accum(
    const unsigned short*     __restrict__ h_rot_in,    // [48, 8, 2304] bf16
    const unsigned long long* __restrict__ d_c1_w2,     // [n_local] ptrs
    const unsigned long long* __restrict__ d_sc_w2,     // [n_local] ptrs
    const float*              __restrict__ d_sg_w2,     // [n_local] f32
    const uint2*              __restrict__ g_abs,       // [4096]
    const int*                __restrict__ d_n_uniq,    // [1]
    const int*                __restrict__ d_loc_id,    // [48]
    const int*                __restrict__ d_n_act,     // [48]
    const unsigned int*       __restrict__ d_in_packed, // [48]
    float*                    __restrict__ y_f32,       // [S, 5120] f32 (accumulates +=!)
    int S
) {
    const int n_uniq = d_n_uniq[0];
    if (n_uniq == 0) return;

    extern __shared__ unsigned char smem_moe_dn[];
    uint2*        s_abs   = reinterpret_cast<uint2*>(smem_moe_dn);
    float*        s_fp8   = reinterpret_cast<float*>(smem_moe_dn + 32768);
    unsigned int* s_h8    = reinterpret_cast<unsigned int*>(smem_moe_dn + 32768 + 1024);
    float*        s_shell = reinterpret_cast<float*>(smem_moe_dn + 32768 + 1024 + 64);

    const int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += 256) s_abs[i] = g_abs[i];
    s_fp8[tid] = c_fp8[tid];
    if (tid < 16) s_h8[tid] = c_h8[tid];
    if (tid < 13) s_shell[tid] = c_shell[tid];
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = blockIdx.x * 32 + warp_id * 4;
    const int n_grp   = 36;  // 2304 / 64
    const int n_c1    = 288; // 2304 / 8

    #pragma unroll 1
    for (int r_off = 0; r_off < 4; ++r_off) {
        int row = row0 + r_off;
        if (row >= 5120) continue;
        float tok_acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) tok_acc[t] = 0.0f;

        for (int u = 0; u < n_uniq; ++u) {
            const int loc = d_loc_id[u];
            const int B_tok = d_n_act[u];
            const unsigned int in_p = d_in_packed[u];
            const unsigned short* c_row = reinterpret_cast<const unsigned short*>(d_c1_w2[loc]) + (size_t)row * n_c1;
            const unsigned char*  s_row = reinterpret_cast<const unsigned char*>(d_sc_w2[loc]) + (size_t)row * n_grp;
            const float sg = d_sg_w2[loc];

            float acc[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

            for (int g = lane; g < n_grp; g += 32) {
                float sc = s_fp8[s_row[g]] * sg;
                uint4 cpack = reinterpret_cast<const uint4*>(c_row)[g];
                float gsum[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) gsum[m] = 0.0f;

                #pragma unroll 1
                for (int sub = 0; sub < 8; ++sub) {
                    unsigned int code = get_u16_from_u4(cpack, sub);
                    uint2 ap = s_abs[code >> 4];
                    unsigned int hm = s_h8[code & 15u];
                    unsigned int lo = ap.x, hi = ap.y;
                    int a0 = lo & 0xFFu, a1 = (lo >> 8) & 0xFFu, a2 = (lo >> 16) & 0xFFu, a3 = (lo >> 24);
                    int a4 = hi & 0xFFu, a5 = (hi >> 8) & 0xFFu, a6 = (hi >> 16) & 0xFFu, a7 = (hi >> 24);
                    float sh = s_shell[(a0*a0 + a1*a1 + a2*a2 + a3*a3 + a4*a4 + a5*a5 + a6*a6 + a7*a7) >> 3];
                    float w0 = (((hm     ) ^ (a0 >> 1)) & 1u) ? (float)a0 : -(float)a0;
                    float w1 = (((hm >> 1) ^ (a1 >> 1)) & 1u) ? (float)a1 : -(float)a1;
                    float w2 = (((hm >> 2) ^ (a2 >> 1)) & 1u) ? (float)a2 : -(float)a2;
                    float w3 = (((hm >> 3) ^ (a3 >> 1)) & 1u) ? (float)a3 : -(float)a3;
                    float w4 = (((hm >> 4) ^ (a4 >> 1)) & 1u) ? (float)a4 : -(float)a4;
                    float w5 = (((hm >> 5) ^ (a5 >> 1)) & 1u) ? (float)a5 : -(float)a5;
                    float w6 = (((hm >> 6) ^ (a6 >> 1)) & 1u) ? (float)a6 : -(float)a6;
                    float w7 = (((hm >> 7) ^ (a7 >> 1)) & 1u) ? (float)a7 : -(float)a7;
                    int x_off = (g << 6) + (sub << 3);
                    for (int m = 0; m < B_tok; ++m) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(h_rot_in + ((size_t)u * 8 + m) * 2304 + x_off));
                        float d8 = w0 * bf16_to_f32(xv.x & 0xFFFFu) + w1 * bf16_to_f32(xv.x >> 16)
                                 + w2 * bf16_to_f32(xv.y & 0xFFFFu) + w3 * bf16_to_f32(xv.y >> 16)
                                 + w4 * bf16_to_f32(xv.z & 0xFFFFu) + w5 * bf16_to_f32(xv.z >> 16)
                                 + w6 * bf16_to_f32(xv.w & 0xFFFFu) + w7 * bf16_to_f32(xv.w >> 16);
                        gsum[m] += d8 * sh;
                    }
                }
                for (int m = 0; m < B_tok; ++m) acc[m] += gsum[m] * sc;
            }
            for (int m = 0; m < B_tok; ++m) {
                int t_id = (int)((in_p >> (m * 4)) & 0xFu);
                tok_acc[t_id] += acc[m];
            }
        }
        for (int t = 0; t < S; ++t) {
            float v = warp_reduce_sum(tok_acc[t]);
            if (lane == 0) y_f32[(size_t)t * 5120 + row] += v;
        }
    }
}

// =========================================================================
// v8 Kernel 14: Dynamic-d_pos CUDA-Graph Kernels (RoPE, KV Store, Dual-KV Attn,
//   Compressor R1/R2, Indexer K-Cache Store, and All-40-Layer Commit!)
// =========================================================================
__device__ __forceinline__ float halfwarp_fp4_aq_16_e4m3(float v) {
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    }
    amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
    float s = round_fp8_e4m3fn(amax * (1.0f / 6.0f));
    return round_fp4_e2m1(v / s) * s;
}

__device__ __forceinline__ float warp_fp4_aq_32_e8m0(float v) {
    float amax = warp_reduce_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    amax = fmaxf(amax, 6.0f * ldexpf(1.0f, -126));
    unsigned int bits = __float_as_uint(amax * (1.0f / 6.0f));
    unsigned int exp_u = (bits >> 23) & 0xFFu;
    unsigned int man_u = bits & 0x7FFFFFu;
    float s = __uint_as_float((exp_u + (man_u != 0u ? 1u : 0u)) << 23);
    return round_fp4_e2m1(v / s) * s;
}

extern "C" __global__ void rope_tail_inplace_dyn_bf16(
    unsigned short* __restrict__ data,
    const float*    __restrict__ freqs_table, // [max_seq_len, 32, 2]
    const int*      __restrict__ d_pos,
    const int*      __restrict__ d_pos_add,   // nullable
    int stride,
    int rd,
    int inverse,
    int vecs_per_tok
) {
    const int vec = blockIdx.x;
    const int i = threadIdx.x;
    if (i * 2 >= rd) return;
    const int base_pos = d_pos[0] + ((d_pos_add != nullptr) ? d_pos_add[0] : 0);
    const int tok = vec / vecs_per_tok;
    const float* fcs = freqs_table + (size_t)(base_pos + tok) * rd;
    unsigned short* ptr = data + (size_t)vec * stride + (stride - rd) + i * 2;
    float re = bf16_to_f32(ptr[0]);
    float im = bf16_to_f32(ptr[1]);
    float c = fcs[i * 2];
    float s = fcs[i * 2 + 1];
    if (inverse) s = -s;
    ptr[0] = f32_to_bf16(re * c - im * s);
    ptr[1] = f32_to_bf16(re * s + im * c);
}

extern "C" __global__ void kv_norm_rope_aq_store_dyn_d512(
    const unsigned short* __restrict__ kv_raw,      // [S, 512]
    const unsigned short* __restrict__ norm_w,      // [512]
    const float*          __restrict__ freqs_table, // [max_seq_len, 32, 2]
    const int*            __restrict__ d_pos,
    const int*            __restrict__ d_pos_add,   // nullable
    const int*            __restrict__ d_limit_cnt, // nullable (if set, skip tok >= *d_limit_cnt)
    unsigned short*       __restrict__ dst_buf,     // [ring_cap or S, 512]
    int ring_cap,                                   // 0 -> linear dst[tok]; >0 -> ring dst[(base_pos+tok)%ring_cap]
    float eps
) {
    const int tok = blockIdx.x;
    if (d_limit_cnt != nullptr && tok >= d_limit_cnt[0]) return;
    __shared__ float s_wsum[16];
    const int d = threadIdx.x;
    const int warp_id = d >> 5;
    const int lane = d & 31;
    const int base_pos = d_pos[0] + ((d_pos_add != nullptr) ? d_pos_add[0] : 0);

    float v_in = bf16_to_f32(kv_raw[(size_t)tok * 512 + d]);
    float ss = warp_reduce_sum(v_in * v_in);
    if (lane == 0) s_wsum[warp_id] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) tot += s_wsum[w];
    float rstd = rsqrtf(tot * (1.0f / 512.0f) + eps);
    float v = bf16_to_f32(f32_to_bf16(v_in * rstd * bf16_to_f32(norm_w[d])));

    if (d >= 448) {
        int pair = (d - 448) >> 1;
        const float* fcs = freqs_table + (size_t)(base_pos + tok) * 64;
        float c = fcs[pair * 2];
        float s = fcs[pair * 2 + 1];
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float rot = ((d & 1) == 0) ? (v * c - partner * s) : (partner * s + v * c);
        v = bf16_to_f32(f32_to_bf16(rot));
    }
    float vq = warp_aq_fp8_e8m0(v);
    int dst_row = (ring_cap > 0) ? ((base_pos + tok) % ring_cap) : tok;
    dst_buf[(size_t)dst_row * 512 + d] = f32_to_bf16(vq);
}

extern "C" __global__ void sparse_attn_multi_dyn_d512(
    const unsigned short* __restrict__ q_bf16,      // [S, H, 512]
    const unsigned short* __restrict__ win_kv,      // [win_cap, 512]
    const unsigned short* __restrict__ new_kv,      // [S, 512]
    const unsigned short* __restrict__ cmp_kv,      // [cmp_cap, 512] (nullable)
    const float*          __restrict__ attn_sink,   // [H]
    const float*          __restrict__ freqs_table, // [max_seq_len, 32, 2]
    const int*            __restrict__ d_pos,
    const int*            __restrict__ d_pos_add,   // nullable
    unsigned short*       __restrict__ out_bf16,    // [S, H, 512]
    float scale,
    int H,
    int win_cap,
    int S,
    int is_causal,
    int compress_ratio
) {
    extern __shared__ float smem_mdyn[];
    float* s_q = smem_mdyn;
    float* s_p = smem_mdyn + 512;
    __shared__ float s_wmax[16];
    __shared__ float s_wsum[16];

    const int h = blockIdx.x;
    const int s = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int start_pos = d_pos[0] + ((d_pos_add != nullptr) ? d_pos_add[0] : 0);

    int win_start, n_old, n_new, n_cmp_s;
    if (is_causal) {
        int p_q = start_pos + s;
        win_start = (p_q + 1 > win_cap) ? (p_q + 1 - win_cap) : 0;
        n_old = (start_pos > win_start) ? (start_pos - win_start) : 0;
        n_new = s + 1;
        n_cmp_s = (compress_ratio > 0) ? ((p_q + 1) / compress_ratio) : 0;
    } else {
        win_start = 0;
        n_old = (start_pos < win_cap) ? start_pos : win_cap;
        n_new = S;
        n_cmp_s = 0;
    }
    const int n_wn = n_old + n_new;
    const int n_tot = n_wn + n_cmp_s;

    const unsigned short* q_ptr = q_bf16 + ((size_t)s * H + h) * 512;
    s_q[tid] = bf16_to_f32(q_ptr[tid]);
    __syncthreads();

    float local_max = -1e30f;
    for (int k = warp_id; k < n_tot; k += 16) {
        const unsigned short* kv_row;
        if (k < n_old) {
            kv_row = win_kv + (size_t)((win_start + k) % win_cap) * 512;
        } else if (k < n_wn) {
            kv_row = new_kv + (size_t)(k - n_old) * 512;
        } else {
            kv_row = cmp_kv + (size_t)(k - n_wn) * 512;
        }
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int d = lane + i * 32;
            dot += s_q[d] * bf16_to_f32(kv_row[d]);
        }
        dot = warp_reduce_sum(dot) * scale;
        if (lane == 0) {
            s_p[k] = dot;
            local_max = fmaxf(local_max, dot);
        }
    }
    if (lane == 0) s_wmax[warp_id] = local_max;
    __syncthreads();

    float m = attn_sink[h];
    #pragma unroll
    for (int w = 0; w < 16; ++w) m = fmaxf(m, s_wmax[w]);

    float psum = 0.0f;
    for (int k = tid; k < n_tot; k += 512) {
        float v = expf(s_p[k] - m);
        s_p[k] = v;
        psum += v;
    }
    psum = warp_reduce_sum(psum);
    if (lane == 0) s_wsum[warp_id] = psum;
    __syncthreads();

    float denom = expf(attn_sink[h] - m);
    #pragma unroll
    for (int w = 0; w < 16; ++w) denom += s_wsum[w];
    float inv_denom = 1.0f / denom;

    float acc = 0.0f;
    for (int k = 0; k < n_old; ++k) {
        acc += (s_p[k] * inv_denom) * bf16_to_f32(win_kv[(size_t)((win_start + k) % win_cap) * 512 + tid]);
    }
    for (int k = 0; k < n_new; ++k) {
        acc += (s_p[n_old + k] * inv_denom) * bf16_to_f32(new_kv[(size_t)k * 512 + tid]);
    }
    for (int kc = 0; kc < n_cmp_s; ++kc) {
        acc += (s_p[n_wn + kc] * inv_denom) * bf16_to_f32(cmp_kv[(size_t)kc * 512 + tid]);
    }

    float v = bf16_to_f32(f32_to_bf16(acc));
    if (tid >= 448) {
        int pair = (tid - 448) >> 1;
        const float* fcs = freqs_table + (size_t)(start_pos + s) * 64;
        float c = fcs[pair * 2];
        float si = -fcs[pair * 2 + 1];
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float rot = ((tid & 1) == 0) ? (v * c - partner * si) : (partner * si + v * c);
        v = bf16_to_f32(f32_to_bf16(rot));
    }
    float vq = warp_aq_fp8_e8m0(v);
    out_bf16[((size_t)s * H + h) * 512 + tid] = f32_to_bf16(vq);
}

// Dynamic Compressor ratio=2 (L2, L8, L14): pools completed pairs, RMSNorm -> latent_pre, RoPE+FP4(16) -> cmp_kv_cache!
// Grid: (4, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void compressor_r2_pool_store_dyn_d512(
    const float*          __restrict__ kv_new,      // [S, 512] f32
    const float*          __restrict__ sc_new,      // [S, 512] f32
    const float*          __restrict__ kv_state,    // [512] f32 (slot 0)
    const float*          __restrict__ sc_state,    // [512] f32 (slot 0)
    const unsigned short* __restrict__ norm_w,      // [512] bf16
    const float*          __restrict__ freqs_table, // [max_seq_len, 32, 2]
    const int*            __restrict__ d_pos,
    unsigned short*       __restrict__ latent_pre,  // [4, 512] bf16 (pre-RoPE for indexer wk)
    unsigned short*       __restrict__ cmp_cache,   // [cmp_cap, 512] bf16
    int S,
    float eps
) {
    const int pos = d_pos[0];
    const int rem = pos & 1;
    const int n_pairs = (rem + S) >> 1;
    const int g = blockIdx.x;
    if (g >= n_pairs) return;

    __shared__ float s_wsum[16];
    const int d = threadIdx.x;
    const int warp_id = d >> 5;
    const int lane = d & 31;

    int v0 = g * 2;
    int v1 = g * 2 + 1;
    float k0, s0, k1, s1;
    if (rem) {
        k0 = (v0 == 0) ? kv_state[d] : kv_new[(size_t)(v0 - 1) * 512 + d];
        s0 = (v0 == 0) ? sc_state[d] : sc_new[(size_t)(v0 - 1) * 512 + d];
        k1 = kv_new[(size_t)(v1 - 1) * 512 + d];
        s1 = sc_new[(size_t)(v1 - 1) * 512 + d];
    } else {
        k0 = kv_new[(size_t)v0 * 512 + d];
        s0 = sc_new[(size_t)v0 * 512 + d];
        k1 = kv_new[(size_t)v1 * 512 + d];
        s1 = sc_new[(size_t)v1 * 512 + d];
    }
    float sm = fmaxf(s0, s1);
    float e0 = expf(s0 - sm), e1 = expf(s1 - sm);
    float inv_e = 1.0f / (e0 + e1);
    float pooled = bf16_to_f32(f32_to_bf16((k0 * e0 + k1 * e1) * inv_e));

    float ss = warp_reduce_sum(pooled * pooled);
    if (lane == 0) s_wsum[warp_id] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) tot += s_wsum[w];
    float rstd = rsqrtf(tot * (1.0f / 512.0f) + eps);
    float v = bf16_to_f32(f32_to_bf16(pooled * rstd * bf16_to_f32(norm_w[d])));
    latent_pre[(size_t)g * 512 + d] = f32_to_bf16(v);

    const int c_slot = (pos >> 1) + g;
    if (d >= 448) {
        int pair = (d - 448) >> 1;
        const float* fcs = freqs_table + (size_t)(c_slot * 2) * 64;
        float c = fcs[pair * 2];
        float si = fcs[pair * 2 + 1];
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float rot = ((d & 1) == 0) ? (v * c - partner * si) : (partner * si + v * c);
        v = bf16_to_f32(f32_to_bf16(rot));
    }
    float vq = halfwarp_fp4_aq_16_e4m3(v);
    cmp_cache[(size_t)c_slot * 512 + d] = f32_to_bf16(vq);
}

// Dynamic Compressor ratio=1 (L20) store: RoPE + FP4(16, e4m3) -> cmp_cache[pos + g]
// Grid: (S, 1, 1), Block: (512, 1, 1)
extern "C" __global__ void store_cmp_r1_dyn_d512(
    const unsigned short* __restrict__ latent_pre,  // [S, 512]
    const float*          __restrict__ freqs_table, // [max_seq_len, 32, 2]
    const int*            __restrict__ d_pos,
    unsigned short*       __restrict__ cmp_cache
) {
    const int g = blockIdx.x;
    const int d = threadIdx.x;
    const int c_slot = d_pos[0] + g;
    float v = bf16_to_f32(latent_pre[(size_t)g * 512 + d]);
    if (d >= 448) {
        int pair = (d - 448) >> 1;
        const float* fcs = freqs_table + (size_t)c_slot * 64;
        float c = fcs[pair * 2];
        float si = fcs[pair * 2 + 1];
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float rot = ((d & 1) == 0) ? (v * c - partner * si) : (partner * si + v * c);
        v = bf16_to_f32(f32_to_bf16(rot));
    }
    cmp_cache[(size_t)c_slot * 512 + d] = f32_to_bf16(halfwarp_fp4_aq_16_e4m3(v));
}

// Dynamic Indexer k_cache store (ratio=1 or 2): RoPE + FP4(32, e8m0) -> k_cache[c_start + g]
// Grid: (max_n, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void store_k_cache_dyn_d128(
    const unsigned short* __restrict__ k_in,        // [max_n, 128]
    const float*          __restrict__ freqs_table, // [max_seq_len, 32, 2]
    const int*            __restrict__ d_pos,
    unsigned short*       __restrict__ k_cache,     // [cmp_cap, 128]
    int S,
    int ratio
) {
    const int pos = d_pos[0];
    const int n_lat = (ratio == 1) ? S : (((pos & 1) + S) >> 1);
    const int g = blockIdx.x;
    if (g >= n_lat) return;
    const int d = threadIdx.x; // 0..127
    const int c_slot = (pos / ratio) + g;
    float v = bf16_to_f32(k_in[(size_t)g * 128 + d]);
    if (d >= 64) {
        int pair = (d - 64) >> 1;
        const float* fcs = freqs_table + (size_t)(c_slot * ratio) * 64;
        float c = fcs[pair * 2];
        float si = fcs[pair * 2 + 1];
        float partner = __shfl_xor_sync(0xFFFFFFFFu, v, 1);
        float rot = ((d & 1) == 0) ? (v * c - partner * si) : (partner * si + v * c);
        v = bf16_to_f32(f32_to_bf16(rot));
    }
    k_cache[(size_t)c_slot * 128 + d] = f32_to_bf16(warp_fp4_aq_32_e8m0(v));
}

// 1-launch Commit ALL 40 layers' window_kv_cache + ratio=2 Compressor states!
// Grid: (40, 1, 1), Block: (512, 1, 1) -> ~15 us total!
extern "C" __global__ void commit_verify_all_dyn_d512(
    const unsigned long long* __restrict__ d_win_caches,
    const unsigned long long* __restrict__ d_staged_kvs,
    const unsigned long long* __restrict__ d_kv_states,
    const unsigned long long* __restrict__ d_sc_states,
    const unsigned long long* __restrict__ d_pend_kvs,
    const unsigned long long* __restrict__ d_pend_scs,
    const int*                __restrict__ d_pos,
    const int*                __restrict__ d_acc,
    int win_cap
) {
    const int L = blockIdx.x;
    const int d = threadIdx.x;
    const int pos = d_pos[0];
    const int acc = d_acc[0];

    unsigned short* win = reinterpret_cast<unsigned short*>(d_win_caches[L]);
    const unsigned short* stg = reinterpret_cast<const unsigned short*>(d_staged_kvs[L]);
    for (int j = 0; j < acc; ++j) {
        int slot = (pos + j) % win_cap;
        win[(size_t)slot * 512 + d] = stg[(size_t)j * 512 + d];
    }
    if (d_kv_states[L] != 0ULL && ((pos + acc) & 1)) {
        float* kvs = reinterpret_cast<float*>(d_kv_states[L]);
        float* scs = reinterpret_cast<float*>(d_sc_states[L]);
        const float* pkv = reinterpret_cast<const float*>(d_pend_kvs[L]);
        const float* psc = reinterpret_cast<const float*>(d_pend_scs[L]);
        kvs[d] = pkv[(size_t)(acc - 1) * 512 + d];
        scs[d] = psc[(size_t)(acc - 1) * 512 + d];
    }
}
// =========================================================================
// Track 2 Kernel 15: Ultra-Fast E8S-1.5625bit GPU-Driven Fused MoE!
//   - 4 KB BF16 codebook s_sh[256] (8x smaller than 2-bit -> 3-4x SM occupancy!)
//   - 12-bit packed codes (3 x uint32 per 64 weights) + blk128 FP8 scales (1.5625 bpp)
//   - ALL 40/40 Main MoE layers fit 100% permanently in VRAM -> ZERO PCIe offload!
// =========================================================================
__device__ __forceinline__ unsigned int get_c12(unsigned int u0, unsigned int u1, unsigned int u2, int sub) {
    switch (sub) {
        case 0: return  u0        & 0xFFFu;
        case 1: return (u0 >> 12) & 0xFFFu;
        case 2: return ((u0 >> 24) & 0xFFu) | ((u1 & 0xFu) << 8);
        case 3: return (u1 >>  4) & 0xFFFu;
        case 4: return (u1 >> 16) & 0xFFFu;
        case 5: return ((u1 >> 28) & 0xFu) | ((u2 & 0xFFu) << 4);
        case 6: return (u2 >>  8) & 0xFFFu;
        default: return (u2 >> 20) & 0xFFFu;
    }
}

__device__ __forceinline__ float apply_h8_sign(float v, unsigned int hm, int bit) {
    return ((hm >> bit) & 1u) ? v : -v;
}

extern "C" __global__ void e8s_1p5bit_moe_gate_up_swiglu_fwht(
    const unsigned short*     __restrict__ x_rot_bf16,   // [S, 5120] bf16
    const float*              __restrict__ gate_weights, // [S * topk] f32
    const unsigned long long* __restrict__ d_c12_w1,     // [n_local] ptrs -> [2304, 240] u32
    const unsigned long long* __restrict__ d_sc_w1,      // [n_local] ptrs -> [2304, 40] u8
    const float*              __restrict__ d_sg_w1,      // [n_local] f32
    const unsigned long long* __restrict__ d_c12_w3,     // [n_local] ptrs
    const unsigned long long* __restrict__ d_sc_w3,      // [n_local] ptrs
    const float*              __restrict__ d_sg_w3,      // [n_local] f32
    const uint4*              __restrict__ g_shapes_1p5, // [256] uint4 = [256, 8] bf16 (4 KB!)
    const int*                __restrict__ d_n_uniq,     // [1]
    const int*                __restrict__ d_loc_id,     // [48]
    const int*                __restrict__ d_n_act,      // [48]
    const unsigned int*       __restrict__ d_in_packed,  // [48]
    const unsigned long long* __restrict__ d_w_packed,   // [48]
    unsigned short*           __restrict__ h_rot_out,    // [48, 8, 2304] bf16
    float limit
) {
    const int n_uniq = d_n_uniq[0];
    if (blockIdx.y >= n_uniq) return;

    extern __shared__ unsigned char smem_1p5_gu[];
    uint4*        s_sh   = reinterpret_cast<uint4*>(smem_1p5_gu);                // 4096 B
    float*        s_fp8  = reinterpret_cast<float*>(smem_1p5_gu + 4096);         // 1024 B
    unsigned int* s_h8   = reinterpret_cast<unsigned int*>(smem_1p5_gu + 5120);  //   64 B
    float*        s_fwht = reinterpret_cast<float*>(smem_1p5_gu + 5248);         // 8192 B (total 13440 B!)

    const int tid = threadIdx.x;
    s_sh[tid]  = g_shapes_1p5[tid];
    s_fp8[tid] = c_fp8[tid];
    if (tid < 16) s_h8[tid] = c_h8[tid];
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int K       = 5120;
    const int n_grp64 = 80;
    const int n_sc128 = 40;
    const int n_u32   = 240; // 80 * 3

    for (int u = blockIdx.y; u < n_uniq; u += gridDim.y) {
        const int loc = d_loc_id[u];
        const int B_tok = d_n_act[u];
        const unsigned int in_p = d_in_packed[u];
        const unsigned long long w_p = d_w_packed[u];
        const unsigned int*  c1_1 = reinterpret_cast<const unsigned int*>(d_c12_w1[loc]);
        const unsigned char* sc_1 = reinterpret_cast<const unsigned char*>(d_sc_w1[loc]);
        const float          sg_1 = d_sg_w1[loc];
        const unsigned int*  c1_3 = reinterpret_cast<const unsigned int*>(d_c12_w3[loc]);
        const unsigned char* sc_3 = reinterpret_cast<const unsigned char*>(d_sc_w3[loc]);
        const float          sg_3 = d_sg_w3[loc];

        int in_r[8];
        float wt[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            in_r[m] = (int)((in_p >> (m * 4)) & 0xFu);
            wt[m]   = (m < B_tok) ? gate_weights[(w_p >> (m * 8)) & 0xFFu] : 0.0f;
        }

        for (int r_off = 0; r_off < 32; ++r_off) {
            int local_r = warp_id * 32 + r_off;
            int row = blockIdx.x * 256 + local_r;
            const unsigned int*  c1_row = c1_1 + (size_t)row * n_u32;
            const unsigned char* s1_row = sc_1 + (size_t)row * n_sc128;
            const unsigned int*  c3_row = c1_3 + (size_t)row * n_u32;
            const unsigned char* s3_row = sc_3 + (size_t)row * n_sc128;

            float acc_g[8], acc_u[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) { acc_g[m] = 0.0f; acc_u[m] = 0.0f; }

            for (int g = lane; g < n_grp64; g += 32) {
                float scale1 = s_fp8[s1_row[g >> 1]] * sg_1;
                float scale3 = s_fp8[s3_row[g >> 1]] * sg_3;
                const unsigned int* cp1 = c1_row + g * 3;
                const unsigned int* cp3 = c3_row + g * 3;
                unsigned int u10 = cp1[0], u11 = cp1[1], u12 = cp1[2];
                unsigned int u30 = cp3[0], u31 = cp3[1], u32 = cp3[2];

                float gs1[8], gs3[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) { gs1[m] = 0.0f; gs3[m] = 0.0f; }

                #pragma unroll 1
                for (int sub = 0; sub < 8; ++sub) {
                    int x_off = (g << 6) + (sub << 3);
                    unsigned int code1 = get_c12(u10, u11, u12, sub);
                    uint4 sp1 = s_sh[code1 >> 4];
                    unsigned int hm1 = s_h8[code1 & 15u];
                    float p0 = apply_h8_sign(bf16_to_f32(sp1.x & 0xFFFFu), hm1, 0);
                    float p1 = apply_h8_sign(bf16_to_f32(sp1.x >> 16),     hm1, 1);
                    float p2 = apply_h8_sign(bf16_to_f32(sp1.y & 0xFFFFu), hm1, 2);
                    float p3 = apply_h8_sign(bf16_to_f32(sp1.y >> 16),     hm1, 3);
                    float p4 = apply_h8_sign(bf16_to_f32(sp1.z & 0xFFFFu), hm1, 4);
                    float p5 = apply_h8_sign(bf16_to_f32(sp1.z >> 16),     hm1, 5);
                    float p6 = apply_h8_sign(bf16_to_f32(sp1.w & 0xFFFFu), hm1, 6);
                    float p7 = apply_h8_sign(bf16_to_f32(sp1.w >> 16),     hm1, 7);

                    unsigned int code3 = get_c12(u30, u31, u32, sub);
                    uint4 sp3 = s_sh[code3 >> 4];
                    unsigned int hm3 = s_h8[code3 & 15u];
                    float q0 = apply_h8_sign(bf16_to_f32(sp3.x & 0xFFFFu), hm3, 0);
                    float q1 = apply_h8_sign(bf16_to_f32(sp3.x >> 16),     hm3, 1);
                    float q2 = apply_h8_sign(bf16_to_f32(sp3.y & 0xFFFFu), hm3, 2);
                    float q3 = apply_h8_sign(bf16_to_f32(sp3.y >> 16),     hm3, 3);
                    float q4 = apply_h8_sign(bf16_to_f32(sp3.z & 0xFFFFu), hm3, 4);
                    float q5 = apply_h8_sign(bf16_to_f32(sp3.z >> 16),     hm3, 5);
                    float q6 = apply_h8_sign(bf16_to_f32(sp3.w & 0xFFFFu), hm3, 6);
                    float q7 = apply_h8_sign(bf16_to_f32(sp3.w >> 16),     hm3, 7);

                    for (int m = 0; m < B_tok; ++m) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_rot_bf16 + (size_t)in_r[m] * K + x_off));
                        float x0 = bf16_to_f32(xv.x & 0xFFFFu), x1 = bf16_to_f32(xv.x >> 16);
                        float x2 = bf16_to_f32(xv.y & 0xFFFFu), x3 = bf16_to_f32(xv.y >> 16);
                        float x4 = bf16_to_f32(xv.z & 0xFFFFu), x5 = bf16_to_f32(xv.z >> 16);
                        float x6 = bf16_to_f32(xv.w & 0xFFFFu), x7 = bf16_to_f32(xv.w >> 16);
                        gs1[m] += p0*x0 + p1*x1 + p2*x2 + p3*x3 + p4*x4 + p5*x5 + p6*x6 + p7*x7;
                        gs3[m] += q0*x0 + q1*x1 + q2*x2 + q3*x3 + q4*x4 + q5*x5 + q6*x6 + q7*x7;
                    }
                }
                for (int m = 0; m < B_tok; ++m) {
                    acc_g[m] += gs1[m] * scale1;
                    acc_u[m] += gs3[m] * scale3;
                }
            }
            for (int m = 0; m < B_tok; ++m) {
                float gv = warp_reduce_sum(acc_g[m]);
                float uv = warp_reduce_sum(acc_u[m]);
                if (lane == 0) {
                    if (limit > 0.0f) {
                        if (gv > limit) gv = limit;
                        if (uv > limit) uv = limit;
                        if (uv < -limit) uv = -limit;
                    }
                    s_fwht[m * 256 + local_r] = (gv / (1.0f + expf(-gv))) * uv * wt[m];
                }
            }
        }
        __syncthreads();

        for (int m = 0; m < B_tok; ++m) {
            float* buf = s_fwht + m * 256;
            #pragma unroll
            for (int stride = 1; stride < 256; stride <<= 1) {
                if (tid < 128) {
                    int pos = ((tid & ~(stride - 1)) << 1) + (tid & (stride - 1));
                    float a = buf[pos], b = buf[pos + stride];
                    buf[pos] = a + b;
                    buf[pos + stride] = a - b;
                }
                __syncthreads();
            }
            h_rot_out[((size_t)u * 8 + m) * 2304 + blockIdx.x * 256 + tid] = f32_to_bf16(buf[tid] * 0.0625f);
            __syncthreads();
        }
    }
}

extern "C" __global__ void e8s_1p5bit_moe_down_accum(
    const unsigned short*     __restrict__ h_rot_in,     // [48, 8, 2304] bf16
    const unsigned long long* __restrict__ d_c12_w2,     // [n_local] ptrs -> [5120, 108] u32
    const unsigned long long* __restrict__ d_sc_w2,      // [n_local] ptrs -> [5120, 18] u8
    const float*              __restrict__ d_sg_w2,      // [n_local] f32
    const uint4*              __restrict__ g_shapes_1p5, // [256] uint4 (4 KB!)
    const int*                __restrict__ d_n_uniq,     // [1]
    const int*                __restrict__ d_loc_id,     // [48]
    const int*                __restrict__ d_n_act,      // [48]
    const unsigned int*       __restrict__ d_in_packed,  // [48]
    float*                    __restrict__ y_f32,        // [S, 5120] f32
    int S
) {
    const int n_uniq = d_n_uniq[0];
    if (n_uniq == 0) return;

    extern __shared__ unsigned char smem_1p5_dn[];
    uint4*        s_sh  = reinterpret_cast<uint4*>(smem_1p5_dn);               // 4096 B
    float*        s_fp8 = reinterpret_cast<float*>(smem_1p5_dn + 4096);        // 1024 B
    unsigned int* s_h8  = reinterpret_cast<unsigned int*>(smem_1p5_dn + 5120); //   64 B (total 5184 B!)

    const int tid = threadIdx.x;
    s_sh[tid]  = g_shapes_1p5[tid];
    s_fp8[tid] = c_fp8[tid];
    if (tid < 16) s_h8[tid] = c_h8[tid];
    __syncthreads();

    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row0    = blockIdx.x * 32 + warp_id * 4;
    const int n_grp64 = 36;  // 2304 / 64
    const int n_sc128 = 18;  // 2304 / 128
    const int n_u32   = 108; // 36 * 3

    #pragma unroll 1
    for (int r_off = 0; r_off < 4; ++r_off) {
        int row = row0 + r_off;
        if (row >= 5120) continue;
        float tok_acc[8];
        #pragma unroll
        for (int t = 0; t < 8; ++t) tok_acc[t] = 0.0f;

        for (int u = 0; u < n_uniq; ++u) {
            const int loc = d_loc_id[u];
            const int B_tok = d_n_act[u];
            const unsigned int in_p = d_in_packed[u];
            const unsigned int*  c_row = reinterpret_cast<const unsigned int*>(d_c12_w2[loc]) + (size_t)row * n_u32;
            const unsigned char* s_row = reinterpret_cast<const unsigned char*>(d_sc_w2[loc]) + (size_t)row * n_sc128;
            const float sg = d_sg_w2[loc];

            float acc[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

            for (int g = lane; g < n_grp64; g += 32) {
                float sc = s_fp8[s_row[g >> 1]] * sg;
                const unsigned int* cp = c_row + g * 3;
                unsigned int u0 = cp[0], u1 = cp[1], u2 = cp[2];
                float gsum[8];
                #pragma unroll
                for (int m = 0; m < 8; ++m) gsum[m] = 0.0f;

                #pragma unroll 1
                for (int sub = 0; sub < 8; ++sub) {
                    unsigned int code = get_c12(u0, u1, u2, sub);
                    uint4 sp = s_sh[code >> 4];
                    unsigned int hm = s_h8[code & 15u];
                    float w0 = apply_h8_sign(bf16_to_f32(sp.x & 0xFFFFu), hm, 0);
                    float w1 = apply_h8_sign(bf16_to_f32(sp.x >> 16),     hm, 1);
                    float w2 = apply_h8_sign(bf16_to_f32(sp.y & 0xFFFFu), hm, 2);
                    float w3 = apply_h8_sign(bf16_to_f32(sp.y >> 16),     hm, 3);
                    float w4 = apply_h8_sign(bf16_to_f32(sp.z & 0xFFFFu), hm, 4);
                    float w5 = apply_h8_sign(bf16_to_f32(sp.z >> 16),     hm, 5);
                    float w6 = apply_h8_sign(bf16_to_f32(sp.w & 0xFFFFu), hm, 6);
                    float w7 = apply_h8_sign(bf16_to_f32(sp.w >> 16),     hm, 7);
                    int x_off = (g << 6) + (sub << 3);
                    for (int m = 0; m < B_tok; ++m) {
                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(h_rot_in + ((size_t)u * 8 + m) * 2304 + x_off));
                        gsum[m] += w0 * bf16_to_f32(xv.x & 0xFFFFu) + w1 * bf16_to_f32(xv.x >> 16)
                                 + w2 * bf16_to_f32(xv.y & 0xFFFFu) + w3 * bf16_to_f32(xv.y >> 16)
                                 + w4 * bf16_to_f32(xv.z & 0xFFFFu) + w5 * bf16_to_f32(xv.z >> 16)
                                 + w6 * bf16_to_f32(xv.w & 0xFFFFu) + w7 * bf16_to_f32(xv.w >> 16);
                    }
                }
                for (int m = 0; m < B_tok; ++m) acc[m] += gsum[m] * sc;
            }
            for (int m = 0; m < B_tok; ++m) {
                int t_id = (int)((in_p >> (m * 4)) & 0xFu);
                tok_acc[t_id] += acc[m];
            }
        }
        for (int t = 0; t < S; ++t) {
            float v = warp_reduce_sum(tok_acc[t]);
            if (lane == 0) y_f32[(size_t)t * 5120 + row] += v;
        }
    }
}
"""


class _ArgPack:
    __slots__ = ("vals", "ptrs")

    def __init__(self, types: tuple):
        self.vals = [t(0) for t in types]
        self.ptrs = (ctypes.c_void_p * len(types))(*(ctypes.addressof(v) for v in self.vals))


class DSE8CudaKernels:
    _by_dev: dict[int, "DSE8CudaKernels"] = {}

    @classmethod
    def get(cls, device: torch.device) -> "DSE8CudaKernels":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        inst = cls._by_dev.get(idx)
        if inst is None:
            inst = cls(torch.device(f"cuda:{idx}"))
            cls._by_dev[idx] = inst
        return inst

    def __init__(self, device: torch.device):
        self.device = device
        self.mod = CudaModule(_build_cuda_source(), device=device)
        self._launch = self.mod._cuda.cuLaunchKernel
        self.stream_ptr = ctypes.c_void_p(0)

        self.fn_e8s = self.mod.get_func("e8s_2bit_fp8sc_matvec_smem", max_dynamic_smem=65536)
        self.fn_e8s_m = self.mod.get_func("e8s_2bit_fp8sc_gemm_small_m", max_dynamic_smem=65536)
        self.fn_fp8 = self.mod.get_func("fp8_block32_matvec", max_dynamic_smem=65536)
        self.fn_fp8_m = self.mod.get_func("fp8_block32_gemm_small_m")
        self.fn_bf16_mv = self.mod.get_func("bf16_matvec", max_dynamic_smem=65536)
        self.fn_bf16_m = self.mod.get_func("bf16_gemm_small_m")
        self.fn_gate_topk = self.mod.get_func("gate_sqrtsoftplus_topk")
        self.fn_hc_fused = self.mod.get_func("hc_mixes_fused_hc4")
        self.fn_hc_gemm_m = self.mod.get_func("hc_mixes_gemm_small_m")
        self.fn_hc4 = self.mod.get_func("hc_split_sinkhorn_hc4")
        self.fn_hc_pre = self.mod.get_func("hc_pre_rmsnorm_bf16")
        self.fn_hc_post = self.mod.get_func("hc_post_bf16")
        self.fn_kv_store = self.mod.get_func("kv_norm_rope_aq_store_d512")
        self.fn_sattn_dual = self.mod.get_func("sparse_attn_dual_invrope_aq_d512")
        self.fn_sattn_m = self.mod.get_func("sparse_attn_multi_invrope_aq_d512")
        self.fn_idx_score = self.mod.get_func("indexer_score_decode")
        self.fn_eng_dec = self.mod.get_func("engram_decode_fwht256_bf16")
        self.fn_eng_inj = self.mod.get_func("engram_gate_inject_bf16")
        self.fn_rms = self.mod.get_func("rmsnorm_bf16")
        self.fn_rope = self.mod.get_func("rope_tail_inplace_bf16")
        self.fn_aq = self.mod.get_func("act_quant_inplace_bf16")
        self.fn_fp4aq = self.mod.get_func("fp4_act_quant_inplace_bf16")
        self.fn_fwht = self.mod.get_func("fwht256_bf16")
        self.fn_swiglu_f32 = self.mod.get_func("swiglu_clamp_fwht256_f32")
        self.fn_swiglu_bf16 = self.mod.get_func("swiglu_clamp_bf16")
        # v8 GPU-driven MoE, vectorized SHM AllReduce/Argmax & dynamic-pos CUDA Graph kernels!
        self.fn_shm_ar = self.mod.get_func("shm_allreduce_bf16_vec")
        self.fn_loc_argmax = self.mod.get_func("local_argmax_bf16")
        self.fn_shm_argmax = self.mod.get_func("shm_reduce_argmax")
        self.fn_moe_wl = self.mod.get_func("moe_build_worklist")
        self.fn_moe_gu = self.mod.get_func("e8s_2bit_moe_gate_up_swiglu_fwht", max_dynamic_smem=65536)
        self.fn_moe_dn = self.mod.get_func("e8s_2bit_moe_down_accum", max_dynamic_smem=65536)
        self.fn_moe15_gu = self.mod.get_func("e8s_1p5bit_moe_gate_up_swiglu_fwht")
        self.fn_moe15_dn = self.mod.get_func("e8s_1p5bit_moe_down_accum")
        self.fn_rope_dyn = self.mod.get_func("rope_tail_inplace_dyn_bf16")
        self.fn_kv_store_dyn = self.mod.get_func("kv_norm_rope_aq_store_dyn_d512")
        self.fn_sattn_dyn = self.mod.get_func("sparse_attn_multi_dyn_d512")
        self.fn_cmp_r2_dyn = self.mod.get_func("compressor_r2_pool_store_dyn_d512")
        self.fn_cmp_r1_dyn = self.mod.get_func("store_cmp_r1_dyn_d512")
        self.fn_kcache_dyn = self.mod.get_func("store_k_cache_dyn_d128")
        self.fn_commit_all = self.mod.get_func("commit_verify_all_dyn_d512")

        _, abs_table, _, _, _, _ = build_e8s_tables(4096)
        self.g_abs = torch.from_numpy(np.ascontiguousarray(abs_table.astype(np.uint8))).to(device)
        self.g_abs_ptr = self.g_abs.data_ptr()

        u64, u32, i32, f32 = ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int32, ctypes.c_float
        self._p_e8s = _ArgPack((u64, u64, u64, u64, u64, f32, i32, i32, i32))
        self._p_e8s.vals[3].value = self.g_abs_ptr
        self._p_e8s_m = _ArgPack((u64, u64, u64, u64, u64, f32, i32, i32, i32, i32, u32, u32))
        self._p_e8s_m.vals[3].value = self.g_abs_ptr
        self._p_fp8 = _ArgPack((u64, u64, u64, u64, i32, i32, i32))
        self._p_fp8_m = _ArgPack((u64, u64, u64, u64, i32, i32, i32, i32))
        self._p_bf16_mv = _ArgPack((u64, u64, u64, i32, i32, i32))
        self._p_bf16_m = _ArgPack((u64, u64, u64, i32, i32, i32, i32))
        self._p_gate = _ArgPack((u64, u64, u64, u64, i32, i32, f32, f32))
        self._p_hc_fused = _ArgPack((u64, u64, u64, u64, u64, u64, u64, i32, i32, f32, f32))
        self._p_hc_gemm_m = _ArgPack((u64, u64, u64, i32, i32, f32))
        self._p_hc4 = _ArgPack((u64, u64, u64, u64, u64, u64, i32, f32))
        self._p_hc_pre = _ArgPack((u64, u64, u64, u64, i32, f32))
        self._p_hc_post = _ArgPack((u64, u64, u64, u64, u64, i32))
        self._p_kv_store = _ArgPack((u64, u64, u64, u64, f32))
        self._p_sattn_dual = _ArgPack((u64, u64, u64, u64, u64, u64, u64, f32, i32, i32))
        self._p_sattn_m = _ArgPack((u64, u64, u64, u64, u64, u64, u64, u64, f32, i32, i32, i32, i32, i32, i32, i32))
        self._p_idx = _ArgPack((u64, u64, u64, u64, i32, i32))
        self._p_eng_dec = _ArgPack((u64, u64, u64, u64))
        self._p_eng_inj = _ArgPack((u64, u64, u64, u64, i32, f32))
        self._p_rms = _ArgPack((u64, u64, u64, i32, f32))
        self._p_rope = _ArgPack((u64, u64, i32, i32, i32, i32))
        self._p_aq = _ArgPack((u64, i32))
        self._p_fp4aq = _ArgPack((u64, i32, i32, i32))
        self._p_fwht = _ArgPack((u64, u64))
        self._p_sw_f32 = _ArgPack((u64, u64, u64, u64, f32, i32, u64))
        self._p_sw_bf16 = _ArgPack((u64, u64, u64, f32, i32))
        # v8 argpacks
        self._p_shm_ar = _ArgPack((u64, u64, u64, u64, u64, u64, i32, i32, i32))
        self._p_loc_am = _ArgPack((u64, u64, u64, u64, i32, i32))
        self._p_shm_am = _ArgPack((u64, u64, u64, u64, u64, u64, u64, i32, i32, i32, i32))
        self._p_moe_wl = _ArgPack((u64, u64, u64, u64, u64, u64, i32, i32, i32, i32))
        self._p_moe_gu = _ArgPack((u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, f32))
        self._p_moe_gu.vals[8].value = self.g_abs_ptr
        self._p_moe_dn = _ArgPack((u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, i32))
        self._p_moe_dn.vals[4].value = self.g_abs_ptr
        self._p_rope_dyn = _ArgPack((u64, u64, u64, u64, i32, i32, i32, i32))
        self._p_kv_dyn = _ArgPack((u64, u64, u64, u64, u64, u64, u64, i32, f32))
        self._p_sattn_dyn = _ArgPack((u64, u64, u64, u64, u64, u64, u64, u64, u64, f32, i32, i32, i32, i32, i32))
        self._p_cmp_r2 = _ArgPack((u64, u64, u64, u64, u64, u64, u64, u64, u64, i32, f32))
        self._p_cmp_r1 = _ArgPack((u64, u64, u64, u64))
        self._p_kcache_dyn = _ArgPack((u64, u64, u64, u64, i32, i32))
        self._p_commit_all = _ArgPack((u64, u64, u64, u64, u64, u64, u64, u64, i32))

        # Preallocated S<=8 static scratch buffers (ZERO torch.empty on decode/verify/draft paths!)
        self._hc_slot = 0
        self._hc_pre_bufs = [torch.empty((1, 8, 4), dtype=torch.float32, device=device) for _ in range(3)]
        self._hc_post_bufs = [torch.empty((1, 8, 4), dtype=torch.float32, device=device) for _ in range(3)]
        self._hc_comb_bufs = [torch.empty((1, 8, 4, 4), dtype=torch.float32, device=device) for _ in range(3)]
        self._hc_mixes_buf = torch.empty((1, 8, 24), dtype=torch.float32, device=device)
        self._hc_norm_out = torch.empty((1, 8, 5120), dtype=torch.bfloat16, device=device)
        self._hc_post_bufs_out = [torch.empty((1, 8, 4, 5120), dtype=torch.bfloat16, device=device) for _ in range(2)]
        self._hc_post_slot = 0
        self._rms_bufs: dict[int, tuple[list[torch.Tensor], int]] = {}
        self._fp8_bufs: dict[int, list[torch.Tensor]] = {}
        self._fp8_slot: dict[int, int] = {}
        self._e8s_bufs: dict[int, list[torch.Tensor]] = {}
        self._e8s_slot: dict[int, int] = {}
        self._gate_logits = torch.empty((8, 384), dtype=torch.float32, device=device)
        self._gate_logits_128 = torch.empty((8, 128), dtype=torch.float32, device=device)
        self._gate_ids = torch.empty((8, 6), dtype=torch.int32, device=device)
        self._gate_ids_3 = torch.empty((8, 3), dtype=torch.int32, device=device)
        self._gate_weights = torch.empty((8, 6), dtype=torch.float32, device=device)
        self._gate_weights_3 = torch.empty((8, 3), dtype=torch.float32, device=device)
        self._wo_a_out = torch.empty((8, 1024), dtype=torch.bfloat16, device=device)
        self._moe_y_f32 = torch.empty((8, 5120), dtype=torch.float32, device=device)
        self._ar_out_bf16 = torch.empty((8, 5120), dtype=torch.bfloat16, device=device)
        self._fwht_buf = torch.empty((8, 5120), dtype=torch.bfloat16, device=device)
        self._sw_buf_2304 = torch.empty((8, 2304), dtype=torch.bfloat16, device=device)
        self._sw_sh_288 = torch.empty((8, 288), dtype=torch.bfloat16, device=device)
        self._sattn_buf = torch.empty((1, 8, 8, 512), dtype=torch.bfloat16, device=device)
        self._eng_q_gpu = torch.zeros((8 * 24, 32), dtype=torch.uint8, device=device)
        self._eng_d_gpu = torch.zeros((8 * 24,), dtype=torch.float16, device=device)
        self._eng_q_layers = torch.zeros((2, 8 * 24, 32), dtype=torch.uint8, device=device)
        self._eng_d_layers = torch.zeros((2, 8 * 24), dtype=torch.float16, device=device)
        self._eng_emb_gpu = torch.empty((1, 8, 6144), dtype=torch.bfloat16, device=device)
        self._eng_h_out = torch.empty((1, 8, 4, 5120), dtype=torch.bfloat16, device=device)
        self._e8_w_vec = torch.empty((8,), dtype=torch.float32, device=device)
        self._e8_w_pin = torch.empty((8,), dtype=torch.float32, pin_memory=True)
        self._e8_w_pin_np = self._e8_w_pin.numpy()
        # v8 GPU-driven MoE worklist & h_rot scratch (48 * 8 * 2304 * 2B = 1.77 MB!)
        self._wl_n_uniq = torch.empty((1,), dtype=torch.int32, device=device)
        self._wl_loc_id = torch.empty((48,), dtype=torch.int32, device=device)
        self._wl_n_act = torch.empty((48,), dtype=torch.int32, device=device)
        self._wl_in_p = torch.empty((48,), dtype=torch.int32, device=device)
        self._wl_w_p = torch.empty((48,), dtype=torch.int64, device=device)
        self._moe_h_rot = torch.empty((48, 8, 2304), dtype=torch.bfloat16, device=device)
        self._loc_am_val = torch.empty((8,), dtype=torch.float32, device=device)
        self._loc_am_idx = torch.empty((8,), dtype=torch.int32, device=device)
        self._cmp_lat_pre = torch.empty((1, 4, 512), dtype=torch.bfloat16, device=device)
        # SHM collective state (initialized via init_shm_comm)
        self.shm_data_ptr = 0
        self.shm_flags_ptr = 0
        self.shm_seq = torch.ones((1,), dtype=torch.int32, device=device)
        self.shm_rank = 0
        self.shm_ws = 1
        self._shm_refs = None

    def set_stream(self, stream: torch.cuda.Stream):
        self.stream_ptr = ctypes.c_void_p(stream.cuda_stream)

    def e8s_gemm_small_m_ptr(
        self, x_rot_bf16: torch.Tensor, c1_ptr: int, sc_ptr: int, M: int, s_global: float, B_tok: int,
        out_f32: torch.Tensor | None = None, accumulate: bool = False,
        in_idx_packed: int = 0xFFFFFFFF, out_idx_packed: int = 0xFFFFFFFF,
    ) -> torch.Tensor:
        K = x_rot_bf16.shape[-1]
        if out_f32 is None:
            bufs = self._e8s_bufs.get(M)
            if bufs is None:
                bufs = [torch.empty((8, M), dtype=torch.float32, device=self.device) for _ in range(3)]
                self._e8s_bufs[M] = bufs
                self._e8s_slot[M] = 0
            sl = self._e8s_slot[M]
            out_f32 = bufs[sl][:B_tok]
            self._e8s_slot[M] = (sl + 1) % 3
        p = self._p_e8s_m
        v = p.vals
        v[0].value = x_rot_bf16.data_ptr()
        v[1].value = c1_ptr
        v[2].value = sc_ptr
        v[4].value = out_f32.data_ptr()
        v[5].value = float(s_global)
        v[6].value = M
        v[7].value = K
        v[8].value = B_tok
        v[9].value = 1 if accumulate else 0
        v[10].value = in_idx_packed & 0xFFFFFFFF
        v[11].value = out_idx_packed & 0xFFFFFFFF
        self._launch(self.fn_e8s_m, (M + 31) >> 5, 1, 1, 256, 1, 1, 33920, self.stream_ptr, p.ptrs, None)
        return out_f32

    def fp8_gemm_small_m(
        self, x_bf16: torch.Tensor, w_fp8: torch.Tensor, sc_e8m0: torch.Tensor,
        out_f32: torch.Tensor | None = None, accumulate: bool = False,
    ) -> torch.Tensor:
        B_tok, K = x_bf16.shape
        N = w_fp8.shape[0]
        if out_f32 is not None:
            out = out_f32
            mode = 2 if accumulate else 1
        else:
            bufs = self._fp8_bufs.get(N)
            if bufs is None:
                bufs = [torch.empty((8, N), dtype=torch.bfloat16, device=self.device) for _ in range(3)]
                self._fp8_bufs[N] = bufs
                self._fp8_slot[N] = 0
            sl = self._fp8_slot[N]
            out = bufs[sl][:B_tok]
            self._fp8_slot[N] = (sl + 1) % 3
            mode = 0
        p = self._p_fp8_m
        v = p.vals
        v[0].value = x_bf16.data_ptr()
        v[1].value = w_fp8.data_ptr()
        v[2].value = sc_e8m0.data_ptr()
        v[3].value = out.data_ptr()
        v[4].value = N
        v[5].value = K
        v[6].value = B_tok
        v[7].value = mode
        self._launch(self.fn_fp8_m, (N + 7) >> 3, 1, 1, 256, 1, 1, 1024 + (B_tok << 12), self.stream_ptr, p.ptrs, None)
        return out

    def bf16_gemm_small_m(
        self, x_bf16: torch.Tensor, w_bf16: torch.Tensor, out: torch.Tensor, out_f32: bool = False
    ) -> torch.Tensor:
        B_tok, K = x_bf16.shape
        N = w_bf16.shape[0]
        p = self._p_bf16_m
        v = p.vals
        v[0].value = x_bf16.data_ptr()
        v[1].value = w_bf16.data_ptr()
        v[2].value = out.data_ptr()
        v[3].value = N
        v[4].value = K
        v[5].value = B_tok
        v[6].value = 1 if out_f32 else 0
        self._launch(self.fn_bf16_m, (N + 7) >> 3, 1, 1, 256, 1, 1, B_tok << 11, self.stream_ptr, p.ptrs, None)
        return out

    def e8s_matvec_ptr(
        self, x_rot_bf16: torch.Tensor, c1_ptr: int, sc_ptr: int, M: int, s_global: float,
        out_f32: torch.Tensor | None = None, accumulate: bool = False,
    ) -> torch.Tensor:
        K = x_rot_bf16.numel()
        if out_f32 is None:
            bufs = self._e8s_bufs.get(M)
            if bufs is None:
                bufs = [torch.empty((8, M), dtype=torch.float32, device=self.device) for _ in range(3)]
                self._e8s_bufs[M] = bufs
                self._e8s_slot[M] = 0
            sl = self._e8s_slot[M]
            out_f32 = bufs[sl][0]
            self._e8s_slot[M] = (sl + 1) % 3
        p = self._p_e8s
        v = p.vals
        v[0].value = x_rot_bf16.data_ptr()
        v[1].value = c1_ptr
        v[2].value = sc_ptr
        v[4].value = out_f32.data_ptr()
        v[5].value = float(s_global)
        v[6].value = M
        v[7].value = K
        v[8].value = 1 if accumulate else 0
        self._launch(self.fn_e8s, (M + 63) >> 6, 1, 1, 256, 1, 1, 33920 + (K << 1), self.stream_ptr, p.ptrs, None)
        return out_f32

    def e8s_matvec(
        self, x_rot_bf16: torch.Tensor, c1: torch.Tensor, sc_u8: torch.Tensor, s_global: float,
        out_f32: torch.Tensor | None = None, accumulate: bool = False,
    ) -> torch.Tensor:
        return self.e8s_matvec_ptr(x_rot_bf16, c1.data_ptr(), sc_u8.data_ptr(), c1.shape[0], s_global, out_f32, accumulate)

    def fp8_matvec(
        self, x_bf16: torch.Tensor, w_fp8: torch.Tensor, sc_e8m0: torch.Tensor,
        out_f32: torch.Tensor | None = None, accumulate: bool = False,
    ) -> torch.Tensor:
        N, K = w_fp8.shape
        if out_f32 is not None:
            out = out_f32
            mode = 2 if accumulate else 1
        else:
            bufs = self._fp8_bufs.get(N)
            if bufs is None:
                bufs = [torch.empty((8, N), dtype=torch.bfloat16, device=self.device) for _ in range(3)]
                self._fp8_bufs[N] = bufs
                self._fp8_slot[N] = 0
            sl = self._fp8_slot[N]
            out = bufs[sl][0]
            self._fp8_slot[N] = (sl + 1) % 3
            mode = 0
        p = self._p_fp8
        v = p.vals
        v[0].value = x_bf16.data_ptr()
        v[1].value = w_fp8.data_ptr()
        v[2].value = sc_e8m0.data_ptr()
        v[3].value = out.data_ptr()
        v[4].value = N
        v[5].value = K
        v[6].value = mode
        self._launch(self.fn_fp8, (N + 15) >> 4, 1, 1, 256, 1, 1, (256 + K) << 2, self.stream_ptr, p.ptrs, None)
        return out

    def bf16_matvec(self, x_bf16: torch.Tensor, w_bf16: torch.Tensor, out: torch.Tensor, out_f32: bool = False) -> torch.Tensor:
        N, K = w_bf16.shape
        p = self._p_bf16_mv
        v = p.vals
        v[0].value = x_bf16.data_ptr()
        v[1].value = w_bf16.data_ptr()
        v[2].value = out.data_ptr()
        v[3].value = N
        v[4].value = K
        v[5].value = 1 if out_f32 else 0
        self._launch(self.fn_bf16_mv, (N + 15) >> 4, 1, 1, 256, 1, 1, K << 2, self.stream_ptr, p.ptrs, None)
        return out

    def gate_bf16_topk(
        self, x_bf16: torch.Tensor, w_bf16: torch.Tensor, bias_f32: torch.Tensor,
        topk: int = 6, inv_temp: float = 1.0, route_scale: float = 1.5
    ) -> tuple[torch.Tensor, torch.Tensor]:
        E = w_bf16.shape[0]
        if x_bf16.ndim == 1:
            self.bf16_matvec(x_bf16, w_bf16, self._gate_logits[0, :E], out_f32=True)
            p = self._p_gate
            v = p.vals
            v[0].value = self._gate_logits.data_ptr()
            v[1].value = bias_f32.data_ptr()
            v[2].value = self._gate_ids.data_ptr()
            v[3].value = self._gate_weights.data_ptr()
            v[4].value = E
            v[5].value = topk
            v[6].value = float(inv_temp)
            v[7].value = float(route_scale)
            self._launch(self.fn_gate_topk, 1, 1, 1, 384, 1, 1, 0, self.stream_ptr, p.ptrs, None)
            return self._gate_weights[0, :topk], self._gate_ids[0, :topk]
        S = x_bf16.shape[0]
        logits = self._gate_logits[:S, :E] if E == 384 else (self._gate_logits_128[:S, :E] if E == 128 else torch.empty((S, E), dtype=torch.float32, device=self.device))
        ids = self._gate_ids[:S, :topk] if topk == 6 else (self._gate_ids_3[:S, :topk] if topk == 3 else torch.empty((S, topk), dtype=torch.int32, device=self.device))
        weights = self._gate_weights[:S, :topk] if topk == 6 else (self._gate_weights_3[:S, :topk] if topk == 3 else torch.empty((S, topk), dtype=torch.float32, device=self.device))
        self.bf16_gemm_small_m(x_bf16, w_bf16, logits, out_f32=True)
        p = self._p_gate
        v = p.vals
        v[0].value = logits.data_ptr()
        v[1].value = bias_f32.data_ptr()
        v[2].value = ids.data_ptr()
        v[3].value = weights.data_ptr()
        v[4].value = E
        v[5].value = topk
        v[6].value = float(inv_temp)
        v[7].value = float(route_scale)
        self._launch(self.fn_gate_topk, S, 1, 1, 384, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return weights, ids

    def hc_mixes_fused(
        self, x_hc: torch.Tensor, hc_fn: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor,
        sinkhorn_iters: int, norm_eps: float, hc_eps: float
    ):
        S = x_hc.shape[1]
        hc_dim = x_hc.shape[2] * x_hc.shape[3]
        if S > 1:
            # 24-block 1x-weight-read GEMM + 1-launch Sinkhorn: ~10x faster than S-block hc_mixes_fused_hc4!
            mix = self._hc_mixes_buf[:, :S]
            pm = self._p_hc_gemm_m
            vm = pm.vals
            vm[0].value = x_hc.data_ptr()
            vm[1].value = hc_fn.data_ptr()
            vm[2].value = mix.data_ptr()
            vm[3].value = hc_dim
            vm[4].value = S
            vm[5].value = norm_eps
            self._launch(self.fn_hc_gemm_m, 24, 1, 1, 256, 1, 1, 0, self.stream_ptr, pm.ptrs, None)
            return self.hc_split_sinkhorn_hc4(mix, hc_scale, hc_base, sinkhorn_iters, hc_eps)
        sl = self._hc_slot
        self._hc_slot = (sl + 1) % 3
        pre = self._hc_pre_bufs[sl][:, :S]
        post = self._hc_post_bufs[sl][:, :S]
        comb = self._hc_comb_bufs[sl][:, :S]
        p = self._p_hc_fused
        v = p.vals
        v[0].value = x_hc.data_ptr()
        v[1].value = hc_fn.data_ptr()
        v[2].value = hc_scale.data_ptr()
        v[3].value = hc_base.data_ptr()
        v[4].value = pre.data_ptr()
        v[5].value = post.data_ptr()
        v[6].value = comb.data_ptr()
        v[7].value = hc_dim
        v[8].value = sinkhorn_iters
        v[9].value = norm_eps
        v[10].value = hc_eps
        self._launch(self.fn_hc_fused, S, 1, 1, 768, 1, 1, hc_dim << 1, self.stream_ptr, p.ptrs, None)
        return pre, post, comb

    def hc_split_sinkhorn_hc4(
        self, mixes: torch.Tensor, hc_scale: torch.Tensor, hc_base: torch.Tensor, sinkhorn_iters: int = 20, eps: float = 1e-6
    ):
        b, s, _ = mixes.shape
        n = b * s
        mix_c = mixes if mixes.is_contiguous() else mixes.contiguous()
        if b == 1 and s <= 8:
            sl = self._hc_slot
            self._hc_slot = (sl + 1) % 3
            pre = self._hc_pre_bufs[sl][:, :s]
            post = self._hc_post_bufs[sl][:, :s]
            comb = self._hc_comb_bufs[sl][:, :s]
        else:
            pre = torch.empty((b, s, 4), dtype=torch.float32, device=self.device)
            post = torch.empty((b, s, 4), dtype=torch.float32, device=self.device)
            comb = torch.empty((b, s, 4, 4), dtype=torch.float32, device=self.device)
        p = self._p_hc4
        v = p.vals
        v[0].value = mix_c.data_ptr()
        v[1].value = hc_scale.data_ptr()
        v[2].value = hc_base.data_ptr()
        v[3].value = pre.data_ptr()
        v[4].value = post.data_ptr()
        v[5].value = comb.data_ptr()
        v[6].value = sinkhorn_iters
        v[7].value = eps
        self._launch(self.fn_hc4, n, 1, 1, 32, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return pre, post, comb

    def hc_pre_rmsnorm(self, x_hc: torch.Tensor, pre_mix: torch.Tensor, norm_w: torch.Tensor, eps: float) -> torch.Tensor:
        b, s, _, D = x_hc.shape
        n = b * s
        out = self._hc_norm_out[:, :s] if (b == 1 and s <= 8 and D == 5120) else torch.empty((b, s, D), dtype=torch.bfloat16, device=self.device)
        p = self._p_hc_pre
        v = p.vals
        v[0].value = x_hc.data_ptr()
        v[1].value = pre_mix.data_ptr()
        v[2].value = norm_w.data_ptr()
        v[3].value = out.data_ptr()
        v[4].value = D
        v[5].value = eps
        self._launch(self.fn_hc_pre, n, 1, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out

    def hc_post(self, x_sub: torch.Tensor, res_hc: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
        b, s, D = x_sub.shape
        n = b * s
        if b == 1 and s <= 8 and D == 5120:
            sl = self._hc_post_slot
            self._hc_post_slot = 1 - sl
            out = self._hc_post_bufs_out[sl][:, :s]
        else:
            out = torch.empty((b, s, 4, D), dtype=torch.bfloat16, device=self.device)
        p = self._p_hc_post
        v = p.vals
        v[0].value = x_sub.data_ptr()
        v[1].value = res_hc.data_ptr()
        v[2].value = post.data_ptr()
        v[3].value = comb.data_ptr()
        v[4].value = out.data_ptr()
        v[5].value = D
        self._launch(self.fn_hc_post, (D + 255) >> 8, n, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out

    def kv_norm_rope_aq_store(self, kv_raw: torch.Tensor, norm_w: torch.Tensor, freqs_f32: torch.Tensor, cache_dst: torch.Tensor, eps: float, S: int = 1):
        p = self._p_kv_store
        v = p.vals
        v[0].value = kv_raw.data_ptr()
        v[1].value = norm_w.data_ptr()
        v[2].value = freqs_f32.data_ptr()
        v[3].value = cache_dst.data_ptr()
        v[4].value = eps
        self._launch(self.fn_kv_store, S, 1, 1, 512, 1, 1, 0, self.stream_ptr, p.ptrs, None)

    def sparse_attn_dual_invrope_aq(
        self, q_bf16: torch.Tensor, win_kv: torch.Tensor, cmp_kv: torch.Tensor | None,
        cmp_idxs: torch.Tensor | None, attn_sink: torch.Tensor, freqs_1_f32: torch.Tensor,
        scale: float, n_win: int, n_cmp: int,
    ) -> torch.Tensor:
        H = q_bf16.shape[2]
        out = self._sattn_buf[:, :1] if H == 8 else torch.empty_like(q_bf16)
        p = self._p_sattn_dual
        v = p.vals
        v[0].value = q_bf16.data_ptr()
        v[1].value = win_kv.data_ptr()
        v[2].value = cmp_kv.data_ptr() if (cmp_kv is not None and n_cmp > 0) else 0
        v[3].value = cmp_idxs.data_ptr() if (cmp_idxs is not None and n_cmp > 0) else 0
        v[4].value = attn_sink.data_ptr()
        v[5].value = freqs_1_f32.data_ptr()
        v[6].value = out.data_ptr()
        v[7].value = float(scale)
        v[8].value = n_win
        v[9].value = n_cmp
        self._launch(self.fn_sattn_dual, H, 1, 1, 512, 1, 1, (512 + n_win + n_cmp) << 2, self.stream_ptr, p.ptrs, None)
        return out

    def sparse_attn_multi_invrope_aq(
        self, q_bf16: torch.Tensor, win_kv: torch.Tensor, new_kv: torch.Tensor,
        cmp_kv: torch.Tensor | None, cmp_idxs: torch.Tensor | None, attn_sink: torch.Tensor,
        freqs_s_f32: torch.Tensor, scale: float, start_pos: int, is_causal: bool,
        compress_ratio: int = 0, max_cmp: int = 0,
    ) -> torch.Tensor:
        _, S, H, _ = q_bf16.shape
        win_cap = win_kv.shape[0]
        out = self._sattn_buf[:, :S] if (H == 8 and S <= 8) else torch.empty_like(q_bf16)
        p = self._p_sattn_m
        v = p.vals
        v[0].value = q_bf16.data_ptr()
        v[1].value = win_kv.data_ptr()
        v[2].value = new_kv.data_ptr()
        v[3].value = cmp_kv.data_ptr() if (cmp_kv is not None and max_cmp > 0) else 0
        v[4].value = cmp_idxs.data_ptr() if (cmp_idxs is not None and max_cmp > 0) else 0
        v[5].value = attn_sink.data_ptr()
        v[6].value = freqs_s_f32.data_ptr()
        v[7].value = out.data_ptr()
        v[8].value = float(scale)
        v[9].value = H
        v[10].value = win_cap
        v[11].value = start_pos
        v[12].value = S
        v[13].value = 1 if is_causal else 0
        v[14].value = compress_ratio
        v[15].value = max_cmp
        smem_bytes = (512 + win_cap + S + max_cmp) << 2
        self._launch(self.fn_sattn_m, H, S, 1, 512, 1, 1, smem_bytes, self.stream_ptr, p.ptrs, None)
        return out

    def indexer_score_decode(self, q_bf16: torch.Tensor, k_bf16: torch.Tensor, weights_f32: torch.Tensor, T: int) -> torch.Tensor:
        H_loc = q_bf16.shape[0]
        scores = torch.empty((T,), dtype=torch.float32, device=self.device)
        p = self._p_idx
        v = p.vals
        v[0].value = q_bf16.data_ptr()
        v[1].value = k_bf16.data_ptr()
        v[2].value = weights_f32.data_ptr()
        v[3].value = scores.data_ptr()
        v[4].value = H_loc
        v[5].value = T
        self._launch(self.fn_idx_score, (T + 7) >> 3, 1, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return scores

    def engram_decode_s1(self, q_u8_cpu: torch.Tensor, d_f16_cpu: torch.Tensor, e8_lut: torch.Tensor, S: int = 1) -> torch.Tensor:
        nrows = S * 24
        self._eng_q_gpu[:nrows].copy_(q_u8_cpu[:nrows], non_blocking=True)
        self._eng_d_gpu[:nrows].copy_(d_f16_cpu[:nrows], non_blocking=True)
        out = self._eng_emb_gpu[:, :S]
        p = self._p_eng_dec
        v = p.vals
        v[0].value = self._eng_q_gpu.data_ptr()
        v[1].value = self._eng_d_gpu.data_ptr()
        v[2].value = e8_lut.data_ptr()
        v[3].value = out.data_ptr()
        self._launch(self.fn_eng_dec, nrows, 1, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out

    def engram_gate_inject_s1(self, h_in: torch.Tensor, kv_bf16: torch.Tensor, qk_w_f32: torch.Tensor, eps: float, S: int = 1) -> torch.Tensor:
        out = self._eng_h_out[:, :S]
        p = self._p_eng_inj
        v = p.vals
        v[0].value = h_in.data_ptr()
        v[1].value = kv_bf16.data_ptr()
        v[2].value = qk_w_f32.data_ptr()
        v[3].value = out.data_ptr()
        v[4].value = 5120
        v[5].value = eps
        self._launch(self.fn_eng_inj, 4, S, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out

    def rmsnorm(self, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        D = x.shape[-1]
        n = x.numel() // D
        if n <= 8:
            entry = self._rms_bufs.get(D)
            if entry is None:
                entry = ([torch.empty((8, D), dtype=torch.bfloat16, device=self.device) for _ in range(2)], 0)
                self._rms_bufs[D] = entry
            bufs, sl = entry
            self._rms_bufs[D] = (bufs, 1 - sl)
            out_view = bufs[sl][:n].view_as(x)
        else:
            out_view = torch.empty_like(x)
        p = self._p_rms
        v = p.vals
        v[0].value = x.data_ptr()
        v[1].value = w.data_ptr()
        v[2].value = out_view.data_ptr()
        v[3].value = D
        v[4].value = eps
        self._launch(self.fn_rms, n, 1, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out_view

    def rope_tail_inplace(self, x: torch.Tensor, freqs_f32: torch.Tensor, rd: int = 64, inverse: bool = False, vecs_per_tok: int | None = None):
        stride = x.shape[-1]
        n_vecs = x.numel() // stride
        vpt = n_vecs if vecs_per_tok is None else vecs_per_tok
        p = self._p_rope
        v = p.vals
        v[0].value = x.data_ptr()
        v[1].value = freqs_f32.data_ptr()
        v[2].value = stride
        v[3].value = rd
        v[4].value = 1 if inverse else 0
        v[5].value = vpt
        self._launch(self.fn_rope, n_vecs, 1, 1, 32, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return x

    def act_quant_inplace(self, x: torch.Tensor) -> torch.Tensor:
        n_blocks = x.numel() >> 5
        p = self._p_aq
        p.vals[0].value = x.data_ptr()
        p.vals[1].value = n_blocks
        self._launch(self.fn_aq, n_blocks, 1, 1, 32, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return x

    def fp4_act_quant_inplace(self, x: torch.Tensor, block_size: int = 32, is_e4m3_scale: bool = False) -> torch.Tensor:
        n_blocks = x.numel() // block_size
        p = self._p_fp4aq
        v = p.vals
        v[0].value = x.data_ptr()
        v[1].value = n_blocks
        v[2].value = block_size
        v[3].value = 1 if is_e4m3_scale else 0
        self._launch(self.fn_fp4aq, n_blocks, 1, 1, 32, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return x

    def fwht256(self, x_bf16: torch.Tensor) -> torch.Tensor:
        n_blk = x_bf16.numel() >> 8
        n_rows = x_bf16.numel() // 5120 if x_bf16.shape[-1] == 5120 else 999
        out = self._fwht_buf[:n_rows] if (x_bf16.shape[-1] == 5120 and n_rows <= 8) else torch.empty_like(x_bf16)
        p = self._p_fwht
        p.vals[0].value = x_bf16.data_ptr()
        p.vals[1].value = out.data_ptr()
        self._launch(self.fn_fwht, n_blk, 1, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out.view_as(x_bf16)

    def swiglu_clamp_fwht256_f32(
        self, gate_f32: torch.Tensor, up_f32: torch.Tensor, w_table: torch.Tensor | None, limit: float,
        do_fwht: bool = True, w_idx_packed: int = 0xFFFFFFFFFFFFFFFF,
    ) -> torch.Tensor:
        if gate_f32.ndim == 1:
            B_tok, M = 1, gate_f32.shape[0]
        else:
            B_tok, M = gate_f32.shape[0], gate_f32.shape[1]
        out = self._sw_buf_2304[:B_tok] if (M == 2304 and B_tok <= 8) else torch.empty((B_tok, M), dtype=torch.bfloat16, device=self.device)
        p = self._p_sw_f32
        v = p.vals
        v[0].value = gate_f32.data_ptr()
        v[1].value = up_f32.data_ptr()
        v[2].value = w_table.data_ptr() if w_table is not None else 0
        v[3].value = out.data_ptr()
        v[4].value = float(limit)
        v[5].value = 1 if do_fwht else 0
        v[6].value = w_idx_packed & 0xFFFFFFFFFFFFFFFF
        self._launch(self.fn_swiglu_f32, M >> 8, B_tok, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out

    def swiglu_clamp_bf16(self, gate_bf16: torch.Tensor, up_bf16: torch.Tensor, limit: float) -> torch.Tensor:
        N = gate_bf16.numel()
        if gate_bf16.shape[-1] == 288 and (N // 288) <= 8:
            out = self._sw_sh_288[: N // 288]
        elif gate_bf16.shape[-1] == 2304 and (N // 2304) <= 8:
            out = self._sw_buf_2304[: N // 2304]
        else:
            out = torch.empty_like(gate_bf16)
        p = self._p_sw_bf16
        v = p.vals
        v[0].value = gate_bf16.data_ptr()
        v[1].value = up_bf16.data_ptr()
        v[2].value = out.data_ptr()
        v[3].value = float(limit)
        v[4].value = N
        self._launch(self.fn_swiglu_bf16, (N + 255) >> 8, 1, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out.view_as(gate_bf16)

    # -----------------------------------------------------------------
    # v8 Wrappers: SHM Collectives, GPU-Driven Fused MoE & Dynamic-Pos
    # -----------------------------------------------------------------

    def init_shm_comm(self, shm_path: str, rank: int, world_size: int):
        import mmap as _mmap
        import os as _os
        shm_bytes = (4 * 8 * 40960 * 2) + 4096
        fd = _os.open(shm_path, _os.O_RDWR)
        mm = _mmap.mmap(fd, shm_bytes, _mmap.MAP_SHARED, _mmap.PROT_READ | _mmap.PROT_WRITE)
        arr = torch.frombuffer(mm, dtype=torch.uint8)
        dptr = CudaModule.register_zero_copy(arr)
        assert dptr is not None, "register_zero_copy failed on SHM AllReduce buffer!"
        self._shm_refs = (fd, mm, arr)
        self.shm_data_ptr = dptr
        self.shm_flags_ptr = dptr + (4 * 8 * 40960 * 2)
        self.shm_rank = rank
        self.shm_ws = world_size
        self.shm_seq.fill_(1)

    def shm_allreduce_bf16(
        self, out_bf16: torch.Tensor, in_f32: torch.Tensor | None = None, in_bf16: torch.Tensor | None = None
    ) -> torch.Tensor:
        N = out_bf16.numel()
        p = self._p_shm_ar
        v = p.vals
        v[0].value = in_f32.data_ptr() if in_f32 is not None else 0
        v[1].value = in_bf16.data_ptr() if in_bf16 is not None else 0
        v[2].value = out_bf16.data_ptr()
        v[3].value = self.shm_data_ptr
        v[4].value = self.shm_flags_ptr
        v[5].value = self.shm_seq.data_ptr()
        v[6].value = self.shm_rank
        v[7].value = self.shm_ws
        v[8].value = N
        self._launch(self.fn_shm_ar, 1, 1, 1, 512, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out_bf16

    def shm_argmax_bf16(
        self, logits_a: torch.Tensor, v_off: int, out_ids: torch.Tensor,
        logits_b: torch.Tensor | None = None, mirror_id: torch.Tensor | None = None, out_offset: int = 0
    ):
        S, V_part = logits_a.shape
        pa = self._p_loc_am
        va = pa.vals
        va[0].value = logits_a.data_ptr()
        va[1].value = logits_b.data_ptr() if logits_b is not None else 0
        va[2].value = self._loc_am_val.data_ptr()
        va[3].value = self._loc_am_idx.data_ptr()
        va[4].value = V_part
        va[5].value = v_off
        self._launch(self.fn_loc_argmax, S, 1, 1, 512, 1, 1, 0, self.stream_ptr, pa.ptrs, None)

        ps = self._p_shm_am
        vs = ps.vals
        vs[0].value = self._loc_am_val.data_ptr()
        vs[1].value = self._loc_am_idx.data_ptr()
        vs[2].value = out_ids.data_ptr()
        vs[3].value = mirror_id.data_ptr() if mirror_id is not None else 0
        vs[4].value = self.shm_data_ptr
        vs[5].value = self.shm_flags_ptr
        vs[6].value = self.shm_seq.data_ptr()
        vs[7].value = self.shm_rank
        vs[8].value = self.shm_ws
        vs[9].value = S
        vs[10].value = out_offset
        self._launch(self.fn_shm_argmax, 1, 1, 1, 32, 1, 1, 0, self.stream_ptr, ps.ptrs, None)

    def moe_e8s_2bit_gpu_driven(
        self, x_rot: torch.Tensor, gate_ids: torch.Tensor, gate_weights: torch.Tensor,
        d_c1_w1: torch.Tensor, d_sc_w1: torch.Tensor, d_sg_w1: torch.Tensor,
        d_c1_w3: torch.Tensor, d_sc_w3: torch.Tensor, d_sg_w3: torch.Tensor,
        d_c1_w2: torch.Tensor, d_sc_w2: torch.Tensor, d_sg_w2: torch.Tensor,
        y_f32: torch.Tensor, S: int, topk: int, st_e: int, en_e: int, limit: float,
    ):
        pw = self._p_moe_wl
        vw = pw.vals
        vw[0].value = gate_ids.data_ptr()
        vw[1].value = self._wl_n_uniq.data_ptr()
        vw[2].value = self._wl_loc_id.data_ptr()
        vw[3].value = self._wl_n_act.data_ptr()
        vw[4].value = self._wl_in_p.data_ptr()
        vw[5].value = self._wl_w_p.data_ptr()
        vw[6].value = S
        vw[7].value = topk
        vw[8].value = st_e
        vw[9].value = en_e
        self._launch(self.fn_moe_wl, 1, 1, 1, 32, 1, 1, 0, self.stream_ptr, pw.ptrs, None)

        pg = self._p_moe_gu
        vg = pg.vals
        vg[0].value = x_rot.data_ptr()
        vg[1].value = gate_weights.data_ptr()
        vg[2].value = d_c1_w1.data_ptr()
        vg[3].value = d_sc_w1.data_ptr()
        vg[4].value = d_sg_w1.data_ptr()
        vg[5].value = d_c1_w3.data_ptr()
        vg[6].value = d_sc_w3.data_ptr()
        vg[7].value = d_sg_w3.data_ptr()
        vg[9].value = self._wl_n_uniq.data_ptr()
        vg[10].value = self._wl_loc_id.data_ptr()
        vg[11].value = self._wl_n_act.data_ptr()
        vg[12].value = self._wl_in_p.data_ptr()
        vg[13].value = self._wl_w_p.data_ptr()
        vg[14].value = self._moe_h_rot.data_ptr()
        vg[15].value = float(limit)
        self._launch(self.fn_moe_gu, 9, 12, 1, 256, 1, 1, 42112, self.stream_ptr, pg.ptrs, None)

        pd = self._p_moe_dn
        vd = pd.vals
        vd[0].value = self._moe_h_rot.data_ptr()
        vd[1].value = d_c1_w2.data_ptr()
        vd[2].value = d_sc_w2.data_ptr()
        vd[3].value = d_sg_w2.data_ptr()
        vd[5].value = self._wl_n_uniq.data_ptr()
        vd[6].value = self._wl_loc_id.data_ptr()
        vd[7].value = self._wl_n_act.data_ptr()
        vd[8].value = self._wl_in_p.data_ptr()
        vd[9].value = y_f32.data_ptr()
        vd[10].value = S
        self._launch(self.fn_moe_dn, 160, 1, 1, 256, 1, 1, 33920, self.stream_ptr, pd.ptrs, None)

    def moe_e8s_1p5bit_gpu_driven(
        self, x_rot: torch.Tensor, gate_ids: torch.Tensor, gate_weights: torch.Tensor,
        d_c12_w1: torch.Tensor, d_sc_w1: torch.Tensor, d_sg_w1: torch.Tensor,
        d_c12_w3: torch.Tensor, d_sc_w3: torch.Tensor, d_sg_w3: torch.Tensor,
        d_c12_w2: torch.Tensor, d_sc_w2: torch.Tensor, d_sg_w2: torch.Tensor,
        shapes_1p5_bf16: torch.Tensor,
        y_f32: torch.Tensor, S: int, topk: int, st_e: int, en_e: int, limit: float,
    ):
        pw = self._p_moe_wl
        vw = pw.vals
        vw[0].value = gate_ids.data_ptr()
        vw[1].value = self._wl_n_uniq.data_ptr()
        vw[2].value = self._wl_loc_id.data_ptr()
        vw[3].value = self._wl_n_act.data_ptr()
        vw[4].value = self._wl_in_p.data_ptr()
        vw[5].value = self._wl_w_p.data_ptr()
        vw[6].value = S
        vw[7].value = topk
        vw[8].value = st_e
        vw[9].value = en_e
        self._launch(self.fn_moe_wl, 1, 1, 1, 32, 1, 1, 0, self.stream_ptr, pw.ptrs, None)

        pg = self._p_moe_gu
        vg = pg.vals
        vg[0].value = x_rot.data_ptr()
        vg[1].value = gate_weights.data_ptr()
        vg[2].value = d_c12_w1.data_ptr()
        vg[3].value = d_sc_w1.data_ptr()
        vg[4].value = d_sg_w1.data_ptr()
        vg[5].value = d_c12_w3.data_ptr()
        vg[6].value = d_sc_w3.data_ptr()
        vg[7].value = d_sg_w3.data_ptr()
        vg[8].value = shapes_1p5_bf16.data_ptr()
        vg[9].value = self._wl_n_uniq.data_ptr()
        vg[10].value = self._wl_loc_id.data_ptr()
        vg[11].value = self._wl_n_act.data_ptr()
        vg[12].value = self._wl_in_p.data_ptr()
        vg[13].value = self._wl_w_p.data_ptr()
        vg[14].value = self._moe_h_rot.data_ptr()
        vg[15].value = float(limit)
        self._launch(self.fn_moe15_gu, 9, 12, 1, 256, 1, 1, 13440, self.stream_ptr, pg.ptrs, None)
        vg[8].value = self.g_abs_ptr  # restore for 2-bit MTP layers!

        pd = self._p_moe_dn
        vd = pd.vals
        vd[0].value = self._moe_h_rot.data_ptr()
        vd[1].value = d_c12_w2.data_ptr()
        vd[2].value = d_sc_w2.data_ptr()
        vd[3].value = d_sg_w2.data_ptr()
        vd[4].value = shapes_1p5_bf16.data_ptr()
        vd[5].value = self._wl_n_uniq.data_ptr()
        vd[6].value = self._wl_loc_id.data_ptr()
        vd[7].value = self._wl_n_act.data_ptr()
        vd[8].value = self._wl_in_p.data_ptr()
        vd[9].value = y_f32.data_ptr()
        vd[10].value = S
        self._launch(self.fn_moe15_dn, 160, 1, 1, 256, 1, 1, 5184, self.stream_ptr, pd.ptrs, None)
        vd[4].value = self.g_abs_ptr  # restore for 2-bit MTP layers!

    def engram_decode_prestaged(self, layer_idx: int, e8_lut: torch.Tensor, S: int) -> torch.Tensor:
        nrows = S * 24
        out = self._eng_emb_gpu[:, :S]
        p = self._p_eng_dec
        v = p.vals
        v[0].value = self._eng_q_layers[layer_idx].data_ptr()
        v[1].value = self._eng_d_layers[layer_idx].data_ptr()
        v[2].value = e8_lut.data_ptr()
        v[3].value = out.data_ptr()
        self._launch(self.fn_eng_dec, nrows, 1, 1, 256, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return out

    def rope_tail_inplace_dyn(
        self, x: torch.Tensor, freqs_table: torch.Tensor, d_pos: torch.Tensor,
        d_pos_add: torch.Tensor | None = None, rd: int = 64, inverse: bool = False, vecs_per_tok: int = 8,
    ):
        stride = x.shape[-1]
        n_vecs = x.numel() // stride
        p = self._p_rope_dyn
        v = p.vals
        v[0].value = x.data_ptr()
        v[1].value = freqs_table.data_ptr()
        v[2].value = d_pos.data_ptr()
        v[3].value = d_pos_add.data_ptr() if d_pos_add is not None else 0
        v[4].value = stride
        v[5].value = rd
        v[6].value = 1 if inverse else 0
        v[7].value = vecs_per_tok
        self._launch(self.fn_rope_dyn, n_vecs, 1, 1, 32, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return x

    def kv_norm_rope_aq_store_dyn(
        self, kv_raw: torch.Tensor, norm_w: torch.Tensor, freqs_table: torch.Tensor,
        d_pos: torch.Tensor, dst_buf: torch.Tensor, eps: float, S: int,
        d_pos_add: torch.Tensor | None = None, d_limit_cnt: torch.Tensor | None = None, ring_cap: int = 0,
    ):
        p = self._p_kv_dyn
        v = p.vals
        v[0].value = kv_raw.data_ptr()
        v[1].value = norm_w.data_ptr()
        v[2].value = freqs_table.data_ptr()
        v[3].value = d_pos.data_ptr()
        v[4].value = d_pos_add.data_ptr() if d_pos_add is not None else 0
        v[5].value = d_limit_cnt.data_ptr() if d_limit_cnt is not None else 0
        v[6].value = dst_buf.data_ptr()
        v[7].value = ring_cap
        v[8].value = eps
        self._launch(self.fn_kv_store_dyn, S, 1, 1, 512, 1, 1, 0, self.stream_ptr, p.ptrs, None)

    def sparse_attn_multi_dyn(
        self, q_bf16: torch.Tensor, win_kv: torch.Tensor, new_kv: torch.Tensor,
        cmp_kv: torch.Tensor | None, attn_sink: torch.Tensor, freqs_table: torch.Tensor,
        d_pos: torch.Tensor, scale: float, is_causal: bool, compress_ratio: int = 0,
        d_pos_add: torch.Tensor | None = None, max_cmp_smem: int = 512,
    ) -> torch.Tensor:
        _, S, H, _ = q_bf16.shape
        win_cap = win_kv.shape[0]
        out = self._sattn_buf[:, :S] if (H == 8 and S <= 8) else torch.empty_like(q_bf16)
        p = self._p_sattn_dyn
        v = p.vals
        v[0].value = q_bf16.data_ptr()
        v[1].value = win_kv.data_ptr()
        v[2].value = new_kv.data_ptr()
        v[3].value = cmp_kv.data_ptr() if (cmp_kv is not None and compress_ratio > 0) else 0
        v[4].value = attn_sink.data_ptr()
        v[5].value = freqs_table.data_ptr()
        v[6].value = d_pos.data_ptr()
        v[7].value = d_pos_add.data_ptr() if d_pos_add is not None else 0
        v[8].value = out.data_ptr()
        v[9].value = float(scale)
        v[10].value = H
        v[11].value = win_cap
        v[12].value = S
        v[13].value = 1 if is_causal else 0
        v[14].value = compress_ratio
        smem_bytes = (512 + win_cap + S + (max_cmp_smem if compress_ratio > 0 else 0)) << 2
        self._launch(self.fn_sattn_dyn, H, S, 1, 512, 1, 1, smem_bytes, self.stream_ptr, p.ptrs, None)
        return out

    def compressor_r2_pool_store_dyn(
        self, kv_new: torch.Tensor, sc_new: torch.Tensor, kv_state: torch.Tensor, sc_state: torch.Tensor,
        norm_w: torch.Tensor, freqs_table: torch.Tensor, d_pos: torch.Tensor, cmp_cache: torch.Tensor,
        S: int, eps: float,
    ) -> torch.Tensor:
        p = self._p_cmp_r2
        v = p.vals
        v[0].value = kv_new.data_ptr()
        v[1].value = sc_new.data_ptr()
        v[2].value = kv_state.data_ptr()
        v[3].value = sc_state.data_ptr()
        v[4].value = norm_w.data_ptr()
        v[5].value = freqs_table.data_ptr()
        v[6].value = d_pos.data_ptr()
        v[7].value = self._cmp_lat_pre.data_ptr()
        v[8].value = cmp_cache.data_ptr()
        v[9].value = S
        v[10].value = eps
        self._launch(self.fn_cmp_r2_dyn, 4, 1, 1, 512, 1, 1, 0, self.stream_ptr, p.ptrs, None)
        return self._cmp_lat_pre

    def store_cmp_r1_dyn(self, latent_pre: torch.Tensor, freqs_table: torch.Tensor, d_pos: torch.Tensor, cmp_cache: torch.Tensor, S: int):
        p = self._p_cmp_r1
        v = p.vals
        v[0].value = latent_pre.data_ptr()
        v[1].value = freqs_table.data_ptr()
        v[2].value = d_pos.data_ptr()
        v[3].value = cmp_cache.data_ptr()
        self._launch(self.fn_cmp_r1_dyn, S, 1, 1, 512, 1, 1, 0, self.stream_ptr, p.ptrs, None)

    def store_k_cache_dyn(self, k_in: torch.Tensor, freqs_table: torch.Tensor, d_pos: torch.Tensor, k_cache: torch.Tensor, S: int, ratio: int):
        max_n = S if ratio == 1 else 4
        p = self._p_kcache_dyn
        v = p.vals
        v[0].value = k_in.data_ptr()
        v[1].value = freqs_table.data_ptr()
        v[2].value = d_pos.data_ptr()
        v[3].value = k_cache.data_ptr()
        v[4].value = S
        v[5].value = ratio
        self._launch(self.fn_kcache_dyn, max_n, 1, 1, 128, 1, 1, 0, self.stream_ptr, p.ptrs, None)

    def commit_verify_all_dyn(
        self, d_win: torch.Tensor, d_stg: torch.Tensor, d_kvs: torch.Tensor, d_scs: torch.Tensor,
        d_pkv: torch.Tensor, d_psc: torch.Tensor, d_pos: torch.Tensor, d_acc: torch.Tensor,
        n_layers: int = 40, win_cap: int = 128,
    ):
        p = self._p_commit_all
        v = p.vals
        v[0].value = d_win.data_ptr()
        v[1].value = d_stg.data_ptr()
        v[2].value = d_kvs.data_ptr()
        v[3].value = d_scs.data_ptr()
        v[4].value = d_pkv.data_ptr()
        v[5].value = d_psc.data_ptr()
        v[6].value = d_pos.data_ptr()
        v[7].value = d_acc.data_ptr()
        v[8].value = win_cap
        self._launch(self.fn_commit_all, n_layers, 1, 1, 512, 1, 1, 0, self.stream_ptr, p.ptrs, None)
