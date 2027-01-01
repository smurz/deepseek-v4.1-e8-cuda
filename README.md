# deepseek-v4.1-e8-cuda

**Run `DeepSeek-V4.1-Flash-1214` (`760B` parameters, `~560 GB` mixed FP4/FP8 → `146.5 – 193.4 GB`) at up to `23.8 tok/s` across `8 × 16 GB RTX A4000` PCIe GPUs (no NVLink, no `nvcc`, no TileLang) — now upgraded to the v2.0 24D Algebraic Leech ($\Lambda_{24}$) lattice architecture (`PPL = 5.74`, `19.4 – 21.4 tok/s`).**

`deepseek-v4.1-e8-cuda` is a **Block-FWHT + 24D Leech ($\Lambda_{24}$) & 8D $E_8$ lattice quantization codec** and **zero-`nvcc` NVRTC CUDA distributed inference engine** built specifically for the `DeepSeek-V4.1-Flash-1214` architecture (40 layers × 384 routed MoE experts, 768M-row `Engram` N-gram memory, Hyper-Connections `hc=4`, compressed-latent Sparse MLA + Indexer, and native 3-layer `DSpark/MTP` speculative drafting with a 5-token Markov head).

> **Pre-compressed weights on Hugging Face:** [`mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA`](https://huggingface.co/mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA)  
> **Companion 35B single-GPU project:** [`smurz/qwen4-e8-cuda`](https://github.com/smurz/qwen4-e8-cuda)

---

## What's New in v2.0 — 24D Algebraic Odd-Leech ($\Lambda_{24}$, `L24S`) Architecture

- **24D Algebraic Odd-Leech MoE (`L24S`, `2.250 bpp`, `156.71 GB` for 40L Main + 3L MTP):**
  - Replaces 8D $E_8$ with an exact **48-bit algebraic spherical Odd-Leech ($\Lambda_{24}$)** codebook (`173` odd multisets $m \le 14$ = `68,719,442,440` shapes × `4,096` Extended Binary Golay $\mathcal{G}_{24}$ codewords = **`281.47 trillion`** exact Leech lattice points) + `6-bit` per-24D uniform radial gain (`3 × 8` tiling: exact `0`-pad on `w1/w3 [2304, 5120] → [768, 640]`, `0.02%` pad on `w2 [5120, 2304] → [1707, 288]`).
  - **Pure data-free (`0` calibration data, `0` overfitting):** cuts MoE weight MSE by **`-23.2%`** across all 40 Main layers (`rel_err = 0.2598` vs `0.2964` for `E8S 2.125-bit`) and slashes held-out **WikiText-2 Raw PPL (`4,088` tok) by `-0.4168`** from **`6.1568` → `5.7400`**!
- **Ultra-Low-SMEM Fused `sm_86+` Leech-24D GPU-Driven MoE Kernels ([`ds_leech24_kernels.py`](ds_leech24_kernels.py)):**
  - Exploits $\mathcal{G}_{24}$ linearity (`s_glo[64] ^ s_ghi[64]` = **256-byte** Golay table) + compact 40-byte metadata (`173 × 40 = 6.92 KB`) → **ONLY `10.7 KB` static SMEM** (vs `42.1 KB` in `E8S 2-bit` → `100%` Ampere SM occupancy!).
  - Zero integer divisions (`__umul64hi` / `__umulhi`), zero-I2F nested bitmasks, **ILP=2 paired `w1+w3` decoding** (single `uint4` `x_rot` load per column tile), dedicated `B_tok == 1` fast path, and `100%` `CUDAGraph` + NUMA Zero-Copy PCIe compatibility.
  - **Faster AND dramatically higher quality than `E8S 2-bit`:** `3L Leech-24D MTP draft` drops **`12.1 ms → 7.9 – 8.9 ms` (`1.48×` faster!)**, speculative acceptance rises to **`3.93 – 4.05 / 6`**, and live decode reaches **`19.4 – 21.4 tok/s`** on `8 × 16 GB RTX A4000` (`27/40` VRAM + `13/40` NUMA PCIe, `15.93 GB` VRAM)!

---

## Benchmarks (`8 × NVIDIA RTX A4000 16 GB`, PCIe Gen4, No NVLink)

Measured on dual-socket AMD EPYC 7513 (`251 GiB` RAM, Ubuntu Linux, greedy `temp=0`, warm OS page cache for Engram). Perplexity measured on held-out `wikitext-2-raw-v1` (`4,088` tokens, `seq_len=512`).

### Progression & Head-to-Head Comparison

| Version / Track | MoE Format | VRAM Layers | Disk (+MTP) | GPU0 VRAM | WikiText-2 PPL | Code (RU+Py) | Math | Engram | EN Prose |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` (PyTorch+Triton) | E8S 2.125b | 24 / 40 | 184.7 GB | 14.30 GB | `6.13` | 0.48 tok/s | — | — | 0.48 tok/s |
| `v6` (Stage-1 NVRTC) | E8S 2.125b | 25 / 40 | 184.7 GB | 14.10 GB | `6.13` | 3.85 tok/s | — | — | 3.85 tok/s |
| `v7` (+3L MTP eager) | E8S 2.125b | 25 / 40 | 184.7 GB | 14.65 GB | `6.13` | 10.51 tok/s | 8.28 tok/s | 7.82 tok/s | 6.16 tok/s |
| **Track 1 (`v8` E8 2-bit)** | **E8S 2.125b** | **28 / 40** | **184.7 GB** | **15.56 GB** | **`6.1568`** | 19.17 tok/s | 18.90 tok/s | 18.07 tok/s | 9.37 tok/s |
| **Track 1 (`v9` Leech-24D)** | **L24S 2.250b** | **27 / 40** | **193.4 GB** | **15.93 GB** | **`5.7400`** | **19.43 – 21.43 tok/s** | **19.74 – 20.87 tok/s** | **16.65 – 18.67 tok/s** | **10.50 – 13.15 tok/s** |
| **Track 2 (`v8` E8 1.56-bit)** | **E8S-H8 1.56b** | **40 / 40** | **146.5 GB** | **16.19 GB** | **`9.3288`** | **23.84 tok/s** | **23.39 tok/s** | **20.77 tok/s** | **11.60 tok/s** |

*Leech-24D speed ranges show 160-token cold-to-warm `demo --spec` (`19.43 / 19.74 tok/s`, `verify=187–193 ms`) and fully-warm `spec_check` (`21.43 / 20.87 / 18.67 / 13.15 tok/s`, `verify=155–170 ms`, `draft=7.9–8.4 ms`).*

### Latency & Speculative Acceptance Breakdown

| Track | Startup | Draft 3L (`S=5`) | Verify 40L (`S=6`) | Avg Accepted (`max 6`) | Quality Note |
|---|---:|---:|---:|---:|---|
| **v2.0 Leech-24D (`L24S 2.25b`)** | 59.0 s | **7.9 – 8.9 ms** | **155.0 – 193.0 ms** | **2.26 – 4.05 / 6** | **Best quality (`PPL 5.7400`), recommended default!** |
| Track 1 (`E8S 2.125b`) | 49.3 s | 11.4 – 12.8 ms | 168.8 – 209.9 ms | 2.13 – 3.81 / 6 | Near-lossless 8D $E_8$ (`PPL 6.1568`) |
| Track 2 (`E8S-H8 1.56b`) | **25.0 s** | 11.3 – 12.2 ms | **142.4 – 157.5 ms** | **2.05 – 4.08 / 6** | 100% VRAM (`40/40`), `PPL 9.3288` |

---

## Codec Architecture

1. **Lossless Backbone (`10.25 GB`):** Attention (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`), Sparse Indexer, Shared Experts, Hyper-Connections (`hc_mult=4`), Embeddings, LM Head, and MTP backbone kept in original MXFP8/BF16/FP32.
2. **768M-Row Engram N-Gram Tables (`26.43 GB`, `1.0625 bpp`):** Orthonormal `H_256` Block-FWHT followed by an analytical **256-point unit-sphere $E_8$** quantizer (`112` Type-A roots `±1/√2` + `128` Type-B even-parity roots `±1/√8` + `16` orthoplex axes `±1` = `1 byte`/8 weights) + `1 × FP16` radial scale per 256-dim row. Stored as flat `mmap` binaries (`engram_L{1,14}_{q,d}.bin`) shared across all 8 ranks in host RAM.
3. **v2.0 24D Leech MoE (`152.89 GB` Main + `3.82 GB` 3L MTP = `156.71 GB`) — `L24S 2.250 bpp`:** `H_256` Block-FWHT + `3 × 8` tiling + exact 48-bit Algebraic Spherical Odd-Leech (`173` odd multisets $m \le 14$ = `68.72B` shapes × `4,096` Golay $\mathcal{G}_{24}$ codewords = `281.47T` points) + `6-bit` per-24D uniform radial gain (`16 × 6` bits packed into `3 × int32`) + per-expert `FP16 [g_lo, g_step]` (`rel_err = 0.2598`, **`-23.2%` MSE vs `E8S`**, `0.00e+00` roundtrip error).
4. **Legacy 8D $E_8$ Tracks:** `E8S 2.125 bpp` (`148.00 GB`, `rel_err = 0.296`) and `E8S-H8` Lloyd-Max `1.5625 bpp` (`106.17 GB`, `40/40` all-VRAM, `rel_err = 0.408`) remain fully supported via `--moe-mode e8_2bit` / `--moe-mode e8_1p5bit`.

---

## Quick Start

### 1. Environment

Requires Linux, Python 3.11+, 8 × NVIDIA Ampere/Ada/Hopper GPUs (`≥ 16 GB` VRAM each), CUDA 12 runtime libraries (`libnvrtc.so`), and PyTorch 2.5+:

```bash
git clone https://github.com/smurz/deepseek-v4.1-e8-cuda.git
cd deepseek-v4.1-e8-cuda
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Inference

```bash
# v2.0 Leech-24D L24S (auto-detected if moe_leech24_2bit/ exists; 27/40 VRAM + 3/3 L24S MTP + CUDA Graphs)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode leech24 --mode demo --spec --max-seq-len 1024

# Legacy E8S 2-bit (28/40 VRAM + 3/3 MTP + CUDA Graphs)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode e8_2bit --mode demo --spec --max-seq-len 1024

# Track 2: E8S-H8 1.56-bit (40/40 all-VRAM + 3/3 MTP + CUDA Graphs)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode e8_1p5bit --mode demo --spec --max-seq-len 1024

# Evaluate WikiText-2 Raw PPL (4,088 tokens, seq_len=512)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode leech24 --mode ppl --ppl-file wikitext2_test.txt --ppl-tokens 4096
```

### 3. Compress `deepseek-ai/DeepSeek-V4.1-Flash-1214` to 24D Leech (`L24S`) Yourself

All compressors stream original MXFP4/FP8 shards through `/dev/shm` RAM disk (`~22 GB` peak transient RAM, zero temporary SSD usage) and are 100% crash-resumable:

```bash
# 1. Compress both 384M-row Engram tables (shards 01 & 48 -> 26.4 GB)
python compress_ds_engram_1bit.py --out-dir dsv41_e8

# 2. Extract lossless FP8/BF16 backbone (or run compress_ds_moe_2bit.py if you also want E8S 2-bit)
python compress_ds_moe_2bit.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 2

# 3. Compress 40L Main MoE + 3L MTP to 24D Leech L24S (2.250 bpp, ~37 min on 8x RTX A4000!)
python compress_ds_moe_leech24.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 3 --n-radii 6
```

---

## Repository Contents

| File | Description |
|---|---|
| [`run_ds_e8.py`](run_ds_e8.py) | 8-GPU distributed inference runtime (`leech24`, `e8_2bit`, `e8_1p5bit`, CUDA Graphs, NUMA pinning, DSpark/MTP, WikiText-2 PPL) |
| [`ds_leech24_codec.py`](ds_leech24_codec.py) | Exact 48-bit Algebraic Spherical Odd-Leech (`L24S`) + $\mathcal{G}_{24}$ linear-Golay GPU encoder/decoder + 6-bit gain packer (`2.250 bpp`, `0.00e+00` roundtrip) |
| [`ds_leech24_kernels.py`](ds_leech24_kernels.py) | Fused `sm_86+` 10.7 KB SMEM GPU-driven Leech-24D MoE CUDA kernels (256B linear Golay, ILP=2 paired `w1+w3`, `w2` accumulator, prefill matrix decoder) |
| [`compress_ds_moe_leech24.py`](compress_ds_moe_leech24.py) | 8-GPU `/dev/shm` streaming compressor for 40L Main + 3L MTP 24D Leech (`L24S`, `156.71 GB`) |
| [`ds_nvrtc.py`](ds_nvrtc.py) | Runtime-compiled NVRTC CUDA C++ kernels (E8 2-bit & 1.56-bit MoE, coherent SHM BF16 AllReduce/Argmax, 24-block HC, dynamic-`d_pos` MLA/Compressor/Engram, PTX cache) |
| [`ds_kernels.py`](ds_kernels.py) | Exact MXFP8/MXFP4 activation quantizers, chunked prefill FP8 linear, sparse attention & analytical Engram LUT |
| [`ds_e8_codec.py`](ds_e8_codec.py) | Block-FWHT, `E8S` 2.125-bit, `1.0625-bit` spherical $E_8$, and `E8S-H8` Lloyd-Max 1.5625-bit 12-bit packing codec |
| [`compress_ds_engram_1bit.py`](compress_ds_engram_1bit.py) | Streaming GPU compressor for the 768M-row Engram tables |
| [`compress_ds_moe_2bit.py`](compress_ds_moe_2bit.py) | 8-GPU `/dev/shm` streaming compressor for 8D `E8S` 2.125-bit MoE + lossless backbone |
| [`compress_ds_moe_1p5bit.py`](compress_ds_moe_1p5bit.py) | 8-GPU `/dev/shm` streaming compressor for 8D `E8S-H8` 1.5625-bit all-VRAM MoE |
| [`inference_config.json`](inference_config.json) | Upstream `DeepSeek-V4.1-Flash-1214` inference architecture config (MIT) |
| [`encoding/encoding.py`](encoding/encoding.py) | Upstream `DeepSeek-V4.1-Flash-1214` chat message encoder (MIT) |
| [`test_v6_parity.py`](test_v6_parity.py) | Isolated NVRTC kernel bit-parity verification suite (`S=6` vs `S=1`) |

---

## Credits & License

- **Base model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) by DeepSeek AI (MIT License).
- **Code & codec:** MIT License — see [`LICENSE`](LICENSE).
