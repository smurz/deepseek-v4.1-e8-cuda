# deepseek-v4.1-e8-cuda

**Run `DeepSeek-V4.1-Flash-1214` (`760B` parameters, `~560 GB` mixed FP4/FP8 → `146.5 – 184.7 GB`) at up to `23.8 tok/s` across `8 × 16 GB RTX A4000` PCIe GPUs (no NVLink, no `nvcc`, no TileLang).**

`deepseek-v4.1-e8-cuda` is a **Block-FWHT + 8D $E_8$ lattice quantization codec** and **zero-`nvcc` NVRTC CUDA distributed inference engine** built specifically for the `DeepSeek-V4.1-Flash-1214` architecture (40 layers × 384 routed MoE experts, 768M-row `Engram` N-gram memory, Hyper-Connections `hc=4`, compressed-latent Sparse MLA + Indexer, and native 3-layer `DSpark/MTP` speculative drafting with a 5-token Markov head).

> **Pre-compressed weights on Hugging Face:** [`mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA`](https://huggingface.co/mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA)  
> **Companion 35B single-GPU project:** [`smurz/qwen4-e8-cuda`](https://github.com/smurz/qwen4-e8-cuda)

---

## Highlights

- **Two unified $E_8$ compression tracks** sharing the same lossless FP8/BF16 backbone (`10.25 GB`), `1.0625-bit` spherical $E_8$ Engram (`26.43 GB`), and `2-bit` 3-layer MTP (`3.61 GB`):
  - **Track 1 — `2-bit` (`184.68 GB`, near-lossless):** `E8S` `2.125 bpp` MoE (`rel_err = 0.295`), **WikiText-2 Raw PPL `6.16`** (vs `6.13` FP32-head reference), **`28/40`** Main MoE + **`3/3`** MTP resident in `15.56 GB` VRAM/GPU + `12/40` NUMA-pinned Zero-Copy PCIe layers → **`18.1 – 19.2 tok/s`** on code, math & Engram queries (`40×` faster than baseline PyTorch).
  - **Track 2 — `1.56-bit` (`146.46 GB`, 100% all-40L VRAM):** `E8S-H8` Lloyd-Max `1.5625 bpp` MoE (`256` shapes × `16` Hamming-8 signs, **4 KB BF16 SMEM**, `12-bit` packed `3×int32`/64 weights + blk-128 FP8 scale), **ALL `40/40` Main MoE + `3/3` 2-bit MTP permanently in `16.19 GB` VRAM/GPU (0 PCIe offload)**, **25 s startup** → **`20.8 – 23.8 tok/s`** (`50×` faster than baseline), coherent code/math/Engram generation at an honest WikiText-2 PPL trade-off (`9.33`).
- **Custom runtime-compiled NVRTC CUDA C++ engine (`sm_86+`, zero `nvcc`, zero TileLang, PTX disk cache):**
  - **Zero-sync GPU-driven 3-kernel MoE:** `moe_build_worklist` + fused `w1 + w3 + SwiGLU + clamp + weight + FWHT_256` + fused `w2` (`0` `.tolist()` syncs, `0` Python loops; `46.4 ms` for all 40 layers at `S=6` on 1.56-bit VRAM).
  - **Hardware-coherent Mapped-SHM BF16 AllReduce & Argmax over PCIe (no NVLink):** Vectorized `uint4` writes + non-posted PCIe read-flush (`ld.global.cv`) + native Ampere `st.release.sys` / `ld.acquire.sys` barriers — **`12.5 ms` for `80×` `[6, 5120]` AllReduces across 8 GPUs** (`2.4×` faster than NCCL Ring, `0.0000e+00` verified across 160 random rounds, 100% `CUDAGraph`-native).
  - **Full `torch.cuda.CUDAGraph` capture** of all **40 Main layers (`Verify S=6`)** and all **3 MTP layers + 5-step Markov loop (`Draft S=5`)** using GPU-side dynamic `d_pos`/`d_acc` pointers + 1-launch 40-layer `commit_verify_all_dyn` (`draft = 11.3–12.2 ms`, pure `verify_graph = 138.9 ms` on Track 2).
  - **Zero-LUT analytical `1.0625-bit` spherical $E_8$ Engram:** Compresses both `384M × 256` FP8 tables (`~210 GB → 26.43 GB`) into shared OS page-cache `mmap` (0 GPU VRAM, `8 KB` decode LUT, exact factual recall).
  - **Streaming `/dev/shm` 8-GPU compressors:** Compress directly from Hugging Face MXFP4/FP8 shards in RAM disk without storing the `~560 GB` upstream checkpoint on SSD.

---

## Benchmarks (`8 × NVIDIA RTX A4000 16 GB`, PCIe Gen4, No NVLink)

Measured on dual-socket AMD EPYC 7513 (`251 GiB` RAM, Ubuntu Linux, greedy `temp=0`, `max_seq_len=1024`, warm OS page cache for Engram). Perplexity measured on held-out `wikitext-2-raw-v1` (`4,088` tokens, `seq_len=512`).

### Progression & Head-to-Head Comparison

| Version / Track | MoE Format | VRAM Layers | Disk (+MTP) | GPU0 VRAM | WikiText-2 PPL | Code (RU+Py) | Math | Engram | EN Prose |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` (PyTorch+Triton) | E8S 2.125b | 24 / 40 | 184.7 GB | 14.30 GB | `6.13` | 0.48 tok/s | — | — | 0.48 tok/s |
| `v6` (Stage-1 NVRTC) | E8S 2.125b | 25 / 40 | 184.7 GB | 14.10 GB | `6.13` | 3.85 tok/s | — | — | 3.85 tok/s |
| `v7` (+3L MTP eager) | E8S 2.125b | 25 / 40 | 184.7 GB | 14.65 GB | `6.13` | 10.51 tok/s | 8.28 tok/s | 7.82 tok/s | 6.16 tok/s |
| **Track 1 (`v8` 2-bit)** | **E8S 2.125b** | **28 / 40** | **184.7 GB** | **15.56 GB** | **`6.16`** | **19.17 tok/s** | **18.90 tok/s** | **18.07 tok/s** | **9.37 tok/s** |
| **Track 2 (`v8` 1.56-bit)** | **E8S-H8 1.56b** | **40 / 40** | **146.5 GB** | **16.19 GB** | **`9.33`** | **23.84 tok/s** | **23.39 tok/s** | **20.77 tok/s** | **11.60 tok/s** |

### Latency & Speculative Acceptance Breakdown

| Track | Startup | Draft 3L (`S=5`) | Verify 40L (`S=6`) | Avg Accepted (`max 6`) | Quality Note |
|---|---:|---:|---:|---:|---|
| **Track 1 (`2-bit`)** | 49.3 s | 11.4 – 12.8 ms | 168.8 – 209.9 ms | 2.13 – 3.81 / 6 | Near-lossless (`PPL 6.16`), recommended default |
| **Track 2 (`1.56-bit`)** | **25.0 s** | **11.3 – 12.2 ms** | **142.4 – 157.5 ms** | **2.05 – 4.08 / 6** | 100% VRAM, coherent code/math/Engram (`PPL 9.33`) |

---

## Codec Architecture

1. **Lossless Backbone (`10.25 GB`):** Attention (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`), Sparse Indexer, Shared Experts, Hyper-Connections (`hc_mult=4`), Embeddings, LM Head, and MTP backbone kept in original MXFP8/BF16/FP32.
2. **768M-Row Engram N-Gram Tables (`26.43 GB`, `1.0625 bpp`):** Orthonormal `H_256` Block-FWHT followed by an analytical **256-point unit-sphere $E_8$** quantizer (`112` Type-A roots `±1/√2` + `128` Type-B even-parity roots `±1/√8` + `16` orthoplex axes `±1` = `1 byte`/8 weights) + `1 × FP16` radial scale per 256-dim row. Stored as flat `mmap` binaries (`engram_L{1,14}_{q,d}.bin`) shared across all 8 ranks in host RAM.
3. **Track 1 Main MoE (`144.39 GB`) + 3L MTP (`3.61 GB`) — `E8S 2.125 bpp`:** `H_256` Block-FWHT + Bennett power-companded spherical $E_8$ (`4,096` shapes × `16` `[8,4,4]` extended Hamming signs = `65,536` points = `16 bits`/8 weights) + per-64 global-normalized `FP8 e4m3fn` scales (`rel_err = 0.295`).
4. **Track 2 Main MoE (`106.17 GB`, `13.27 GB/GPU`) — `E8S-H8 Lloyd-Max 1.5625 bpp`:** `H_256` Block-FWHT + `256` Lloyd-Max-optimized 8D shapes (initialized from permutation-symmetric $E_8$ shells, trained on 4M real FWHT-rotated DeepSeek MXFP4 vectors) × `16` Hamming-8 signs = `4,096` points (`12 bits`/8 weights, bit-packed as `3 × int32` per 64 weights) + per-128 global-normalized `FP8 e4m3fn` scales (`rel_err = 0.40800`). Stored as a **4 KB BF16 SMEM table** for 3–4× higher SM occupancy than 2-bit.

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

### 2. Download Pre-Compressed Weights from Hugging Face

Weights for both tracks live in a single repository **[`mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA`](https://huggingface.co/mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA)** — download **only the track you want**:

```bash
# Track 1 (184.7 GB) — Near-lossless 2-bit (PPL 6.16, 18-19 tok/s on 8x 16 GB)
hf download mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA --local-dir dsv41_e8 \
  --exclude "moe_e8_1p5bit/*"

# Track 2 (146.5 GB) — 100% All-40L VRAM 1.56-bit (PPL 9.33, 21-24 tok/s on 8x 16 GB)
hf download mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA --local-dir dsv41_e8 \
  --exclude "moe_e8_2bit/layer_*"
```

> **Performance tip:** Pre-warm the `26.1 GB` Engram `mmap` files into host RAM page cache once after download/reboot (takes ~10–60 s on NVMe and avoids ~150 ms/step cold page faults):
> ```bash
> cat dsv41_e8/engram_L1_q.bin dsv41_e8/engram_L1_d.bin \
>     dsv41_e8/engram_L14_q.bin dsv41_e8/engram_L14_d.bin > /dev/null
> ```

### 3. Run Inference

```bash
# Track 1: 2-bit near-lossless (auto-selects 28/40 VRAM layers + 3/3 MTP + CUDA Graphs)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --mode demo --spec --max-seq-len 1024

# Track 2: 1.56-bit 100% all-VRAM (auto-selects 40/40 VRAM layers + 3/3 MTP + CUDA Graphs)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-bits 1.5 --mode demo --spec --max-seq-len 1024

# Custom prompt
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --mode demo --spec --max-seq-len 1024 \
  --prompt "Explain how the E8 lattice achieves optimal 8D sphere packing."

# Evaluate WikiText-2 Raw PPL (4,088 tokens, seq_len=512)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --mode ppl --ppl-file wikitext2_test.txt --ppl-tokens 4096
```

> If you have `8 × 24 GB` (or larger) GPUs, pass `--vram-moe-layers 40` even on Track 1 (`2-bit`) to keep all 40 layers of near-lossless 2-bit weights permanently in VRAM!

### 4. Or Compress `deepseek-ai/DeepSeek-V4.1-Flash-1214` Yourself

All compressors stream shards through `/dev/shm` RAM disk (`~30 GB` peak transient RAM, zero temporary SSD usage) and are 100% crash-resumable:

```bash
# 1. Compress both 384M-row Engram tables (shards 01 & 48 -> 26.4 GB)
python compress_ds_engram_1bit.py --out-dir dsv41_e8

# 2. Compress Track 1: 40L Main MoE + 3L MTP (E8S 2.125-bit) + lossless FP8/BF16 backbone
python compress_ds_moe_2bit.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 2

# 3. (Optional) Compress Track 2: 40L Main MoE (E8S-H8 Lloyd-Max 1.5625-bit, ~32 min on 8x A4000)
python compress_ds_moe_1p5bit.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 3
```

---

## Repository Contents

| File | Description |
|---|---|
| [`run_ds_e8.py`](run_ds_e8.py) | 8-GPU distributed inference runtime (CUDA Graphs, NUMA pinning, DSpark/MTP speculative decoding, WikiText-2 PPL) |
| [`ds_nvrtc.py`](ds_nvrtc.py) | Runtime-compiled NVRTC CUDA C++ kernels (2-bit & 1.56-bit GPU-driven MoE, coherent SHM BF16 AllReduce/Argmax, 24-block HC, dynamic-`d_pos` MLA/Compressor/Engram, PTX cache) |
| [`ds_kernels.py`](ds_kernels.py) | Exact MXFP8/MXFP4 activation quantizers, chunked prefill FP8 linear, sparse attention & analytical Engram LUT |
| [`ds_e8_codec.py`](ds_e8_codec.py) | Block-FWHT, `E8S` 2.125-bit, `1.0625-bit` spherical $E_8$, and `E8S-H8` Lloyd-Max 1.5625-bit 12-bit packing codec |
| [`compress_ds_engram_1bit.py`](compress_ds_engram_1bit.py) | Streaming GPU compressor for the 768M-row Engram tables |
| [`compress_ds_moe_2bit.py`](compress_ds_moe_2bit.py) | 8-GPU `/dev/shm` streaming compressor for Track 1 (2.125-bit MoE + MTP + lossless backbone) |
| [`compress_ds_moe_1p5bit.py`](compress_ds_moe_1p5bit.py) | 8-GPU `/dev/shm` streaming compressor for Track 2 (1.5625-bit all-VRAM MoE) |
| [`inference_config.json`](inference_config.json) | Upstream `DeepSeek-V4.1-Flash-1214` inference architecture config (MIT) |
| [`encoding/encoding.py`](encoding/encoding.py) | Upstream `DeepSeek-V4.1-Flash-1214` chat message encoder (MIT) |
| [`test_v6_parity.py`](test_v6_parity.py) | Isolated NVRTC kernel bit-parity verification suite (`S=6` vs `S=1`) |

---

## Credits & License

- **Base model:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) by DeepSeek AI (MIT License).
- **Code & codec:** MIT License — see [`LICENSE`](LICENSE).
