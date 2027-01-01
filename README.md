# deepseek-v4.1-e8-cuda

**Run `DeepSeek-V4.1-Flash-1214` (`760B` parameters, `~560 GB` mixed FP4/FP8 → `148.2 – 193.4 GB`) at up to `37.2 tok/s` across `8 × 16 GB RTX A4000` PCIe GPUs (no NVLink, no `nvcc`, no TileLang) — powered by the v2.0 24D Algebraic Leech ($\Lambda_{24}$) lattice architecture (`L24S-48`: `93.29%` HumanEval / `97.0%` GSM8K / `PPL 5.74`; All-VRAM `L24A-38`: `91.46%` HumanEval / `96.0%` GSM8K / `37.2 tok/s`).**

`deepseek-v4.1-e8-cuda` is a **Block-FWHT + 24D Leech ($\Lambda_{24}$) & 8D $E_8$ lattice quantization codec** and **zero-`nvcc` NVRTC CUDA distributed inference engine** built specifically for the `DeepSeek-V4.1-Flash-1214` architecture (40 layers × 384 routed MoE experts, 768M-row `Engram` N-gram memory, Hyper-Connections `hc=4`, compressed-latent Sparse MLA + Indexer, and native 3-layer `DSpark/MTP` speculative drafting with a 5-token Markov head).

> **Pre-compressed weights on Hugging Face:** [`mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA`](https://huggingface.co/mur3ai/DeepSeek-V4.1-Flash-1214-E8-CUDA)  
> **Companion 35B single-GPU project:** [`smurz/qwen4-e8-cuda`](https://github.com/smurz/qwen4-e8-cuda)

---

## What's New in v2.0 — Full 24D Algebraic Odd-Leech ($\Lambda_{24}$) Suite (`L24S-48` & All-VRAM `L24A-38`)

- **Track 1 (Quality Flagship) — `L24S-48` (`2.250 bpp`, `156.71 GB` for 40L Main + 3L MTP):**
  - Exact **48-bit algebraic spherical Odd-Leech ($\Lambda_{24}$)** codebook (`173` odd multisets $m \le 14$ = `68,719,442,440` shapes × `4,096` Extended Binary Golay $\mathcal{G}_{24}$ codewords = **`281.47 trillion`** exact Leech lattice points) + `6-bit` per-24D uniform radial gain (`3 × 8` tiling).
  - **Pure data-free (`0` calibration data):** cuts MoE weight MSE by **`-23.2%`** (`rel_err = 0.2598` vs `0.2964` for `E8S 2.125-bit`) and slashes held-out **WikiText-2 Raw PPL (`4,088` tok) by `-0.4168`** from **`6.1568` → `5.7400`**.
  - Achieves **`93.29%` `pass@1`** on **full `164/164` HumanEval** (`29.4 tok/s`), **`97.00%`** on **GSM8K** (`25.1 tok/s`), **`71.43%`** on **MMLU-Pro** (`10`-choice), and **`52.00%`** on **GPQA Diamond** (non-thinking `chat` mode) using `27/40` VRAM + `13/40` NUMA Zero-Copy PCIe (`15.54 GB` VRAM/GPU).
- **Track 2 (100% All-VRAM Speed Flagship) — `L24A-38` (`1.583 bpp`, `107.69 GB` Main + `3.82 GB` `L24S-48` MTP):**
  - **38-bit Asymmetric Radial-Shell Odd-Leech ($\Lambda_{24}$)** packing **4 radial shells directly inside a 26-bit rank** (`[4.82M, 27.71M, 27.71M, 4.82M]` shapes from `22` odd multisets $m \le 7$ = `96.93%` of $2^{26}$) × `12-bit` Golay $\mathcal{G}_{24}$ + per-tile-row `FP16` RMS scale (`row_sc`, `0.09%` overhead) + per-expert 4-entry Lloyd-Max radial LUT (`g_lut`).
  - **Ultra-lean `3.20 KB` SMEM pure 32-bit CUDA kernel ([`ds_leech24_1p5_kernels.py`](ds_leech24_1p5_kernels.py)):** ONLY `2` global arrays per tile (`codes_lo` + packed `codes_hi6`), ZERO 64-bit integer math, 5-step binary search, and ILP=2 paired `w1+w3` decoding → **all 40 MoE layers decode in `36.4 ms`** (`0.91 ms/layer`, `0 ms` PCIe offload)!
  - **100% permanently in VRAM (`40/40` Main + `3/3` `L24S-48` MTP + CUDA Graphs = `16.07 GB` / GPU)** via 8-way Row-Parallel FP8 `engram.wkv` (`-275 MB/GPU`), `mtp.0.main_proj` (`-69 MB/GPU`), and chunked low-peak prefill (`Engram`, `Indexer`, `hc_mixes`, `sparse_attn`, GPU-driven MoE prefill): slashes Track 2 WikiText-2 PPL by **`-1.6117`** (**`9.3288` → `7.7171`**, `-17.2%` weight MSE, pure data-free!), retains **`91.46%`** on **full `164/164` HumanEval** at **`37.2 tok/s`** average (**`96.00%`** on GSM8K at **`30.7 tok/s`**, **`66.00%`** on MATH-500 at **`28.7 tok/s`**)!

---

## Public Downstream Benchmarks (`8 × NVIDIA RTX A4000 16 GB`, `eval_ds_benchmarks.py`)

Evaluated directly on official Hugging Face datasets (`thinking_mode="chat"`, greedy `temp=0`, 3L `L24S-48` MTP + CUDA Graphs, identical stratified subsets across both models, `1,208` total task runs).

| Public Benchmark (HF Dataset) | Protocol & Token Cap | Official `DS-V4.1-Flash` Ref | **v2.0 `L24S-48` (`2.250b`)** | **v2.0 `L24A-38` (`1.583b`, All-VRAM)** | Delta (`1.58b` vs `2.25b`) |
|---|---|---:|---:|---:|---:|
| **HumanEval** (`openai/openai_humaneval`) | **Full `164/164`**, unit tests `pass@1`, cap `384` | `79.4%` *(Base 0-shot)* | **`93.29%`** (`153/164`) · `29.4 tok/s` | **`91.46%`** (`150/164`) · **`37.2 tok/s`** | `-1.83%` |
| **GSM8K** (`openai/gsm8k` test) | `100` stratified, `EM`, cap `384` | `93.0%` *(Base 8-shot)* | **`97.00%`** (`97/100`) · `25.1 tok/s` | **`96.00%`** (`96/100`) · **`30.7 tok/s`** | `-1.00%` |
| **MATH-500** (`HuggingFaceH4/MATH-500`) | `100` stratified (L1–L5), SymPy `EM`, cap `640` | `61.1%` *(Base 4-shot)* · `82.8%` *(-1214)* | **`66.00%`** (`66/100`*) · `25.4 tok/s` | **`66.00%`** (`66/100`*) · **`28.7 tok/s`** | `0.00%` |
| **MMLU-Pro** (`TIGER-Lab/MMLU-Pro`) | `140` (`10 × 14` domains), 10-choice CoT, cap `384` | `74.1%` *(Base 5-shot)* · `81.2–87.7%` *(-1214)* | **`71.43%`** (`100/140`*) · `18.4 tok/s` | **`65.00%`** (`91/140`*) · **`21.3 tok/s`** | `-6.43%` |
| **GPQA Diamond** (`fingertap/GPQA-Diamond`) | `100/198`, 4-choice CoT (`chat`), cap `512` | `68.4%` *(std)* · `90.9%` *(Max `<think>`)* | **`52.00%`** (`52/100`*) · `17.5 tok/s` | **`35.00%`** (`35/100`*) · **`18.5 tok/s`** | `-17.00%` |

*\*Protocol note on non-thinking `chat` mode token caps (zero hidden failures):*
- **HumanEval** and **GSM8K** had **`0`** truncated answers (`none = 0`).
- **MATH-500** (`chat` mode, cap `640` tok): `31` (`L24S-48`) / `29` (`L24A-38`) long derivations hit the 640-token cutoff before `\boxed{...}` (mostly olympiad Level 5). On **completed answers**, accuracy is **`66/69 = 95.7%`** (`L24S-48`) and **`66/71 = 93.0%`** (`L24A-38`). By difficulty: `L24S-48` L1 `89%` · L2 `89%` · L3 `71%` · L4 `65%` · L5 `38%`; `L24A-38` L1 `89%` · L2 `94%` · L3 `67%` · L4 `69%` · L5 `35%`.
- **MMLU-Pro** (cap `384` tok): `11` (`L24S-48`) / `15` (`L24A-38`) truncated; on completed answers: **`77.5%`** (`100/129`) vs **`72.8%`** (`91/125`).
- **GPQA Diamond** (`chat` mode, cap `512` tok): DeepSeek's published `90.9%` uses `thinking` mode at `reasoning_effort=100` (4K–16K tokens/question). Under our fast 512-token `chat` cap, `35` (`L24S-48`) / `55` (`L24A-38`) answers truncated; on completed answers: **`80.0%`** (`52/65`) vs **`77.8%`** (`35/45`). The `+17%` raw gap shows where `2.25 bpp` (`PPL 5.74`) decisively beats `1.58 bpp` (`PPL 7.72`): deep graduate science reasoning & encyclopedic precision.

---

## Perplexity & Throughput Benchmarks (`8 × NVIDIA RTX A4000 16 GB`, PCIe Gen4, No NVLink)

Measured on dual-socket AMD EPYC 7513 (`251 GiB` RAM, Ubuntu Linux, greedy `temp=0`, warm OS page cache for Engram). Perplexity measured on held-out `wikitext-2-raw-v1` (`4,088` tokens, `seq_len=512`).

### Progression & Head-to-Head Comparison (All 4 Tracks)

| Version / Track | MoE Format | VRAM Layers | Disk (+MTP) | GPU0 VRAM | WikiText-2 PPL | HumanEval Avg | Code Demo (RU+Py) | Math Demo | EN Prose |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v1` (PyTorch+Triton) | E8S 2.125b | 24 / 40 | 184.7 GB | 14.30 GB | `6.13` | — | 0.48 tok/s | — | 0.48 tok/s |
| `v6` (Stage-1 NVRTC) | E8S 2.125b | 25 / 40 | 184.7 GB | 14.10 GB | `6.13` | — | 3.85 tok/s | — | 3.85 tok/s |
| `v7` (+3L MTP eager) | E8S 2.125b | 25 / 40 | 184.7 GB | 14.65 GB | `6.13` | — | 10.51 tok/s | 8.28 tok/s | 6.16 tok/s |
| **Track 1 (`v9` Leech-24D)** | **`L24S-48` `2.250b`** | **27 / 40** | **193.4 GB** | **15.54 GB** | **`5.7400`** | **29.4 tok/s** | **19.4 – 21.4 tok/s** | **19.7 – 20.9 tok/s** | **10.5 – 13.2 tok/s** |
| **Track 2 (`v9` Leech-24D)** | **`L24A-38` `1.583b`** | **40 / 40** | **148.2 GB** | **16.07 GB** | **`7.7171`** | **37.2 tok/s** | **24.0 – 28.1 tok/s** | **23.5 – 27.6 tok/s** | **12.2 – 14.5 tok/s** |
| Legacy Track 1 (`v8` E8) | `E8S` `2.125b` | 28 / 40 | 184.7 GB | 15.56 GB | `6.1568` | — | 19.17 tok/s | 18.90 tok/s | 9.37 tok/s |
| Legacy Track 2 (`v8` E8) | `E8S-H8` `1.56b` | 40 / 40 | 146.5 GB | 16.19 GB | `9.3288` | — | 23.84 tok/s | 23.39 tok/s | 11.60 tok/s |

### Latency & Speculative Acceptance Breakdown

| Track | Startup | Draft 3L (`S=5`) | Verify 40L (`S=6`) | MoE 40L (`S=6`) | Avg Accepted (`max 6`) | Best For |
|---|---:|---:|---:|---:|---:|---|
| **v2.0 `L24S-48` (`2.250b`)** | 59.0 s | **7.9 – 8.9 ms** | 155.0 – 193.0 ms | 61.1 ms (`27V+13C`) | 2.26 – 4.05 / 6 | **Max quality (`PPL 5.74`, `93.3%` HumanEval, `71.4%` MMLU-Pro)** |
| **v2.0 `L24A-38` (`1.583b`)** | **26.8 s** | 9.2 – 11.4 ms | **125.4 – 158.2 ms** | **36.4 ms (`40V+0C`)** | **2.12 – 4.54 / 6** | **100% VRAM (`40/40`), max speed (`37.2 tok/s` HumanEval, `91.5%`)** |
| Legacy `E8S` (`2.125b`) | 49.3 s | 11.4 – 12.8 ms | 168.8 – 209.9 ms | ~71 ms (`28V+12C`) | 2.13 – 3.81 / 6 | Legacy 8D $E_8$ 2-bit |
| Legacy `E8S-H8` (`1.56b`) | 25.0 s | 11.3 – 12.2 ms | 142.4 – 157.5 ms | ~52 ms (`40V+0C`) | 2.05 – 4.08 / 6 | Legacy 8D $E_8$ 1.56-bit |

---

## Codec Architecture

1. **Lossless Backbone (`10.25 GB`):** Attention (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`), Sparse Indexer, Shared Experts, Hyper-Connections (`hc_mult=4`), Embeddings, LM Head, and MTP backbone kept in original MXFP8/BF16/FP32. Both `engram.wkv` (`-275 MB/GPU`) and `mtp.0.main_proj` (`-69 MB/GPU`) are 8-way Row-Parallel sharded over coherent Mapped-SHM BF16 AllReduce. Long prefill sequences (`> 1,000` tokens) use low-peak chunked `Engram` (`128`), `Indexer` (`128`), `hc_mixes` (`64`), `sparse_attn` (`16`), chunked GPU-driven MoE prefill (`6`), and fused last-token `hc_pre_rmsnorm`.
2. **768M-Row Engram N-Gram Tables (`26.43 GB`, `1.0625 bpp`):** Orthonormal `H_256` Block-FWHT + analytical **256-point unit-sphere $E_8$** quantizer (`1 byte`/8 weights) + `1 × FP16` radial scale per 256-dim row. Stored as flat `mmap` binaries (`engram_L{1,14}_{q,d}.bin`) shared across all 8 ranks in host RAM.
3. **v2.0 Track 1 — 24D Leech `L24S-48` (`152.89 GB` Main + `3.82 GB` 3L MTP = `156.71 GB`, `2.250 bpp`):** `H_256` Block-FWHT + `3 × 8` tiling + exact 48-bit Algebraic Spherical Odd-Leech (`173` odd multisets $m \le 14$ = `68.72B` shapes × `4,096` Golay $\mathcal{G}_{24}$ = `281.47T` points) + `6-bit` per-24D uniform radial gain (`rel_err = 0.2598`, **`-23.2%` MSE vs `E8S`**, `0.00e+00` roundtrip error).
4. **v2.0 Track 2 — 24D Leech `L24A-38` (`107.69 GB` Main + `3.82 GB` `L24S-48` 3L MTP = `111.51 GB`, `1.583 bpp`):** `H_256` Block-FWHT + `3 × 8` tiling + 38-bit Asymmetric 4-Shell Odd-Leech (`[4.82M, 27.71M, 27.71M, 4.82M]` shapes inside 26-bit rank × `4,096` Golay $\mathcal{G}_{24}$) + per-tile-row `FP16` RMS scale + 4-centroid `g_lut` (`rel_err = 0.3713`, **`-17.2%` MSE vs `E8S-H8`**).
5. **Legacy 8D $E_8$ Tracks:** `E8S 2.125 bpp` (`148.00 GB`) and `E8S-H8` Lloyd-Max `1.5625 bpp` (`106.17 GB`) remain supported via `--moe-mode e8_2bit` / `--moe-mode e8_1p5bit`.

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

### 2. Run Inference & Benchmarks

```bash
# v2.0 Track 1 — Leech-24D L24S-48 (best quality: PPL 5.74, 93.3% HumanEval, 27/40 VRAM + 13 NUMA PCIe)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode leech24 --mode demo --spec --max-seq-len 2048

# v2.0 Track 2 — Leech-24D L24A-38 (100% 40/40 All-VRAM, up to 37.2 tok/s, 91.5% HumanEval, PPL 7.72)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode leech24_1p5bit --mode demo --spec --max-seq-len 2048

# Evaluate WikiText-2 Raw PPL (4,088 tokens, seq_len=512)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode leech24 --mode ppl --ppl-file wikitext2_test.txt --ppl-tokens 4096

# Reproduce Public Downstream Benchmarks (HumanEval 164, GSM8K, MATH-500, MMLU-Pro, GPQA Diamond)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 eval_ds_benchmarks.py \
  --model-dir dsv41_e8 --moe-mode leech24 --tasks humaneval,gsm8k,math500,mmlu_pro,gpqa_diamond --max-seq-len 2048
```

### 3. Compress `deepseek-ai/DeepSeek-V4.1-Flash-1214` Yourself

All compressors stream original MXFP4/FP8 shards through `/dev/shm` RAM disk (`~22–43 GB` transient RAM, zero temporary SSD usage) and are 100% crash-resumable:

```bash
# 1. Compress both 384M-row Engram tables (shards 01 & 48 -> 26.4 GB)
python compress_ds_engram_1bit.py --out-dir dsv41_e8

# 2. Extract lossless FP8/BF16 backbone (and optional E8S 2-bit MoE)
python compress_ds_moe_2bit.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 2

# 3a. Compress Track 1: 40L Main + 3L MTP to Leech-24D L24S-48 (2.250 bpp, 156.7 GB, ~37 min on 8xA4000)
python compress_ds_moe_leech24.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 3 --n-radii 6

# 3b. Compress Track 2: 40L Main to All-VRAM Leech-24D L24A-38 (1.583 bpp, 107.7 GB, ~36 min on 8xA4000)
python compress_ds_moe_leech24_1p5bit.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 4
```

---

## Repository Contents

| File | Description |
|---|---|
| [`run_ds_e8.py`](run_ds_e8.py) | 8-GPU distributed inference runtime (`leech24`, `leech24_1p5bit`, `e8_2bit`, `e8_1p5bit`, CUDA Graphs, Row-Parallel Engram/MTP, low-peak chunked prefill, NUMA pinning, DSpark/MTP, WikiText-2 PPL) |
| [`eval_ds_benchmarks.py`](eval_ds_benchmarks.py) | Reproducible 8-GPU distributed public benchmark suite (HumanEval FULL 164 unit tests, GSM8K, MATH-500 SymPy, MMLU-Pro 14-domain, GPQA Diamond) |
| [`ds_leech24_codec.py`](ds_leech24_codec.py) | Exact 48-bit Algebraic Spherical Odd-Leech (`L24S-48`) + $\mathcal{G}_{24}$ linear-Golay GPU encoder/decoder (`2.250 bpp`, `0.00e+00` roundtrip) |
| [`ds_leech24_kernels.py`](ds_leech24_kernels.py) | Fused `sm_86+` 10.7 KB SMEM GPU-driven `L24S-48` MoE CUDA kernels (256B linear Golay, ILP=2 paired `w1+w3`, `w2` accumulator, lazy prefill decoder) |
| [`ds_leech24_1p5_codec.py`](ds_leech24_1p5_codec.py) | 38-bit Asymmetric 4-Shell Odd-Leech (`L24A-38`) GPU encoder/decoder (`1.583 bpp`, per-tile-row RMS + 4-shell Lloyd-Max LUT) |
| [`ds_leech24_1p5_kernels.py`](ds_leech24_1p5_kernels.py) | Ultra-lean `3.20 KB` SMEM pure 32-bit GPU-driven `L24A-38` All-VRAM MoE CUDA kernels (`36.4 ms` for 40L at `S=6`, 0 extra scratch VRAM!) |
| [`compress_ds_moe_leech24.py`](compress_ds_moe_leech24.py) | 8-GPU `/dev/shm` streaming compressor for 40L Main + 3L MTP `L24S-48` (`156.71 GB`) |
| [`compress_ds_moe_leech24_1p5bit.py`](compress_ds_moe_leech24_1p5bit.py) | 8-GPU `/dev/shm` streaming compressor for 40L Main All-VRAM `L24A-38` (`107.69 GB`) |
| [`ds_nvrtc.py`](ds_nvrtc.py) | Runtime-compiled NVRTC CUDA C++ kernels (E8 2-bit & 1.56-bit MoE, coherent SHM BF16 AllReduce/Argmax, 24-block HC, dynamic-`d_pos` MLA/Compressor/Engram, PTX cache) |
| [`ds_kernels.py`](ds_kernels.py) | Exact MXFP8/MXFP4 activation quantizers, chunked prefill FP8 linear, low-VRAM chunked `sparse_attn` & analytical Engram LUT |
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
