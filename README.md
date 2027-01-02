# deepseek-v4.1-leech24-cuda

**Run `DeepSeek-V4.1-Flash-1214` (`760B` parameters, `~560 GB` mixed FP4/FP8 → `148.2 – 193.4 GB`) at up to `37.2 tok/s` across `8 × 16 GB RTX A4000` PCIe GPUs (no NVLink, no `nvcc`, no TileLang) — powered by the v2.1 24D Algebraic Leech ($\Lambda_{24}$) lattice architecture (`L24S-48`: `93.29%` HumanEval / `97.0%` GSM8K / `PPL 5.74`; All-VRAM `L24A-38` v2.1 Exact-Golay + Adaptive Shrinkage LDLQ: `PPL 7.09`, `70.7%` MMLU-Pro, `46.0%` GPQA Diamond, `40/40` VRAM, up to `36 tok/s`).**

`deepseek-v4.1-leech24-cuda` is a **Block-FWHT + 24D Leech ($\Lambda_{24}$) & 8D $E_8$ lattice quantization codec** and **zero-`nvcc` NVRTC CUDA distributed inference engine** built specifically for the `DeepSeek-V4.1-Flash-1214` architecture (40 layers × 384 routed MoE experts, 768M-row `Engram` N-gram memory, Hyper-Connections `hc=4`, compressed-latent Sparse MLA + Indexer, and native 3-layer `DSpark/MTP` speculative drafting with a 5-token Markov head).

> **Pre-compressed weights on Hugging Face:** [`mur3ai/DeepSeek-V4.1-Flash-1214-Leech24-CUDA`](https://huggingface.co/mur3ai/DeepSeek-V4.1-Flash-1214-Leech24-CUDA)  
> **Companion 35B single-GPU project:** [`smurz/qwen4-leech24-cuda`](https://github.com/smurz/qwen4-leech24-cuda) · **Zero-dependency C17/CUDA runner:** [`smurz/qwen4-leech24-c`](https://github.com/smurz/qwen4-leech24-c)

---

## What's New in v2.1 — Exact-Golay + Adaptive Shrinkage Full-`H_w2` LDLQ for All-VRAM Track 2 (`L24A-38`)

- **Track 2 (100% All-VRAM Speed Flagship — Upgraded to v2.1) — `L24A-38` (`1.583 bpp`, `107.69 GB` Main + `3.82 GB` `L24S-48` MTP):**
  - **100% drop-in compatible upgrade (zero extra disk bytes, zero inference overhead):** keeps the exact `3.20 KB` SMEM pure 32-bit CUDA kernel ([`ds_leech24_1p5_kernels.py`](ds_leech24_1p5_kernels.py)) and `40/40` All-VRAM + `3/3` MTP + CUDA Graphs (`16.10 GB` / GPU), while replacing the data-free 6-radius RTN encoder with:
    1. **Exact Golay-Exhaustive Batcher 24-Sort Search ([`ds_exact_codecs.py`](ds_exact_codecs.py)):** evaluates all `4,096` Extended Binary Golay $\mathcal{G}_{24}$ codewords × all `22` odd-Leech multisets ($m \le 7$) bit-for-bit (`err = 1.43e-6`).
    2. **Batched Shrinkage Block-8 Hessian-LDLQ ([`compress_ds_moe_leech24_1p5bit_ldlq.py`](compress_ds_moe_leech24_1p5bit_ldlq.py)):** calibrated on a strictly train-only diverse `64 × 512 = 32,768`-token corpus (`24` WikiText-2 train, `16` GSM8K train, `12` MBPP train, `12` SberQuAD RU train; zero test-set overlap) collected via the 1-pass `L24S-48` teacher ([`collect_ds_hessians.py`](collect_ds_hessians.py)).
       - `w1, w3`: shared `H_in [5120, 5120]` (`damp_in = 0.25`) → 40-layer mean Hessian rel-error `w13_H = 0.199` (down from `~0.308` RTN).
       - `w2`: per-expert full `H_w2 [2304, 2304]` with **sample-adaptive shrinkage** $\lambda_{\mathrm{w2}}(n) = 0.75 + 256 / \max(n, 1)$ (protecting rare experts with low routing counts while capturing full cross-block correlations; native `H_256` coords with no SwiGLU permutation to avoid late-layer 9-block variance spikes!) → 40-layer mean `w2_H = 0.146` (below even 2.25-bit `L24S-48 RTN` `0.218` across all 40 layers!).
  - **Held-out WikiText-2 Raw PPL (`4,088` tok, `seq_len=512`):** drops by **`-0.6279`** from **`7.7171` → `7.0892`** (vs `9.3288` for legacy `E8S-H8 1.56b`, total `-2.2396` PPL gain at ~1.58 bpp!).
  - **Hard-reasoning leap at 1.583 bpp:** boosts **MMLU-Pro** by **`+5.71 pp`** (**`65.00%` → `70.71%`**, within 1 question of 2.25-bit `L24S-48`'s `71.43%`!) and **GPQA Diamond** by **`+11.00 pp`** (**`35.00%` → `46.00%`**, cutting truncations `55 → 41`), lifting the 5-benchmark macro average from `70.69%` → **`73.11%`** (`+2.42 pp`) at up to **`35.8 tok/s`**!
- **Track 1 (Quality Flagship) — `L24S-48` (`2.250 bpp`, `156.71 GB` for 40L Main + 3L MTP):**
  - Exact **48-bit algebraic spherical Odd-Leech ($\Lambda_{24}$)** codebook (`173` odd multisets $m \le 14$ = `68,719,442,440` shapes × `4,096` Extended Binary Golay $\mathcal{G}_{24}$ codewords = **`281.47 trillion`** exact Leech lattice points) + `6-bit` per-24D uniform radial gain (`3 × 8` tiling).
  - Pure data-free (`0` calibration data): cuts MoE weight MSE by **`-23.2%`** (`rel_err = 0.2598` vs `0.2964` for `E8S 2.125-bit`) and slashes held-out **WikiText-2 Raw PPL (`4,088` tok) by `-0.4168`** from **`6.1568` → `5.7400`**.
  - Achieves **`93.29%` `pass@1`** on **full `164/164` HumanEval** (`29.4 tok/s`), **`97.00%`** on **GSM8K** (`25.1 tok/s`), **`71.43%`** on **MMLU-Pro** (`10`-choice), and **`52.00%`** on **GPQA Diamond** (`chat` mode) using `27/40` VRAM + `13/40` NUMA Zero-Copy PCIe (`15.54 GB` VRAM/GPU).

---

## Public Downstream Benchmarks (`8 × RTX A4000`, `eval_ds_benchmarks.py`)

Evaluated directly on official Hugging Face datasets (`thinking_mode="chat"`, greedy `temp=0`, 3L `L24S-48` MTP + CUDA Graphs, identical stratified subsets across all models):

| Benchmark *(N)* | Official Ref | `L24S-48` *(2.25b v2.0)* | `L24A-38` *(1.58b v2.1)* | `L24A-38` *(1.58b v2.0 RTN)* | Speed *(2.25b / 1.58b)* |
|---|---:|---:|---:|---:|---:|
| **WikiText-2 PPL** *(4,088)* | — | **`5.7400`** | **`7.0892`** | `7.7171` | — |
| **HumanEval** *(164)* | `79.4%` *(Base)* | **`93.29%`** (`153/164`) | `90.85%` (`149/164`) | `91.46%` (`150/164`) | `29.4` / **`35.8–37.2`** tok/s |
| **GSM8K** *(100)* | `93.0%` *(Base)* | **`97.00%`** (`97/100`) | `95.00%` (`95/100`) | `96.00%` (`96/100`) | `25.1` / **`29.8–30.7`** tok/s |
| **MATH-500** *(100)* | `61.1%` / `82.8%` | **`66.00%`**\* (`66/100`) | `63.00%`\* (`63/100`) | `66.00%`\* (`66/100`) | `25.4` / **`28.7`** tok/s |
| **MMLU-Pro** *(140)* | `74.1%` / `81.2%` | **`71.43%`**\* (`100/140`) | **`70.71%`**\* (`99/140`) | `65.00%`\* (`91/140`) | `18.4` / **`21.3`** tok/s |
| **GPQA Diamond** *(100)* | `68.4%` / `90.9%`† | **`52.00%`**\* (`52/100`) | **`46.00%`**\* (`46/100`) | `35.00%`\* (`35/100`) | `17.5` / **`19.1`** tok/s |
| **5-Bench Macro Avg** | — | **`75.94%`** | **`73.11%`** *(+2.42 pp)* | `70.69%` | `17.5–29.4` / **`19.1–35.8`** tok/s |

- **Datasets:** `openai/openai_humaneval` (full 164 unit tests `pass@1`), `openai/gsm8k`, `HuggingFaceH4/MATH-500` (L1–L5 stratified, SymPy EM), `TIGER-Lab/MMLU-Pro` (`10 × 14` disciplines), `fingertap/GPQA-Diamond`.
- **\*Token caps (`chat` mode, no `<think>`):** On `L24A-38` v2.1, accuracy on completed (non-truncated) chains is **`93.71%`** on HumanEval (`384` cap, `5` trunc), **`95.96%`** on GSM8K (`384` cap, `1` trunc), **`92.65%`** on MATH-500 (`640` cap, `32` trunc vs `93.0%` v2.0), **`76.80%`** on MMLU-Pro (`384` cap, `15` trunc vs `72.8%` v2.0 and `77.5%` 2.25b), and **`74.58%`** on GPQA Diamond (`512` cap, truncations slashed `55 → 41`).
- **†Official GPQA:** DeepSeek's `90.9%` is evaluated in `thinking` mode at `reasoning_effort=100` (4K–16K reasoning tokens/question).

---

## Perplexity, Memory & Speed (`8 × RTX A4000 16 GB`, PCIe Gen4, No NVLink)

Measured on dual-socket AMD EPYC 7513 (`251 GiB` RAM, Ubuntu Linux, greedy `temp=0`, warm OS page cache for Engram). Perplexity measured on held-out `wikitext-2-raw-v1` (`4,088` tokens, `seq_len=512`).

### Track Comparison

| Version / Track | Codec | VRAM Layers | Disk (+MTP) | GPU0 VRAM | WT-2 PPL | Speed Range |
|---|---|---:|---:|---:|---:|---:|
| **v2.0 Track 1 (`leech24`)** | **`L24S-48` `2.25b`** | **27 / 40** | **193.4 GB** | **15.54 GB** | **`5.7400`** | **17.5 – 29.4 tok/s** |
| **v2.1 Track 2 (`leech24_1p5bit`)** | **`L24A-38` `1.58b` Exact+LDLQ** | **40 / 40** | **148.2 GB** | **16.10 GB** | **`7.0892`** | **18.5 – 36+ tok/s** |
| v2.0 Track 2 (`leech24_1p5bit` RTN) | `L24A-38` `1.58b` RTN | 40 / 40 | 148.2 GB | 16.07 GB | `7.7171` | 18.5 – 37.2 tok/s |
| Legacy Track 1 (`e8_2bit`) | `E8S` `2.125b` | 28 / 40 | 184.7 GB | 15.56 GB | `6.1568` | 9.4 – 19.2 tok/s |
| Legacy Track 2 (`e8_1p5bit`) | `E8S-H8` `1.56b` | 40 / 40 | 146.5 GB | 16.19 GB | `9.3288` | 11.6 – 23.8 tok/s |

### Latency & Speculative Acceptance

| Track | Startup | Draft 3L (`S=5`) | Verify 40L (`S=6`) | MoE 40L (`S=6`) | Avg Acc (`/6`) |
|---|---:|---:|---:|---:|---:|
| **v2.0 `L24S-48` (`2.25b`)** | 59.0 s | **7.9 – 8.9 ms** | 155 – 193 ms | 61.1 ms *(27V+13C)* | 2.26 – 4.05 |
| **v2.1 `L24A-38` (`1.58b`)** | **23.5 s** | 9.2 – 11.4 ms | **125 – 158 ms** | **36.4 ms** *(40V+0C)* | **2.12 – 4.54** |
| Legacy `E8S` (`2.125b`) | 49.3 s | 11.4 – 12.8 ms | 169 – 210 ms | ~71 ms *(28V+12C)* | 2.13 – 3.81 |
| Legacy `E8S-H8` (`1.56b`) | 25.0 s | 11.3 – 12.2 ms | 142 – 158 ms | ~52 ms *(40V+0C)* | 2.05 – 4.08 |

---

## Codec Architecture

1. **Lossless Backbone (`10.25 GB`):** Attention (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`), Sparse Indexer, Shared Experts, Hyper-Connections (`hc_mult=4`), Embeddings, LM Head, and MTP backbone kept in original MXFP8/BF16/FP32. Both `engram.wkv` (`-275 MB/GPU`) and `mtp.0.main_proj` (`-69 MB/GPU`) are 8-way Row-Parallel sharded over coherent Mapped-SHM BF16 AllReduce. Long prefill sequences (`> 1,000` tokens) use low-peak chunked `Engram` (`128`), `Indexer` (`128`), `hc_mixes` (`64`), `sparse_attn` (`16`), chunked GPU-driven MoE prefill (`6`), and fused last-token `hc_pre_rmsnorm`.
2. **768M-Row Engram N-Gram Tables (`26.43 GB`, `1.0625 bpp`):** Orthonormal `H_256` Block-FWHT + analytical **256-point unit-sphere $E_8$** quantizer (`1 byte`/8 weights) + `1 × FP16` radial scale per 256-dim row. Stored as flat `mmap` binaries (`engram_L{1,14}_{q,d}.bin`) shared across all 8 ranks in host RAM.
3. **v2.0 Track 1 — 24D Leech `L24S-48` (`152.89 GB` Main + `3.82 GB` 3L MTP = `156.71 GB`, `2.250 bpp`):** `H_256` Block-FWHT + `3 × 8` tiling + exact 48-bit Algebraic Spherical Odd-Leech (`173` odd multisets $m \le 14$ = `68.72B` shapes × `4,096` Golay $\mathcal{G}_{24}$ = `281.47T` points) + `6-bit` per-24D uniform radial gain (`rel_err = 0.2598`, **`-23.2%` MSE vs `E8S`**, `0.00e+00` roundtrip error).
4. **v2.1 Track 2 — 24D Leech `L24A-38` (`107.69 GB` Main + `3.82 GB` `L24S-48` 3L MTP = `111.51 GB`, `1.583 bpp`):** `H_256` Block-FWHT + `3 × 8` tiling + 38-bit Asymmetric 4-Shell Odd-Leech (`[4.82M, 27.71M, 27.71M, 4.82M]` shapes inside 26-bit rank × `4,096` Golay $\mathcal{G}_{24}$) + per-tile-row `FP16` RMS scale + 4-centroid `g_lut`, compressed with **exact Golay-exhaustive search + batched adaptive-shrinkage Block-8 Hessian-LDLQ** (`w13_H = 0.199`, `w2_H = 0.146`, held-out PPL **`7.0892`**).
5. **Legacy 8D $E_8$ Tracks:** `E8S 2.125 bpp` (`148.00 GB`) and `E8S-H8` Lloyd-Max `1.5625 bpp` (`106.17 GB`) remain supported via `--moe-mode e8_2bit` / `--moe-mode e8_1p5bit`.

---

## Quick Start

### 1. Environment

Requires Linux, Python 3.11+, 8 × NVIDIA Ampere/Ada/Hopper GPUs (`≥ 16 GB` VRAM each), CUDA 12 runtime libraries (`libnvrtc.so`), and PyTorch 2.5+:

```bash
git clone https://github.com/smurz/deepseek-v4.1-leech24-cuda.git
cd deepseek-v4.1-leech24-cuda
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

# v2.1 Track 2 — Leech-24D L24A-38 Exact+LDLQ (100% 40/40 All-VRAM, up to 36+ tok/s, PPL 7.09)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode leech24_1p5bit --mode demo --spec --max-seq-len 2048

# Evaluate WikiText-2 Raw PPL (4,088 tokens, seq_len=512)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 run_ds_e8.py \
  --model-dir dsv41_e8 --moe-mode leech24_1p5bit --mode ppl --ppl-file wikitext2_test.txt --ppl-tokens 4096

# Reproduce Public Downstream Benchmarks (HumanEval 164, GSM8K, MATH-500, MMLU-Pro, GPQA Diamond)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 eval_ds_benchmarks.py \
  --model-dir dsv41_e8 --moe-mode leech24_1p5bit --tasks humaneval,gsm8k,math500,mmlu_pro,gpqa_diamond --n-gpqa 100 --max-seq-len 2048
```

### 3. Compress `deepseek-ai/DeepSeek-V4.1-Flash-1214` Yourself

All compressors stream original MXFP4/FP8 shards through `/dev/shm` RAM disk (`~22–45 GB` transient RAM, zero temporary SSD usage) and are 100% crash-resumable:

```bash
# 1. Compress both 384M-row Engram tables (shards 01 & 48 -> 26.4 GB)
python compress_ds_engram_1bit.py --out-dir dsv41_e8

# 2. Extract lossless FP8/BF16 backbone (and optional E8S 2-bit MoE)
python compress_ds_moe_2bit.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 2

# 3a. Compress Track 1: 40L Main + 3L MTP to Leech-24D L24S-48 (2.250 bpp, 156.7 GB, ~37 min on 8xA4000)
python compress_ds_moe_leech24.py --out-dir dsv41_e8 --gpus 8 --dl-concurrency 3 --n-radii 6

# 3b. Collect 40-layer H_in + full H_w2 Hessians from Track 1 teacher (train-only 64x512 corpus, 85.8 GB)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True NCCL_PROTO=LL NCCL_ALGO=Ring \
  torchrun --nproc_per_node=8 collect_ds_hessians.py --model-dir dsv41_e8 --out-dir hessians_v2

# 3c. Compress Track 2 v2.1: 40L Main to All-VRAM L24A-38 Exact-Golay + Adaptive LDLQ (107.7 GB, ~40 min on 8xA4000)
python compress_ds_moe_leech24_1p5bit_ldlq.py --out-dir dsv41_e8 --hess-dir hessians_v2 --gpus 8 --eb 16 --dl-concurrency 3
```

---

## Repository Contents

| File | Description |
|---|---|
| [`run_ds_e8.py`](run_ds_e8.py) | 8-GPU distributed inference runtime (`leech24`, `leech24_1p5bit`, `e8_2bit`, `e8_1p5bit`, CUDA Graphs, Row-Parallel Engram/MTP, low-peak chunked prefill, NUMA pinning, DSpark/MTP, WikiText-2 PPL) |
| [`eval_ds_benchmarks.py`](eval_ds_benchmarks.py) | Reproducible 8-GPU distributed public benchmark suite (HumanEval FULL 164 unit tests, GSM8K, MATH-500 SymPy, MMLU-Pro 14-domain, GPQA Diamond) |
| [`ds_exact_codecs.py`](ds_exact_codecs.py) | Exact Golay-exhaustive Batcher 24-sort GPU encoders (`DSExactL24A38` 22 multisets & `DSExactL24S48` 173 multisets) + batched 32-bit decoder |
| [`collect_ds_hessians.py`](collect_ds_hessians.py) | 1-pass 8-GPU 40-layer Hessian collector (`H_in [5120,5120]` + full `H_w2 [2304,2304]` diag-normalized fp16 `triu`) on train-only 64×512 corpus |
| [`compress_ds_moe_leech24_1p5bit_ldlq.py`](compress_ds_moe_leech24_1p5bit_ldlq.py) | 8-GPU `/dev/shm` streaming v2.1 Track 2 compressor (`L24A-38` Exact-Golay + Adaptive Shrinkage Block-8 LDLQ, `107.69 GB`) |
| [`ds_leech24_codec.py`](ds_leech24_codec.py) | Exact 48-bit Algebraic Spherical Odd-Leech (`L24S-48`) + $\mathcal{G}_{24}$ linear-Golay GPU encoder/decoder (`2.250 bpp`, `0.00e+00` roundtrip) |
| [`ds_leech24_kernels.py`](ds_leech24_kernels.py) | Fused `sm_86+` 10.7 KB SMEM GPU-driven `L24S-48` MoE CUDA kernels (256B linear Golay, ILP=2 paired `w1+w3`, `w2` accumulator, lazy prefill decoder) |
| [`ds_leech24_1p5_codec.py`](ds_leech24_1p5_codec.py) | 38-bit Asymmetric 4-Shell Odd-Leech (`L24A-38`) GPU encoder/decoder (`1.583 bpp`, per-tile-row RMS + 4-shell Lloyd-Max LUT) |
| [`ds_leech24_1p5_kernels.py`](ds_leech24_1p5_kernels.py) | Ultra-lean `3.20 KB` SMEM pure 32-bit GPU-driven `L24A-38` All-VRAM MoE CUDA kernels (`36.4 ms` for 40L at `S=6`, 0 extra scratch VRAM!) |
| [`compress_ds_moe_leech24.py`](compress_ds_moe_leech24.py) | 8-GPU `/dev/shm` streaming compressor for 40L Main + 3L MTP `L24S-48` (`156.71 GB`) |
| [`compress_ds_moe_leech24_1p5bit.py`](compress_ds_moe_leech24_1p5bit.py) | 8-GPU `/dev/shm` streaming data-free RTN compressor for 40L Main All-VRAM `L24A-38` (`107.69 GB`) |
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
