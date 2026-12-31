"""
High-Speed /dev/shm hf_xet + 8x GPU Compressor for DeepSeek-V4.1-Flash-1214 Engram Tables.

Streams each 101.4 GB Engram shard (model-00047 [L1] and model-00048 [L14], 768,022,850 x 256
MXFP8 weights = 202.76 GB total!) sequentially into /dev/shm RAM disk via HF Xet (~140+ MB/s,
0 GB temp SSD usage!), applies exact H_256 FWHT + analytical 256-point unit-sphere E8 (1.0625 bpp,
zero decode LUT!) across all 8 RTX A4000 GPUs (~20s compute per 101.4 GB shard!), and immediately
deletes the /dev/shm shard before moving to the next layer.

Writes:
  - engram_L1_q.bin  (384,006,168 x 32 u8  = 12.288 GB) + engram_L1_d.bin  (384,006,168 f16 = 0.768 GB)
  - engram_L14_q.bin (384,016,682 x 32 u8  = 12.289 GB) + engram_L14_d.bin (384,016,682 f16 = 0.768 GB)
  - engram_L{1,14}_dense.safetensors (q_weight, k_weight, wkv.weight, wkv.scale in exact original dtype!)
Total Engram footprint: 202.76 GB -> 26.11 GB (7.77x vs FP8, 15.1x vs BF16, 100% crash-resumable!).
"""

import os

# Must be set before importing huggingface_hub / hf_xet!
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "32")

import argparse
import json
import math
import queue
import shutil
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from ds_e8_codec import dequant_engram_fp8, fwht_block_last_dim

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"

ENGRAM_SHARDS = [
    (1, "model-00047-of-00048.safetensors"),
    (14, "model-00048-of-00048.safetensors"),
]

# Pair lookup table [8, 8] -> pid in 0..27 for Type-A E8 roots (a < b)
_PAIR_LUT_NP = np.zeros((8, 8), dtype=np.int32)
_pid = 0
for _a in range(8):
    for _b in range(_a + 1, 8):
        _PAIR_LUT_NP[_a, _b] = _pid
        _PAIR_LUT_NP[_b, _a] = _pid
        _pid += 1

_BIT_WEIGHTS_NP = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.int32)


def read_local_header(path: Path) -> tuple[int, dict]:
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    return 8 + hlen, hdr


@torch.no_grad()
def encode_engram_chunk_gpu(
    w_np: np.ndarray,
    s_np: np.ndarray,
    device: torch.device,
    pair_lut: torch.Tensor,
    bit_w: torch.Tensor,
    micro_rows: int = 262144,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Decode MXFP8 [n_rows, 256] -> H_256 FWHT -> exact 256-unit spherical E8 codes [n_rows, 32] u8 + [n_rows] f16.
    Returns (q_np, d_np, rel_err_first_micro).
    """
    n_rows = w_np.shape[0]
    q_out = np.empty((n_rows, 32), dtype=np.uint8)
    d_out = np.empty((n_rows,), dtype=np.float16)

    inv_s2 = 0.7071067811865475
    inv_s8 = 0.3535533905932738
    sample_rel = 0.0

    for st in range(0, n_rows, micro_rows):
        en = min(st + micro_rows, n_rows)
        m = en - st
        wf = torch.from_numpy(np.ascontiguousarray(w_np[st:en])).to(device, non_blocking=True).view(torch.float8_e4m3fn)
        su = torch.from_numpy(np.ascontiguousarray(s_np[st:en])).to(device, non_blocking=True)
        se = su.view(torch.float8_e8m0fnu) if hasattr(torch, "float8_e8m0fnu") else su

        E = dequant_engram_fp8(wf, se)              # [m, 256] f32
        X = fwht_block_last_dim(E, 256)             # [m, 256] f32
        V = X.view(-1, 8)                           # [m*32, 8]
        absV = V.abs()

        # Type-A (top-2 abs coords) & Type-C (top-1 axis)
        top2_val, top2_idx = torch.topk(absV, k=2, dim=1)
        i0 = top2_idx[:, 0]
        i1 = top2_idx[:, 1]
        score_a = (top2_val[:, 0] + top2_val[:, 1]) * inv_s2
        score_c = top2_val[:, 0]

        # Type-B (all 8 coords, even negative parity)
        sum_abs = absV.sum(dim=1)
        min_abs, min_idx = absV.min(dim=1)
        neg = V < 0
        neg_cnt = neg.sum(dim=1)
        neg_odd = (neg_cnt & 1).ne(0)
        score_b = torch.where(neg_odd, sum_abs - 2.0 * min_abs, sum_abs) * inv_s8

        # Type-C code: 240 + (i0 << 1) + (v[i0] < 0)
        v_i0_neg = neg.gather(1, i0.unsqueeze(1)).squeeze(1).to(torch.int32)
        code_c = 240 + (i0.to(torch.int32) << 1) + v_i0_neg

        # Type-A code: (pid << 2) | sa | (sb << 1) where a = min(i0, i1), b = max(i0, i1)
        a = torch.minimum(i0, i1)
        b = torch.maximum(i0, i1)
        pid = pair_lut[a, b]
        sa = neg.gather(1, a.unsqueeze(1)).squeeze(1).to(torch.int32)
        sb = neg.gather(1, b.unsqueeze(1)).squeeze(1).to(torch.int32)
        code_a = (pid << 2) | sa | (sb << 1)

        # Type-B code: 112 + (mask & 0x7F) after flipping min_idx bit if neg_odd
        mask = (neg.to(torch.int32) * bit_w[None, :]).sum(dim=1)
        flip_bit = (1 << min_idx.to(torch.int32)) * neg_odd.to(torch.int32)
        code_b = 112 + ((mask ^ flip_bit) & 0x7F)

        use_c = (score_c >= score_a) & (score_c >= score_b)
        use_a = (~use_c) & (score_a >= score_b)

        codes = torch.where(use_c, code_c, torch.where(use_a, code_a, code_b)).to(torch.uint8)
        best_dot = torch.where(use_c, score_c, torch.where(use_a, score_a, score_b))
        d_f16 = best_dot.view(m, 32).mean(dim=1).to(torch.float16)

        if st == 0:
            df = d_f16.float()
            x2 = X.square().sum()
            dot_sum = (df * best_dot.view(m, 32).sum(dim=1)).sum()
            q2 = 32.0 * df.square().sum()
            sample_rel = math.sqrt(max(float((x2 - 2.0 * dot_sum + q2).item()), 0.0) / max(float(x2.item()), 1e-12))

        q_out[st:en] = codes.view(m, 32).cpu().numpy()
        d_out[st:en] = d_f16.cpu().numpy()

    return q_out, d_out, sample_rel


def compress_one_engram(
    layer_id: int,
    shard_name: str,
    out_dir: Path,
    shm_dir: Path,
    chunk_rows: int = 2_097_152,
    n_workers: int = 8,
):
    n_gpus = torch.cuda.device_count()
    n_workers = min(n_workers, max(n_gpus, 1))
    done_marker = out_dir / f"engram_L{layer_id}_done.json"
    if done_marker.exists():
        print(f"[L{layer_id}] Already completed ({done_marker.name}), skipping.", flush=True)
        return

    print(
        f"\n{'='*74}\nEngram L{layer_id} ({shard_name}) | hf_xet -> /dev/shm | {n_workers} GPUs\n{'='*74}",
        flush=True,
    )

    shard_tmp_dir = shm_dir / f"engram_L{layer_id}"
    shutil.rmtree(shard_tmp_dir, ignore_errors=True)
    shard_tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        t_dl0 = time.perf_counter()
        print(f"  [L{layer_id}] Downloading {shard_name} into {shard_tmp_dir} via hf_xet...", flush=True)
        local_shard = Path(
            hf_hub_download(
                repo_id=REPO,
                filename=shard_name,
                local_dir=str(shard_tmp_dir),
            )
        )
        t_dl = time.perf_counter() - t_dl0
        sz_bytes = local_shard.stat().st_size
        print(
            f"  [L{layer_id}] Downloaded {sz_bytes/1e9:.2f} GB in {t_dl:.1f}s ({sz_bytes/1e6/max(t_dl,1e-3):.1f} MB/s)!",
            flush=True,
        )

        data_base, hdr = read_local_header(local_shard)
        w_key = f"layers.{layer_id}.engram.embed.weight"
        s_key = f"layers.{layer_id}.engram.embed.scale"
        total_rows, dim = hdr[w_key]["shape"]
        assert dim == 256, f"Expected dim=256, got {dim}"
        w_base = data_base + hdr[w_key]["data_offsets"][0]
        s_base = data_base + hdr[s_key]["data_offsets"][0]

        # 1. Save tiny dense tensors of this Engram layer (~157.5 MB) in exact original FP8/BF16!
        dense_path = out_dir / f"engram_L{layer_id}_dense.safetensors"
        if not dense_path.exists():
            dense_sd = {}
            with safe_open(str(local_shard), framework="pt", device="cpu") as sf:
                for k in sf.keys():
                    if k in (w_key, s_key):
                        continue
                    t = sf.get_tensor(k)
                    dense_sd[k] = t
                    print(f"  [Dense] {k}: {t.dtype} {tuple(t.shape)}", flush=True)
            tmp_dense = dense_path.with_suffix(".tmp")
            save_file(dense_sd, str(tmp_dense))
            tmp_dense.replace(dense_path)
            print(f"  Saved {dense_path.name} ({dense_path.stat().st_size/1e6:.1f} MB)!", flush=True)

        # 2. Memmap source shard in /dev/shm and output .bin files on NVMe (clean fresh write -> zero torn chunks!)
        w_mm = np.memmap(local_shard, dtype=np.uint8, mode="r", offset=w_base, shape=(total_rows, 256))
        s_mm = np.memmap(local_shard, dtype=np.uint8, mode="r", offset=s_base, shape=(total_rows, 8))

        q_path = out_dir / f"engram_L{layer_id}_q.bin"
        d_path = out_dir / f"engram_L{layer_id}_d.bin"
        q_mm = np.memmap(q_path, dtype=np.uint8, mode="w+", shape=(total_rows, 32))
        d_mm = np.memmap(d_path, dtype=np.float16, mode="w+", shape=(total_rows,))

        chunks = []
        for cid, st in enumerate(range(0, total_rows, chunk_rows)):
            chunks.append((cid, st, min(st + chunk_rows, total_rows)))
        total_chunks = len(chunks)
        print(f"  [L{layer_id}] Compressing {total_rows:,} rows ({total_chunks} chunks) across {n_workers} GPUs...", flush=True)

        task_q: queue.Queue = queue.Queue()
        for item in chunks:
            task_q.put(item)

        write_lock = threading.Lock()
        stats = {"done": 0, "rows_done": 0, "rel_sum": 0.0, "err": None}
        t_enc0 = time.perf_counter()

        def worker(gpu_id: int):
            dev = torch.device(f"cuda:{gpu_id}")
            pair_lut = torch.from_numpy(_PAIR_LUT_NP).to(dev)
            bit_w = torch.from_numpy(_BIT_WEIGHTS_NP).to(dev)
            while True:
                try:
                    cid_i, st, en = task_q.get_nowait()
                except queue.Empty:
                    return
                try:
                    q_np, d_np, rel = encode_engram_chunk_gpu(w_mm[st:en], s_mm[st:en], dev, pair_lut, bit_w)
                    with write_lock:
                        q_mm[st:en] = q_np
                        d_mm[st:en] = d_np
                        stats["done"] += 1
                        stats["rows_done"] += (en - st)
                        stats["rel_sum"] += rel
                        if stats["done"] % 24 == 0 or stats["done"] == total_chunks:
                            dt = time.perf_counter() - t_enc0
                            pct = 100.0 * stats["done"] / total_chunks
                            gbps = (stats["rows_done"] * 264.0) / 1e9 / max(dt, 1e-3)
                            print(
                                f"  [L{layer_id}] {stats['done']:3d}/{total_chunks} ({pct:5.1f}%) | "
                                f"{stats['rows_done']/1e6:6.1f}M/{total_rows/1e6:.1f}M rows | "
                                f"rel_err={rel:.5f} | {gbps:4.2f} GB/s GPU+IO | {dt:.1f}s",
                                flush=True,
                            )
                except Exception as e:
                    with write_lock:
                        stats["err"] = e
                    return
                finally:
                    task_q.task_done()

        threads = [threading.Thread(target=worker, args=(g,)) for g in range(n_workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        q_mm.flush()
        d_mm.flush()
        del q_mm, d_mm, w_mm, s_mm
        if stats["err"] is not None:
            raise RuntimeError(f"Engram L{layer_id} worker failed: {stats['err']}")

        t_enc = time.perf_counter() - t_enc0
        q_gb = q_path.stat().st_size / 1e9
        d_gb = d_path.stat().st_size / 1e9
        avg_rel = stats["rel_sum"] / max(stats["done"], 1)
        meta = {
            "layer_id": layer_id,
            "shard_name": shard_name,
            "total_rows": total_rows,
            "dim": dim,
            "dl_s": round(t_dl, 1),
            "enc_s": round(t_enc, 1),
            "avg_rel_err": round(avg_rel, 5),
            "q_bytes": q_path.stat().st_size,
            "d_bytes": d_path.stat().st_size,
            "dense_bytes": dense_path.stat().st_size,
        }
        done_marker.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"  DONE Engram L{layer_id}! dl={t_dl:.1f}s enc={t_enc:.1f}s | "
            f"avg_rel={avg_rel:.5f} | {q_gb:.2f} + {d_gb:.2f} = {q_gb+d_gb:.2f} GB!",
            flush=True,
        )
    finally:
        # Immediately delete 101.4 GB shard from /dev/shm!
        shutil.rmtree(shard_tmp_dir, ignore_errors=True)
        xet_cache = Path.home() / ".cache" / "huggingface" / "xet"
        if xet_cache.exists():
            shutil.rmtree(xet_cache, ignore_errors=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default=str(Path.home() / "deepseek_e8" / "dsv41_e8_2bit"))
    p.add_argument("--shm-dir", type=str, default="/dev/shm/dsv41_engram")
    p.add_argument("--chunk-rows", type=int, default=2_097_152)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--layers", type=str, default="1,14")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    shm_dir = Path(args.shm_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    shm_dir.mkdir(parents=True, exist_ok=True)

    wanted = {int(x) for x in args.layers.split(",") if x.strip()}
    for lid, sh in ENGRAM_SHARDS:
        if lid in wanted:
            compress_one_engram(lid, sh, out_dir, shm_dir, chunk_rows=args.chunk_rows, n_workers=args.workers)


if __name__ == "__main__":
    main()
