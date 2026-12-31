"""
8x GPU Parallel /dev/shm hf_xet Streaming FWHT + E8S 2.125-bit Compressor for DeepSeek-V4.1-Flash-1214.

Streams shards 02..46 (Embed, Layers 0..39, Head/Norm, DSpark MTP 0..2) directly into isolated
per-shard folders inside /dev/shm RAM disk via HF Xet (~140+ MB/s, zero temp SSD usage!),
compresses all 40x384 + 3x128 = 15,744 MXFP4 MoE experts in parallel across all 8 RTX A4000 GPUs
using H_256 Block-FWHT + Companded E8S 2.125 bpp (global-normalized FP8 e4m3 scales),
preserves all ~11.8 GB dense backbone/attention/shared/embed/head tensors in exact original FP8/BF16,
and immediately deletes each /dev/shm shard directory after saving!

100% crash-resumable via per-shard marker files in <out_dir>/progress/.
"""

import os

# Must be set before importing huggingface_hub / hf_xet!
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "32")

import argparse
import json
import math
import multiprocessing as mp
import re
import shutil
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file

from ds_e8_codec import DSE8GPUContext, dequant_mxfp4_expert, fwht_block_last_dim

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
HAD_DIM = 256
BLOCK_SIZE = 64


def download_shard_xet(shard_name: str, shard_tmp_dir: Path, dl_sem) -> tuple[Path, float]:
    shutil.rmtree(shard_tmp_dir, ignore_errors=True)
    shard_tmp_dir.mkdir(parents=True, exist_ok=True)
    with dl_sem:
        t0 = time.perf_counter()
        last_err = None
        for attempt in range(5):
            try:
                p = Path(
                    hf_hub_download(
                        repo_id=REPO,
                        filename=shard_name,
                        local_dir=str(shard_tmp_dir),
                    )
                )
                return p, time.perf_counter() - t0
            except Exception as e:
                last_err = e
                time.sleep(min(30.0, 3.0 * (attempt + 1)))
        raise RuntimeError(f"Failed to download {shard_name}: {last_err}")


def atomic_save(tensors: dict[str, torch.Tensor], dst: Path):
    tmp = dst.with_suffix(".tmp")
    save_file(tensors, str(tmp))
    tmp.replace(dst)


@torch.no_grad()
def process_one_shard(
    shard_idx: int,
    gpu_id: int,
    out_dir: Path,
    shm_dir: Path,
    dl_sem,
    ctx: DSE8GPUContext,
    keep_vision: bool = False,
):
    shard_name = f"model-{shard_idx:05d}-of-00048.safetensors"
    prog_dir = out_dir / "progress"
    marker = prog_dir / f"shard_{shard_idx:02d}.json"
    if marker.exists():
        return

    dev = ctx.device
    shard_tmp_dir = shm_dir / f"s{shard_idx:02d}"

    try:
        shm_path, t_dl = download_shard_xet(shard_name, shard_tmp_dir, dl_sem)
        sz_gb = shm_path.stat().st_size / 1e9

        t_comp0 = time.perf_counter()
        moe_dir = out_dir / "moe_e8_2bit"
        bb_dir = out_dir / "backbone_parts"

        dense_sd: dict[str, torch.Tensor] = {}
        exp_groups: dict[tuple[str, str], dict[int, tuple[str, str]]] = {}
        pat_main = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")
        pat_mtp = re.compile(r"^mtp\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")

        with safe_open(str(shm_path), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
            key_set = set(keys)
            for k in keys:
                if (k.startswith("vision.") or k.startswith("aligner.")) and not keep_vision:
                    continue
                m1 = pat_main.match(k)
                if m1:
                    L, eidx, proj = int(m1.group(1)), int(m1.group(2)), m1.group(3)
                    sk = k[:-len(".weight")] + ".scale"
                    assert sk in key_set, f"Missing scale {sk}"
                    exp_groups.setdefault((f"layer_{L:02d}", proj), {})[eidx] = (k, sk)
                    continue
                m2 = pat_mtp.match(k)
                if m2:
                    m_id, eidx, proj = int(m2.group(1)), int(m2.group(2)), m2.group(3)
                    sk = k[:-len(".weight")] + ".scale"
                    assert sk in key_set, f"Missing scale {sk}"
                    exp_groups.setdefault((f"mtp_{m_id}", proj), {})[eidx] = (k, sk)
                    continue
                if ".ffn.experts." in k and k.endswith(".scale"):
                    continue
                # Keep all non-expert dense tensors in exact original FP8/BF16!
                dense_sd[k] = sf.get_tensor(k)

            # Save dense part immediately
            dense_bytes = 0
            if dense_sd:
                bb_file = bb_dir / f"shard_{shard_idx:02d}.safetensors"
                atomic_save(dense_sd, bb_file)
                dense_bytes = bb_file.stat().st_size
                del dense_sd

            # Compress every MoE expert group (w1, w3, w2) on GPU!
            proj_stats = {}
            for (prefix, proj), emap in sorted(exp_groups.items()):
                n_exp = max(emap.keys()) + 1
                assert len(emap) == n_exp, f"Non-contiguous experts in {prefix}.{proj}: {len(emap)} vs {n_exp}"
                w0_k, _ = emap[0]
                w0_shape = sf.get_slice(w0_k).get_shape()
                M, K2 = int(w0_shape[0]), int(w0_shape[1])
                K = K2 * 2

                c1_all = torch.empty((n_exp, M, K // 8), dtype=torch.int16)
                sc_all = torch.empty((n_exp, M, K // BLOCK_SIZE), dtype=torch.uint8)
                sg_all = torch.empty((n_exp,), dtype=torch.float32)

                err2_sum = 0.0
                ref2_sum = 0.0

                for eidx in range(n_exp):
                    wk, sk = emap[eidx]
                    wi = sf.get_tensor(wk).to(dev, non_blocking=True)
                    si = sf.get_tensor(sk).to(dev, non_blocking=True)
                    W = dequant_mxfp4_expert(wi, si)
                    W_rot = fwht_block_last_dim(W, HAD_DIM)
                    q = ctx.quantize_e8s_2bit(W_rot, block_size=BLOCK_SIZE, fp8_scales=True)

                    c1_all[eidx] = q["c1"].cpu()
                    sc_all[eidx] = q["scales"].cpu()
                    sg_all[eidx] = q["s_global"]

                    err2_sum += float((W_rot - q["W_hat"]).square().sum().item())
                    ref2_sum += float(W_rot.square().sum().item())

                rel = math.sqrt(err2_sum / max(ref2_sum, 1e-12))
                out_f = moe_dir / f"{prefix}_{proj}.safetensors"
                atomic_save({"c1": c1_all, "scales": sc_all, "s_global": sg_all}, out_f)
                proj_stats[f"{prefix}_{proj}"] = {"rel_err": round(rel, 5), "bytes": out_f.stat().st_size}
                del c1_all, sc_all, sg_all

        t_comp = time.perf_counter() - t_comp0
        info = {
            "shard_idx": shard_idx,
            "shard_name": shard_name,
            "gpu_id": gpu_id,
            "dl_s": round(t_dl, 1),
            "comp_s": round(t_comp, 1),
            "src_gb": round(sz_gb, 2),
            "dense_bytes": dense_bytes,
            "moe": proj_stats,
        }
        marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
        avg_rel = sum(v["rel_err"] for v in proj_stats.values()) / max(len(proj_stats), 1)
        moe_gb = sum(v["bytes"] for v in proj_stats.values()) / 1e9
        mbps = sz_gb * 1000.0 / max(t_dl, 0.1)
        print(
            f"[GPU{gpu_id}] Shard {shard_idx:02d}/46 ({sz_gb:4.2f} GB) | dl={t_dl:4.1f}s ({mbps:5.1f} MB/s) comp={t_comp:5.1f}s | "
            f"MoE={moe_gb:4.2f} GB (rel_err={avg_rel:.5f}) + dense={dense_bytes/1e6:5.1f} MB",
            flush=True,
        )
    finally:
        # Immediately delete temp /dev/shm shard directory!
        shutil.rmtree(shard_tmp_dir, ignore_errors=True)


def _worker_loop(
    gpu_id: int,
    task_q: mp.Queue,
    err_q: mp.Queue,
    dl_sem,
    out_dir_s: str,
    shm_dir_s: str,
    keep_vision: bool,
):
    out_dir = Path(out_dir_s)
    shm_dir = Path(shm_dir_s)
    # Build DSE8GPUContext ONCE per worker GPU!
    ctx = DSE8GPUContext(torch.device(f"cuda:{gpu_id}"))
    while True:
        try:
            shard_idx = task_q.get_nowait()
        except Exception:
            return
        try:
            process_one_shard(shard_idx, gpu_id, out_dir, shm_dir, dl_sem, ctx, keep_vision=keep_vision)
        except Exception as e:
            err_q.put((shard_idx, gpu_id, repr(e)))
            return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default=str(Path.home() / "deepseek_e8" / "dsv41_e8_2bit"))
    p.add_argument("--shm-dir", type=str, default="/dev/shm/dsv41_tmp")
    p.add_argument("--start-shard", type=int, default=2)
    p.add_argument("--end-shard", type=int, default=46)
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--dl-concurrency", type=int, default=2)
    p.add_argument("--keep-vision", action="store_true")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    shm_dir = Path(args.shm_dir)
    (out_dir / "moe_e8_2bit").mkdir(parents=True, exist_ok=True)
    (out_dir / "backbone_parts").mkdir(parents=True, exist_ok=True)
    (out_dir / "progress").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(shm_dir, ignore_errors=True)
    shm_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer & configs into out_dir
    meta_dir = Path.home() / "deepseek_e8" / "meta"
    for fn in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = meta_dir / fn
        dst = out_dir / fn
        if src.exists() and not dst.exists():
            dst.write_bytes(src.read_bytes())

    n_gpus = min(args.gpus, torch.cuda.device_count())
    todo = [s for s in range(args.start_shard, args.end_shard + 1) if not (out_dir / "progress" / f"shard_{s:02d}.json").exists()]
    print(
        f"DeepSeek-V4.1-Flash-1214 E8S-2.125b Compressor (hf_xet) | "
        f"{len(todo)} shards todo | {n_gpus} GPUs | dl_conc={args.dl_concurrency} | out={out_dir}",
        flush=True,
    )
    if not todo:
        print("All shards already completed!", flush=True)
        return

    t0 = time.perf_counter()
    ctx_mp = mp.get_context("spawn")
    task_q = ctx_mp.Queue()
    err_q = ctx_mp.Queue()
    dl_sem = ctx_mp.Semaphore(args.dl_concurrency)
    for s in todo:
        task_q.put(s)

    procs = [
        ctx_mp.Process(
            target=_worker_loop,
            args=(g, task_q, err_q, dl_sem, str(out_dir), str(shm_dir), args.keep_vision),
        )
        for g in range(n_gpus)
    ]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join()

    errs = []
    while not err_q.empty():
        errs.append(err_q.get())
    if errs:
        raise RuntimeError(f"Worker errors: {errs}")

    dt = time.perf_counter() - t0
    tot_gb = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file()) / 1e9
    print(f"\nALL SHARDS ({args.start_shard}..{args.end_shard}) COMPLETED in {dt/60:.1f} min! Total out_dir size = {tot_gb:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
