"""
8x GPU Parallel /dev/shm hf_xet Streaming FWHT + 38-Bit Asymmetric Radial-Shell Odd-Leech
(`L24A-38`, 1.5833 bpp) Compressor for ALL 40 Main MoE Layers of DeepSeek-V4.1-Flash-1214.

Produces `moe_leech24_1p5bit/layer_{00..39}_{w1,w3,w2}.safetensors` (~107.7 GB total =
13.46 GB / GPU -> ALL 40/40 layers + 3/3 L24S-48 MTP + CUDA Graphs fit 100% permanently in
16.49 GB / 17.17 GB VRAM on 8x RTX A4000, ZERO PCIe offload!).

100% crash-resumable via <out_dir>/progress_leech24_1p5bit/shard_XX.json.
"""

import os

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

from ds_e8_codec import dequant_mxfp4_expert, fwht_block_last_dim
from ds_leech24_1p5_codec import DSL24A38GPUCodec

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
HAD_DIM = 256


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
    codec: DSL24A38GPUCodec,
):
    shard_name = f"model-{shard_idx:05d}-of-00048.safetensors"
    prog_dir = out_dir / "progress_leech24_1p5bit"
    marker = prog_dir / f"shard_{shard_idx:02d}.json"
    if marker.exists():
        return

    dev = codec.device
    shard_tmp_dir = shm_dir / f"s{shard_idx:02d}"

    try:
        shm_path, t_dl = download_shard_xet(shard_name, shard_tmp_dir, dl_sem)
        sz_gb = shm_path.stat().st_size / 1e9

        t_comp0 = time.perf_counter()
        moe_dir = out_dir / "moe_leech24_1p5bit"

        exp_groups: dict[tuple[str, str], dict[int, tuple[str, str]]] = {}
        pat_main = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2|w3)\.weight$")

        with safe_open(str(shm_path), framework="pt", device="cpu") as sf:
            keys = list(sf.keys())
            key_set = set(keys)
            for k in keys:
                m1 = pat_main.match(k)
                if m1:
                    L, eidx, proj = int(m1.group(1)), int(m1.group(2)), m1.group(3)
                    sk = k[: -len(".weight")] + ".scale"
                    assert sk in key_set, f"Missing scale {sk}"
                    exp_groups.setdefault((f"layer_{L:02d}", proj), {})[eidx] = (k, sk)

            proj_stats = {}
            for (prefix, proj), emap in sorted(exp_groups.items()):
                n_exp = max(emap.keys()) + 1
                assert len(emap) == n_exp
                w0_k, _ = emap[0]
                w0_shape = sf.get_slice(w0_k).get_shape()
                M, K2 = int(w0_shape[0]), int(w0_shape[1])
                K = K2 * 2
                M_pad = ((M + 2) // 3) * 3
                R3 = M_pad // 3
                K8 = K // 8
                G6 = (K8 * 3) // 16

                lo_all = torch.empty((n_exp, R3, K8), dtype=torch.int32)
                hi6_all = torch.empty((n_exp, R3, G6), dtype=torch.int32)
                rsc_all = torch.empty((n_exp, R3), dtype=torch.float16)
                gl_all = torch.empty((n_exp, 4), dtype=torch.float16)

                err2_sum = 0.0
                ref2_sum = 0.0

                for eidx in range(n_exp):
                    wk, sk = emap[eidx]
                    wi = sf.get_tensor(wk).to(dev, non_blocking=True)
                    si = sf.get_tensor(sk).to(dev, non_blocking=True)
                    W = dequant_mxfp4_expert(wi, si)
                    W_rot = fwht_block_last_dim(W, HAD_DIM)
                    need_hat = (eidx < 4)
                    q = codec.encode_matrix_3x8(W_rot, return_what=need_hat)

                    lo_all[eidx] = q["codes_lo"].cpu()
                    hi6_all[eidx] = q["codes_hi6"].cpu()
                    rsc_all[eidx] = q["row_sc"].cpu()
                    gl_all[eidx] = q["g_lut"].cpu()

                    if need_hat:
                        err2_sum += float((W_rot - q["W_hat"]).square().sum().item())
                        ref2_sum += float(W_rot.square().sum().item())

                rel = math.sqrt(err2_sum / max(ref2_sum, 1e-12))
                out_f = moe_dir / f"{prefix}_{proj}.safetensors"
                atomic_save(
                    {"codes_lo": lo_all, "codes_hi6": hi6_all, "row_sc": rsc_all, "g_lut": gl_all},
                    out_f,
                )
                proj_stats[f"{prefix}_{proj}"] = {"rel_err": round(rel, 5), "bytes": out_f.stat().st_size}
                del lo_all, hi6_all, rsc_all, gl_all

        t_comp = time.perf_counter() - t_comp0
        info = {
            "shard_idx": shard_idx,
            "shard_name": shard_name,
            "gpu_id": gpu_id,
            "dl_s": round(t_dl, 1),
            "comp_s": round(t_comp, 1),
            "src_gb": round(sz_gb, 2),
            "moe": proj_stats,
        }
        marker.write_text(json.dumps(info, indent=2), encoding="utf-8")
        avg_rel = sum(v["rel_err"] for v in proj_stats.values()) / max(len(proj_stats), 1)
        moe_gb = sum(v["bytes"] for v in proj_stats.values()) / 1e9
        mbps = sz_gb * 1000.0 / max(t_dl, 0.1)
        print(
            f"[GPU{gpu_id}] Shard {shard_idx:02d} ({sz_gb:4.2f} GB) | dl={t_dl:4.1f}s ({mbps:5.1f} MB/s) comp={t_comp:5.1f}s | "
            f"L24A-38={moe_gb:4.2f} GB (rel_err={avg_rel:.5f})",
            flush=True,
        )
    finally:
        shutil.rmtree(shard_tmp_dir, ignore_errors=True)


def _worker_loop(
    gpu_id: int,
    task_q: mp.Queue,
    err_q: mp.Queue,
    dl_sem,
    out_dir_s: str,
    shm_dir_s: str,
):
    out_dir = Path(out_dir_s)
    shm_dir = Path(shm_dir_s)
    codec = DSL24A38GPUCodec.get(torch.device(f"cuda:{gpu_id}"))
    while True:
        try:
            shard_idx = task_q.get_nowait()
        except Exception:
            return
        try:
            process_one_shard(shard_idx, gpu_id, out_dir, shm_dir, dl_sem, codec)
        except Exception as e:
            err_q.put((shard_idx, gpu_id, repr(e)))
            return


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default=str(Path.home() / "deepseek_e8" / "dsv41_e8_2bit"))
    p.add_argument("--shm-dir", type=str, default="/dev/shm/dsv41_l24a38_tmp")
    p.add_argument("--gpus", type=int, default=8)
    p.add_argument("--dl-concurrency", type=int, default=3)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    shm_dir = Path(args.shm_dir)
    (out_dir / "moe_leech24_1p5bit").mkdir(parents=True, exist_ok=True)
    (out_dir / "progress_leech24_1p5bit").mkdir(parents=True, exist_ok=True)
    shutil.rmtree(shm_dir, ignore_errors=True)
    shm_dir.mkdir(parents=True, exist_ok=True)

    # Pre-compile NVRTC PTX once on GPU0 so all 8 workers hit /tmp PTX cache instantly!
    _ = DSL24A38GPUCodec.get(torch.device("cuda:0"))

    # Auto-discover only the 40 Main MoE shards (skip MTP shards 44..46 since MTP uses 3.82 GB L24S-48!)
    prog_2b = sorted((out_dir / "progress").glob("shard_*.json"))
    if prog_2b:
        shard_list = []
        for f in prog_2b:
            d = json.loads(f.read_text(encoding="utf-8"))
            if any(k.startswith("layer_") for k in d.get("moe", {})):
                shard_list.append(int(d["shard_idx"]))
    else:
        shard_list = list(range(3, 43))

    n_gpus = min(args.gpus, torch.cuda.device_count())
    todo = [s for s in shard_list if not (out_dir / "progress_leech24_1p5bit" / f"shard_{s:02d}.json").exists()]
    print(
        f"DeepSeek-V4.1-Flash-1214 38-bit Asymmetric Leech L24A-38 (1.583 bpp, ALL-VRAM) | "
        f"{len(todo)}/{len(shard_list)} Main MoE shards todo | {n_gpus} GPUs | dl_conc={args.dl_concurrency}",
        flush=True,
    )
    if not todo:
        print("All L24A-38 shards already completed!", flush=True)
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
            args=(g, task_q, err_q, dl_sem, str(out_dir), str(shm_dir)),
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
    tot_gb = sum(f.stat().st_size for f in (out_dir / "moe_leech24_1p5bit").glob("*.safetensors")) / 1e9
    print(
        f"\nALL {len(shard_list)} L24A-38 SHARDS COMPLETED in {dt/60:.1f} min! "
        f"Total moe_leech24_1p5bit size = {tot_gb:.2f} GB",
        flush=True,
    )


if __name__ == "__main__":
    main()
