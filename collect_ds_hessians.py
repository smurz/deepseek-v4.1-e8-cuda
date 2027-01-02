"""
1-Pass Full 40-Layer Exact Hessian Collector for DeepSeek-V4.1-Flash-1214 (760B) on 8x GPUs.

Uses the PPL-5.74 L24S-48 (`moe_leech24_2bit`) model as teacher on a train-only 64x512 (32,768-token)
diverse calibration corpus (24 WikiText-2 train, 16 GSM8K train, 12 MBPP train, 12 SberQuAD RU train —
ZERO overlap with evaluation test splits!) and outputs:
  - H_in_L{00..39}.pt:                  [5120, 5120] float32 in H_256 Block-FWHT coords (4.19 GB)
  - H_w2_L{00..39}_r{0..7}.safetensors: triu_f16 [48, 2655360] float16 (diag-mean normalized to 1.0)
                                        + counts [48] int64 in native H_256-rotated SwiGLU coords (81.6 GB)
"""
import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file

import run_ds_e8 as rds
from ds_e8_codec import fwht_block_last_dim
from ds_leech24_kernels import DSL24SCudaKernels
from ds_nvrtc import DSE8CudaKernels


def build_diverse_train_calib(tok_path: Path, out_path: Path) -> None:
    """Build 64x512 (32,768-token) train-only calibration corpus (zero test-split overlap)."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))

    def collect_chunks(texts, target_chunks, seq_len=512):
        buf, chunks = [], []
        for t in texts:
            if not t or not isinstance(t, str):
                continue
            buf.extend(tok.encode(t + "\n\n", add_special_tokens=False).ids)
            while len(buf) >= seq_len:
                chunks.append(buf[:seq_len])
                buf = buf[seq_len:]
                if len(chunks) >= target_chunks:
                    return chunks
        return chunks

    def load_parquet_texts(repo, pattern_sub, col_fn, max_rows=8000):
        files = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and pattern_sub in f]
        assert files, f"No parquet matching {pattern_sub} in {repo}"
        p = hf_hub_download(repo, filename=files[0], repo_type="dataset")
        tbl = pq.read_table(p)
        n = min(tbl.num_rows, max_rows)
        return [col_fn({c: tbl[c][i].as_py() for c in tbl.column_names}) for i in range(n)]

    c_wiki = collect_chunks(load_parquet_texts("Salesforce/wikitext", "wikitext-2-raw-v1/train", lambda r: r["text"], 12000), 24)
    c_gsm = collect_chunks(load_parquet_texts("openai/gsm8k", "main/train", lambda r: f"Question: {r['question']}\nAnswer: {r['answer']}", 2000), 16)
    c_code = collect_chunks(load_parquet_texts("google-research-datasets/mbpp", "full/train", lambda r: f"# {r.get('text','')}\n{r.get('code','')}", 1000), 12)
    c_ru = collect_chunks(load_parquet_texts("kuznetsoffandrey/sberquad", "train", lambda r: f"{r.get('context','')}\nВопрос: {r.get('question','')}", 2000), 12)

    all_chunks = c_wiki + c_gsm + c_code + c_ru
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"chunks": all_chunks, "counts": {"wiki": len(c_wiki), "gsm8k": len(c_gsm), "mbpp": len(c_code), "ru": len(c_ru)}}),
        encoding="utf-8",
    )


def build_triu_indices_2304() -> torch.Tensor:
    r, c = torch.triu_indices(2304, 2304)
    return (r * 2304 + c).contiguous()


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--calib", type=str, default="calib_64x512.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    model_dir = Path(args.model_dir)
    calib_path = Path(args.calib)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_layers = 40

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rds.world_size = world_size
    rds.rank = rank
    rds.use_shm_ar = True

    try:
        if (os.cpu_count() or 0) >= 64 and world_size == 8:
            os.sched_setaffinity(0, set(range(0, 32)) if local_rank < 4 else set(range(32, 64)))
    except Exception:
        pass

    dist.init_process_group("nccl")
    dev = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(dev)
    torch.set_num_threads(4)

    if rank == 0 and not calib_path.exists():
        print(f"Building diverse 64x512 train-only calibration corpus -> {calib_path}...", flush=True)
        build_diverse_train_calib(model_dir / "tokenizer.json", calib_path)
    dist.barrier()

    chunks = json.loads(calib_path.read_text(encoding="utf-8"))["chunks"]

    cfg = json.loads((model_dir / "inference_config.json").read_text(encoding="utf-8"))
    cfg["vision_n_layers"] = 0
    cfg["max_batch_size"] = 1
    cfg["max_seq_len"] = 1024
    margs = rds.ModelArgs(**cfg)

    _, tok = rds.load_compiled_tokenizer(model_dir / "tokenizer.json")
    compute_stream = torch.cuda.Stream(dev)
    cu_inst = DSE8CudaKernels.get(dev)
    cu_inst.set_stream(compute_stream)
    DSL24SCudaKernels.get(dev).set_stream(compute_stream)
    torch.cuda.set_stream(compute_stream)

    shm_path = f"/dev/shm/dsv41_h40_{os.getppid()}.bin"
    shm_bytes = (4 * 8 * 40960 * 2) + 4096
    if rank == 0:
        with open(shm_path, "wb") as f:
            f.write(b"\x00" * shm_bytes)
        os.chmod(shm_path, 0o600)
    dist.barrier()
    cu_inst.init_shm_comm(shm_path, rank, world_size)
    dist.barrier()
    if rank == 0:
        try:
            os.unlink(shm_path)
        except OSError:
            pass

    model = rds.DeepSeekV41E8Transformer(
        margs, model_dir=model_dir, backend_tok=tok, device=dev,
        vram_moe_layers=27, use_triton=True, disable_engram=False,
        enable_mtp=False, moe_bits=2.0, moe_mode="leech24",
    )
    model.load_weights(model_dir)

    n_loc = 384 // world_size
    my_in_layers = {L for L in range(n_layers) if (L % world_size) == rank}
    H_in = {L: torch.zeros((5120, 5120), dtype=torch.float64, device="cpu") for L in my_in_layers}
    w2_acts = [[[] for _ in range(n_loc)] for _ in range(n_layers)]
    lker = DSL24SCudaKernels.get(dev)

    def wrap_moe(L: int, mod):
        acts_L = w2_acts[L]
        own_in = L in my_in_layers

        def _fast_collect_forward(x: torch.Tensor, prof=None) -> torch.Tensor:
            shape = x.shape
            x2d = x.view(-1, mod.dim)
            weights, indices = mod.gate(x2d)
            x_rot_f32 = fwht_block_last_dim(x2d.float(), 256)
            if own_in:
                H_in[L].add_((x_rot_f32.T @ x_rot_f32).cpu())
            x_rot = x_rot_f32.to(torch.bfloat16)
            y = torch.zeros_like(x2d, dtype=torch.float32)
            counts = torch.bincount(indices.flatten(), minlength=mod.n_routed_experts).tolist()
            st_e, en_e = mod.experts_start_idx, mod.experts_end_idx
            for global_i in range(st_e, en_e):
                if counts[global_i] == 0:
                    continue
                loc_i = global_i - st_e
                idx, top = torch.where(indices == global_i)
                xr = x_rot[idx]
                w = weights[idx, top, None]

                lo1, hi1, g61, gb1 = mod._get_l24_mat("w1", loc_i, dev)
                W1_bf = lker.decode_matrix_bf16(lo1, hi1, g61, gb1, M=2304)
                gate = F.linear(xr, W1_bf).float()
                lo3, hi3, g63, gb3 = mod._get_l24_mat("w3", loc_i, dev)
                W3_bf = lker.decode_matrix_bf16(lo3, hi3, g63, gb3, M=2304)
                up = F.linear(xr, W3_bf).float()
                if mod.swiglu_limit > 0:
                    up = up.clamp(-mod.swiglu_limit, mod.swiglu_limit)
                    gate = gate.clamp(max=mod.swiglu_limit)
                h = (F.silu(gate) * up) * w
                h_rot_f32 = fwht_block_last_dim(h, 256)
                acts_L[loc_i].append(h_rot_f32.cpu())
                h_rot = h_rot_f32.to(torch.bfloat16)
                lo2, hi2, g62, gb2 = mod._get_l24_mat("w2", loc_i, dev)
                W2_bf = lker.decode_matrix_bf16(lo2, hi2, g62, gb2, M=5120)
                y[idx] += F.linear(h_rot, W2_bf).float()

            y += mod.shared_experts(x2d).float()
            if world_size > 1:
                dist.all_reduce(y)
            return y.type_as(x).view(shape)

        mod.forward = _fast_collect_forward

    for L in range(n_layers):
        wrap_moe(L, model.layers[L].ffn)

    t0 = time.perf_counter()
    for ci, ch in enumerate(chunks):
        model.reset_caches()
        ids_t = torch.tensor([ch], dtype=torch.long, device=dev)
        _ = model(ids_t, start_pos=0, full_logits=False)
        if rank == 0 and (ci == 0 or (ci + 1) % 8 == 0 or ci == len(chunks) - 1):
            dt = time.perf_counter() - t0
            print(f"  [ALL 40L] chunk {ci+1:2d}/{len(chunks)} ({(ci+1)*512:,} tok) | {dt:5.1f}s", flush=True)

    torch.cuda.synchronize(dev)
    dist.barrier()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    triu_flat_gpu = build_triu_indices_2304().to(dev)
    n_triu = int(triu_flat_gpu.numel())
    n_tok_total = float(len(chunks) * 512)

    for L in range(n_layers):
        if L in my_in_layers:
            p_in = out_dir / f"H_in_L{L:02d}.pt"
            tmp_in = p_in.with_suffix(".tmp")
            torch.save((H_in[L] / n_tok_total).float(), tmp_in)
            tmp_in.replace(p_in)
            H_in[L] = None

        triu_f16 = torch.zeros((n_loc, n_triu), dtype=torch.float16)
        c_L = torch.zeros((n_loc,), dtype=torch.int64)
        acts_L = w2_acts[L]
        for loc_i in range(n_loc):
            lst = acts_L[loc_i]
            if not lst:
                continue
            A_cpu = torch.cat(lst, dim=0)
            acts_L[loc_i] = None
            n_tok = int(A_cpu.shape[0])
            c_L[loc_i] = n_tok
            G = torch.zeros((2304, 2304), dtype=torch.float32, device=dev)
            for st in range(0, n_tok, 4096):
                a_g = A_cpu[st : st + 4096].to(dev)
                G.addmm_(a_g.T, a_g)
            dm = float(torch.diag(G).mean().item())
            if dm > 1e-12:
                g_triu = (G.view(-1).index_select(0, triu_flat_gpu) / dm).clamp(-65000.0, 65000.0).to(torch.float16)
                triu_f16[loc_i] = g_triu.cpu()
            else:
                c_L[loc_i] = 0
            del A_cpu, G

        p_w2 = out_dir / f"H_w2_L{L:02d}_r{rank}.safetensors"
        tmp_w2 = p_w2.with_suffix(".tmp")
        save_file({"triu_f16": triu_f16, "counts": c_L}, str(tmp_w2))
        tmp_w2.replace(p_w2)
        w2_acts[L] = None

    dist.barrier()
    if rank == 0:
        tot_gb = sum(f.stat().st_size for f in out_dir.glob("*")) / 1e9
        print(f"[DONE] Saved 40L Hessians ({tot_gb:.2f} GB) in {time.perf_counter()-t0:.1f}s!", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
