"""Unit parity verification for all v6 fused NVRTC CUDA kernels vs exact PyTorch reference."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ds_e8_codec import fwht_block_last_dim
from ds_kernels import act_quant, build_engram_e8_lut, fp8_linear
from ds_nvrtc import DSE8CudaKernels


def main():
    dev = torch.device("cuda:0")
    cu = DSE8CudaKernels.get(dev)
    stream = torch.cuda.Stream(dev)
    cu.set_stream(stream)
    torch.cuda.set_stream(stream)

    torch.manual_seed(42)
    with torch.inference_mode():
        # 1. BF16 matvec + gate_sqrtsoftplus_topk
        x = torch.randn(5120, dtype=torch.bfloat16, device=dev)
        w = torch.randn(384, 5120, dtype=torch.bfloat16, device=dev) * 0.02
        bias = torch.randn(384, dtype=torch.float32, device=dev) * 0.1
        logits_ref = F.linear(x.float(), w.float())
        scores_ref = F.softplus(logits_ref / 1.0).sqrt()
        _, idx_ref = torch.topk(scores_ref + bias, 6, dim=-1)
        w_ref = scores_ref[idx_ref]
        w_ref = w_ref / (w_ref.sum() + 1e-20) * 1.5

        w_cu, idx_cu = cu.gate_bf16_topk(x, w, bias, topk=6, inv_temp=1.0, route_scale=1.5)
        torch.cuda.synchronize()
        idx_eq = bool((idx_cu.long() == idx_ref).all().item())
        w_diff = (w_cu - w_ref).abs().max().item()
        print(f"[PARITY] gate_bf16_topk: idx_eq={idx_eq} w_max_diff={w_diff:.2e}")
        assert idx_eq and w_diff < 1e-4

        # 2. kv_norm_rope_aq_store_d512
        kv_raw = torch.randn(512, dtype=torch.bfloat16, device=dev)
        nw = torch.randn(512, dtype=torch.bfloat16, device=dev)
        ang = torch.randn(32, dtype=torch.float32, device=dev)
        fcs = torch.stack([ang.cos(), ang.sin()], dim=-1).contiguous()
        fc = torch.complex(fcs[:, 0], fcs[:, 1])
        v_ref = (kv_raw.float() * torch.rsqrt(kv_raw.float().pow(2).mean() + 1e-20) * nw.float()).to(torch.bfloat16)
        pe = torch.view_as_complex(v_ref[448:].float().view(32, 2)) * fc
        v_ref = torch.cat([v_ref[:448], torch.view_as_real(pe).flatten().to(torch.bfloat16)], dim=0)
        v_ref = act_quant(v_ref.unsqueeze(0), inplace=True)[0]

        cache = torch.zeros(128, 512, dtype=torch.bfloat16, device=dev)
        cu.kv_norm_rope_aq_store(kv_raw, nw, fcs, cache[7], eps=1e-20)
        torch.cuda.synchronize()
        kv_diff = (cache[7].float() - v_ref.float()).abs().max().item()
        print(f"[PARITY] kv_norm_rope_aq_store: max_diff={kv_diff:.2e}")
        assert kv_diff < 0.05

        # 3. sparse_attn_dual_invrope_aq_d512 (both cmp_idxs=None and cmp_idxs!=None)
        H = 8
        q = torch.randn(1, 1, H, 512, dtype=torch.bfloat16, device=dev) * 0.1
        win = torch.randn(128, 512, dtype=torch.bfloat16, device=dev) * 0.1
        cmp_kv = torch.randn(600, 512, dtype=torch.bfloat16, device=dev) * 0.1
        cidx = torch.randperm(600, device=dev, dtype=torch.int32)[:400].sort().values.contiguous()
        sink = torch.randn(H, dtype=torch.float32, device=dev)
        scale = 512.0 ** -0.5

        for label, idxs_t, n_cmp in [("indexed_400", cidx, 400), ("contiguous_200", None, 200), ("window_only", None, 0)]:
            if n_cmp == 0:
                kv_cat = win[:50]
            elif idxs_t is None:
                kv_cat = torch.cat([win[:50], cmp_kv[:n_cmp]], dim=0)
            else:
                kv_cat = torch.cat([win[:50], cmp_kv[idxs_t.long()]], dim=0)
            sc = (q[0, 0].float() @ kv_cat.float().T) * scale
            sc_s = torch.cat([sc, sink[:, None]], dim=-1)
            p = torch.softmax(sc_s, dim=-1)[:, :-1]
            o_ref = (p @ kv_cat.float()).to(torch.bfloat16)
            pe_o = torch.view_as_complex(o_ref[:, 448:].float().view(H, 32, 2)) * fc.conj()[None, :]
            o_ref = torch.cat([o_ref[:, :448], torch.view_as_real(pe_o).flatten(1).to(torch.bfloat16)], dim=-1)
            o_ref = act_quant(o_ref, inplace=True)

            o_cu = cu.sparse_attn_dual_invrope_aq(q, win, cmp_kv if n_cmp > 0 else None, idxs_t, sink, fcs, scale, 50, n_cmp)[0, 0]
            torch.cuda.synchronize()
            diff = (o_cu.float() - o_ref.float()).abs().max().item()
            print(f"[PARITY] sattn_dual ({label}): max_diff={diff:.2e}")
            assert diff < 0.02

        # 4. engram_decode_s1 + engram_gate_inject_s1
        lut = build_engram_e8_lut(dev)
        q_u8 = torch.randint(0, 256, (24, 32), dtype=torch.uint8, pin_memory=True)
        d_f16 = (torch.randn(24, dtype=torch.float16).abs() * 0.1).pin_memory()
        emb_cu = cu.engram_decode_s1(q_u8, d_f16, lut)
        torch.cuda.synchronize()
        x_rot = lut[q_u8.to(dev).long()].flatten(-2) * d_f16.to(dev).float().unsqueeze(-1)
        emb_ref = fwht_block_last_dim(x_rot, 256).to(torch.bfloat16).reshape(1, 1, 6144)
        eng_dec_diff = (emb_cu.float() - emb_ref.float()).abs().max().item()
        print(f"[PARITY] engram_decode_s1: max_diff={eng_dec_diff:.2e}")
        assert eng_dec_diff < 0.02

        h_in = torch.randn(1, 1, 4, 5120, dtype=torch.bfloat16, device=dev)
        kv_eng = torch.randn(25600, dtype=torch.bfloat16, device=dev)
        qw = torch.randn(4, 5120, dtype=torch.float32, device=dev)
        kw = torch.randn(4, 5120, dtype=torch.float32, device=dev)
        hk = kv_eng[: 4 * 5120].view(4, 5120).float()
        hv = kv_eng[4 * 5120 :].view(1, 5120).float()
        hn = h_in[0, 0].float() * torch.rsqrt(h_in[0, 0].float().pow(2).mean(-1, keepdim=True) + 1e-20) * qw
        kn = hk * torch.rsqrt(hk.pow(2).mean(-1, keepdim=True) + 1e-20) * kw
        dot = (hn * kn).sum(-1, keepdim=True) * (5120.0 ** -0.5)
        g = torch.sigmoid(dot.abs().clamp_min(1e-6).sqrt() * dot.sign())
        h_ref = (h_in[0, 0].float() + g * hv).to(torch.bfloat16)
        h_cu = cu.engram_gate_inject_s1(h_in, kv_eng, (qw * kw).contiguous(), eps=1e-20)[0, 0]
        torch.cuda.synchronize()
        eng_inj_diff = (h_cu.float() - h_ref.float()).abs().max().item()
        print(f"[PARITY] engram_gate_inject_s1: max_diff={eng_inj_diff:.2e}")
        assert eng_inj_diff < 0.02

        # 5. Stage 2 Batched Small-M kernels (S=6): fp8_gemm_small_m, bf16_gemm_small_m, e8s_gemm_small_m, sparse_attn_multi!
        S = 6
        x_m = torch.randn(S, 5120, dtype=torch.bfloat16, device=dev) * 0.2
        w_fp8 = torch.randn(512, 5120, device=dev).clamp(-400, 400).to(torch.float8_e4m3fn)
        sc_fp8 = torch.full((16, 160), 0.125, dtype=torch.float32, device=dev).to(torch.float8_e8m0fnu)
        y_fp8_cu = cu.fp8_gemm_small_m(x_m, w_fp8, sc_fp8)
        y_fp8_ref = fp8_linear(x_m, w_fp8, sc_fp8, use_cuda=False)
        torch.cuda.synchronize()
        d_fp8m = (y_fp8_cu.float() - y_fp8_ref.float()).abs().max().item()
        print(f"[PARITY] fp8_gemm_small_m (S=6, 512x5120): max_diff={d_fp8m:.2e}")
        assert d_fp8m < 0.05

        # Also test K=15360 (mtp.0.main_proj!)
        x_15k = torch.randn(S, 15360, dtype=torch.bfloat16, device=dev) * 0.1
        w_15k = torch.randn(256, 15360, device=dev).clamp(-400, 400).to(torch.float8_e4m3fn)
        sc_15k = torch.full((8, 480), 0.125, dtype=torch.float32, device=dev).to(torch.float8_e8m0fnu)
        y_15k_cu = cu.fp8_gemm_small_m(x_15k, w_15k, sc_15k)
        y_15k_ref = fp8_linear(x_15k, w_15k, sc_15k, use_cuda=False)
        torch.cuda.synchronize()
        d_15k = (y_15k_cu.float() - y_15k_ref.float()).abs().max().item()
        print(f"[PARITY] fp8_gemm_small_m (S=6, K=15360): max_diff={d_15k:.2e}")
        assert d_15k < 0.1

        # bf16_gemm_small_m
        w_bf16 = torch.randn(384, 5120, dtype=torch.bfloat16, device=dev) * 0.02
        out_bf16m = torch.empty((S, 384), dtype=torch.float32, device=dev)
        cu.bf16_gemm_small_m(x_m, w_bf16, out_bf16m, out_f32=True)
        ref_bf16m = F.linear(x_m.float(), w_bf16.float())
        torch.cuda.synchronize()
        d_bf16m = (out_bf16m - ref_bf16m).abs().max().item()
        print(f"[PARITY] bf16_gemm_small_m (S=6): max_diff={d_bf16m:.2e}")
        assert d_bf16m < 1e-3

        # e8s_2bit_fp8sc_gemm_small_m with nibble-packed gather & scatter-add!
        from ds_e8_codec import build_e8s_tables
        _, _, _, _, _, full_cb_inv = build_e8s_tables(4096)
        cb_bf16 = torch.from_numpy(full_cb_inv).to(dev, dtype=torch.bfloat16)
        c1 = torch.randint(-32768, 32768, (256, 640), dtype=torch.int16, device=dev)
        sc_u8 = torch.randint(16, 120, (256, 80), dtype=torch.uint8, device=dev)
        sg = 0.05
        # Pick 3 rows out of 6: [1, 3, 5]
        packed = 1 | (3 << 4) | (5 << 8)
        y_e8_cu = torch.zeros((S, 256), dtype=torch.float32, device=dev)
        cu.e8s_gemm_small_m_ptr(x_m, c1.data_ptr(), sc_u8.data_ptr(), 256, sg, 3, out_f32=y_e8_cu, accumulate=True, in_idx_packed=packed, out_idx_packed=packed)
        # Compare vs e8s_matvec single-row reference
        y_e8_ref = torch.zeros((S, 256), dtype=torch.float32, device=dev)
        for r in (1, 3, 5):
            y_e8_ref[r] = cu.e8s_matvec(x_m[r], c1, sc_u8, sg)
        torch.cuda.synchronize()
        d_e8m = (y_e8_cu - y_e8_ref).abs().max().item()
        print(f"[PARITY] e8s_gemm_small_m (packed [1,3,5]): max_diff={d_e8m:.2e}")
        assert d_e8m < 1e-4

        # sparse_attn_multi_invrope_aq (causal wrap-around start_pos=126, S=6!)
        q_m = torch.randn(1, S, H, 512, dtype=torch.bfloat16, device=dev) * 0.1
        new_kv = torch.randn(S, 512, dtype=torch.bfloat16, device=dev) * 0.1
        ang_s = torch.randn(S, 32, dtype=torch.float32, device=dev)
        fcs_s = torch.stack([ang_s.cos(), ang_s.sin()], dim=-1).contiguous()
        fc_s = torch.complex(fcs_s[..., 0], fcs_s[..., 1])
        o_m_cu = cu.sparse_attn_multi_invrope_aq(q_m, win, new_kv, cmp_kv, None, sink, fcs_s, scale, start_pos=126, is_causal=True, compress_ratio=2, max_cmp=66)
        torch.cuda.synchronize()
        max_sd = 0.0
        for s_i in range(S):
            pq = 126 + s_i
            w_st = max(0, pq + 1 - 128)
            old_slots = [p % 128 for p in range(w_st, 126)]
            nc = (pq + 1) // 2
            kv_cat = torch.cat([win[old_slots], new_kv[: s_i + 1], cmp_kv[:nc]], dim=0)
            sc_i = (q_m[0, s_i].float() @ kv_cat.float().T) * scale
            p_i = torch.softmax(torch.cat([sc_i, sink[:, None]], dim=-1), dim=-1)[:, :-1]
            o_i = (p_i @ kv_cat.float()).to(torch.bfloat16)
            pe_i = torch.view_as_complex(o_i[:, 448:].float().view(H, 32, 2)) * fc_s[s_i].conj()[None, :]
            o_i = torch.cat([o_i[:, :448], torch.view_as_real(pe_i).flatten(1).to(torch.bfloat16)], dim=-1)
            o_i = act_quant(o_i, inplace=True)
            max_sd = max(max_sd, (o_m_cu[0, s_i].float() - o_i.float()).abs().max().item())
        print(f"[PARITY] sparse_attn_multi (causal wrap start_pos=126, S=6): max_diff={max_sd:.2e}")
        assert max_sd < 0.02

        print("ALL v6 + Stage 2 BATCHED KERNEL PARITY TESTS PASSED!")


if __name__ == "__main__":
    main()
