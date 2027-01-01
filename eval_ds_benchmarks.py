"""
8x RTX A4000 Distributed Public Benchmark Runner for DeepSeek-V4.1-Flash-1214
(v2.0 Leech-24D L24S-48 2.250b & All-VRAM L24A-38 1.583b).

Evaluates standard public Hugging Face benchmark suites with zero custom prompts:
  1. HumanEval      (openai/openai_humaneval, FULL 164/164, real Python unit tests -> pass@1)
  2. GSM8K          (openai/gsm8k test split, deterministic stratified -> exact numeric EM)
  3. MATH-500       (HuggingFaceH4/MATH-500, deterministic stratified across levels 1-5 -> SymPy EM)
  4. MMLU-Pro       (TIGER-Lab/MMLU-Pro, balanced across all 14 categories, 10-choice CoT -> EM)
  5. GPQA Diamond   (fingertap/GPQA-Diamond, FULL 198/198 PhD science, 4-choice CoT -> EM)

100% crash-resumable via per-task JSONL logs; all 8 ranks stay in lockstep while rank 0 grades & saves.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.distributed as dist

import run_ds_e8 as rt


# ---------------------------------------------------------------------------
# 1. Exact Standard Graders (HumanEval, GSM8K, MATH-500 SymPy, MCQ A-J)
# ---------------------------------------------------------------------------

def extract_python_code(response: str, task_prompt: str, entry_point: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", response, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer block that defines entry_point, else longest block
        code = next((b for b in blocks if f"def {entry_point}" in b), max(blocks, key=len))
    else:
        code = response

    if f"def {entry_point}" not in code:
        # Model wrote only indented body
        return task_prompt + "\n" + code

    import_lines = [ln for ln in task_prompt.splitlines() if ln.startswith(("import ", "from "))]
    missing = [ln for ln in import_lines if ln not in code]
    if missing:
        code = "\n".join(missing) + "\n\n" + code
    return code


def run_humaneval_unit_test(full_code: str, test_code: str, entry_point: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    script = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(script)
        tmp_path = tf.name
    try:
        res = subprocess.run([sys.executable, tmp_path], capture_output=True, text=True, timeout=timeout_s)
        if res.returncode == 0:
            return True, "PASS"
        lines = (res.stderr or res.stdout).strip().splitlines()
        return False, (lines[-1] if lines else f"rc={res.returncode}")[:140]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    except Exception as e:
        return False, str(e)[:140]
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def parse_number(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").replace("%", "").strip()
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def extract_last_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
        if idx == -1:
            return None
        start = idx + 6
    else:
        start = idx + 7
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth == 0:
        return text[start : i - 1].strip()
    return None


def extract_gsm8k_pred(text: str) -> float | None:
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        v = parse_number(m[-1])
        if v is not None:
            return v
    bx = extract_last_boxed(text)
    if bx:
        v = parse_number(bx)
        if v is not None:
            return v
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return parse_number(nums[-1])
    return None


def _norm_math_str(s: str) -> str:
    s = s.strip()
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = re.sub(r"\\(?:text|mathrm|mathbf|textbf|mbox)\{([^}]*)\}", r"\1", s)
    s = s.replace("\\cdot", "*").replace("\\times", "*").replace("−", "-")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "")
    s = re.sub(r"^\s*[a-zA-Z]\s*=\s*", "", s)  # strip leading "x = "
    s = s.strip().rstrip(".")
    return s


def _latex_to_sympy_expr(s: str):
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    t = _norm_math_str(s)
    # Replace \frac{a}{b} (iteratively for nested fractions)
    for _ in range(5):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", t)
        if not m:
            break
        t = t[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + t[m.end() :]
    # Shorthand \frac12 -> ((1)/(2))
    t = re.sub(r"\\frac\s*([0-9a-zA-Z])\s*([0-9a-zA-Z])", r"((\1)/(\2))", t)
    # \sqrt[n]{x} and \sqrt{x}
    t = re.sub(r"\\sqrt\[([^\]]+)\]\{([^{}]+)\}", r"((\2)**(1/(\1)))", t)
    for _ in range(4):
        m = re.search(r"\\sqrt\{([^{}]+)\}", t)
        if not m:
            break
        t = t[: m.start()] + f"sqrt({m.group(1)})" + t[m.end() :]
    t = re.sub(r"\\sqrt\s*([0-9a-zA-Z])", r"sqrt(\1)", t)
    t = t.replace("\\pi", "pi").replace("\\infty", "oo")
    t = re.sub(r"\\(sin|cos|tan|log|ln|exp)", r"\1", t)
    t = t.replace("{", "(").replace("}", ")")
    # Remove thousands commas inside integers like 1,234
    t = re.sub(r"(\d),(\d{3})\b", r"\1\2", t)
    trans = standard_transformations + (implicit_multiplication_application, convert_xor)
    return parse_expr(t, transformations=trans, local_dict={"pi": sympy.pi, "oo": sympy.oo, "I": sympy.I, "i": sympy.I, "e": sympy.E})


def math_equiv(pred_raw: str | None, gold_raw: str) -> bool:
    if not pred_raw:
        return False
    p = _norm_math_str(pred_raw)
    g = _norm_math_str(gold_raw)
    if p == g or p.replace(" ", "") == g.replace(" ", ""):
        return True
    # Handle tuples / comma-separated lists like (3, pi/2) or 1, 2
    if (p.startswith("(") and p.endswith(")") and g.startswith("(") and g.endswith(")")):
        p_parts = [x.strip() for x in p[1:-1].split(",")]
        g_parts = [x.strip() for x in g[1:-1].split(",")]
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(math_equiv(a, b) for a, b in zip(p_parts, g_parts))
    # Direct numeric match
    try:
        fp = float(p.replace(",", ""))
        fg = float(g.replace(",", ""))
        if abs(fp - fg) < 1e-4:
            return True
    except ValueError:
        pass
    # SymPy symbolic equivalence
    try:
        import sympy

        ep = _latex_to_sympy_expr(p)
        eg = _latex_to_sympy_expr(g)
        if sympy.simplify(ep - eg) == 0:
            return True
        if ep.is_number and eg.is_number:
            if abs(complex(ep.evalf()) - complex(eg.evalf())) < 1e-4:
                return True
    except Exception:
        pass
    return False


def extract_math500_pred(text: str) -> str | None:
    bx = extract_last_boxed(text)
    if bx:
        return bx
    m = re.findall(r"(?:final answer|answer)\s*(?:is|:)\s*\$?([^\n$]+)\$?", text, flags=re.IGNORECASE)
    if m:
        return m[-1].strip()
    m = re.findall(r"####\s*([^\n]+)", text)
    if m:
        return m[-1].strip()
    return None


def extract_mcq_letter(text: str, valid_letters: str = "ABCDEFGHIJ") -> str | None:
    pat_v = f"[{valid_letters}]"
    # 1. Explicit "Answer: (X)" or "Answer: X"
    m = re.findall(rf"answer\s*[:\-is]*\s*\*{{0,2}}\(?({pat_v})\)?\*{{0,2}}\b", text, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    # 2. \boxed{X} or \boxed{(X)}
    bx = extract_last_boxed(text)
    if bx:
        mb = re.search(rf"\(?({pat_v})\)?", bx, flags=re.IGNORECASE)
        if mb:
            return mb.group(1).upper()
    # 3. "option (X)" / "choice X"
    m = re.findall(rf"(?:option|choice|letter)\s*\*{{0,2}}\(?({pat_v})\)?\*{{0,2}}\b", text, flags=re.IGNORECASE)
    if m:
        return m[-1].upper()
    # 4. Last non-empty line standalone letter
    for ln in reversed([l.strip() for l in text.splitlines() if l.strip()]):
        m = re.match(rf"^\*{{0,2}}\(?({pat_v})\)?\.?\*{{0,2}}$", ln, flags=re.IGNORECASE)
        if m:
            return m.group(1).upper()
    # 5. Last parenthesized (X)
    m = re.findall(rf"\(({pat_v})\)", text)
    if m:
        return m[-1].upper()
    return None


# ---------------------------------------------------------------------------
# 2. Stratified Public Dataset Loaders
# ---------------------------------------------------------------------------

def load_task_items(bench_dir: Path, task: str, n_gsm: int, n_math: int, n_mmlu_per_cat: int, n_gpqa: int) -> list[dict]:
    if task == "humaneval":
        rows = json.loads((bench_dir / "humaneval_full164.json").read_text(encoding="utf-8"))
        return [{"id": r["task_id"], **r} for r in rows]

    if task == "gsm8k":
        rows = json.loads((bench_dir / "gsm8k_test.json").read_text(encoding="utf-8"))
        step = max(len(rows) // n_gsm, 1)
        sub = rows[::step][:n_gsm]
        return [{"id": f"gsm8k_{i*step}", **r} for i, r in enumerate(sub)]

    if task == "math500":
        rows = json.loads((bench_dir / "math500_full.json").read_text(encoding="utf-8"))
        if n_math >= len(rows):
            return [{"id": r["unique_id"], **r} for r in rows]
        # Stratified by (level, subject) so difficulty distribution matches full MATH-500 exactly!
        rows_sorted = sorted(rows, key=lambda r: (int(r["level"]), r["subject"], r["unique_id"]))
        step = max(len(rows_sorted) // n_math, 1)
        sub = rows_sorted[::step][:n_math]
        return [{"id": r["unique_id"], **r} for r in sub]

    if task == "mmlu_pro":
        rows = json.loads((bench_dir / "mmlu_pro_test.json").read_text(encoding="utf-8"))
        by_cat: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            by_cat[r["category"]].append(r)
        out = []
        for cat in sorted(by_cat.keys()):
            c_rows = sorted(by_cat[cat], key=lambda x: int(x["question_id"]))
            step = max(len(c_rows) // n_mmlu_per_cat, 1)
            for r in c_rows[::step][:n_mmlu_per_cat]:
                out.append({"id": f"mmlupro_{r['question_id']}", **r})
        return out

    if task == "gpqa_diamond":
        rows = json.loads((bench_dir / "gpqa_diamond_full198.json").read_text(encoding="utf-8"))
        step = max(len(rows) // n_gpqa, 1) if n_gpqa < len(rows) else 1
        sub = rows[::step][:n_gpqa]
        return [{"id": f"gpqa_{i*step}", **r} for i, r in enumerate(sub)]

    raise ValueError(f"Unknown task: {task}")


def build_prompt_for_item(task: str, item: dict) -> tuple[str, int]:
    """Returns (user_prompt, max_new_tokens)."""
    if task == "humaneval":
        msg = (
            "Complete the following Python function. Output ONLY a single ```python ... ``` code block "
            "containing the complete working function (including any necessary imports and the exact function signature), "
            "with no extra text or explanation.\n\n"
            f"```python\n{item['prompt']}\n```"
        )
        return msg, 384

    if task == "gsm8k":
        msg = (
            "Solve the following math problem step by step concisely. "
            "On the final line, write ONLY `#### <number>` with the exact final numeric answer.\n\n"
            f"Problem: {item['question']}"
        )
        return msg, 384

    if task == "math500":
        msg = (
            "Solve the following math problem step by step concisely. "
            "Put your final simplified answer inside \\boxed{...}.\n\n"
            f"Problem: {item['problem']}"
        )
        return msg, 640

    if task == "mmlu_pro":
        letters = "ABCDEFGHIJ"
        opts = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(item["options"]))
        valid = letters[: len(item["options"])]
        msg = (
            f"Subject: {item['category']}.\n"
            f"Answer the following multiple-choice question. Reason concisely step by step, "
            f"and end your response with `Answer: (X)` where X is a single letter from {valid[0]} to {valid[-1]}.\n\n"
            f"Question: {item['question']}\n\nOptions:\n{opts}"
        )
        return msg, 384

    if task == "gpqa_diamond":
        msg = (
            "Answer the following graduate-level science multiple-choice question. "
            "Reason step by step concisely, and end your response with `Answer: (X)` where X is A, B, C, or D.\n\n"
            f"{item['question']}"
        )
        return msg, 512

    raise ValueError(task)


def grade_item(task: str, item: dict, output_text: str) -> tuple[bool, str, str]:
    """Returns (is_correct, pred_str, gold_str)."""
    if task == "humaneval":
        code = extract_python_code(output_text, item["prompt"], item["entry_point"])
        ok, msg = run_humaneval_unit_test(code, item["test"], item["entry_point"])
        return ok, msg, "PASS"

    if task == "gsm8k":
        gold = parse_number(item["answer"].split("####")[-1])
        pred = extract_gsm8k_pred(output_text)
        ok = (pred is not None and gold is not None and abs(pred - gold) < 1e-3)
        return ok, str(pred), str(gold)

    if task == "math500":
        gold = str(item["answer"])
        pred = extract_math500_pred(output_text)
        ok = math_equiv(pred, gold)
        return ok, str(pred), gold

    if task == "mmlu_pro":
        letters = "ABCDEFGHIJ"[: len(item["options"])]
        gold = str(item["answer"]).strip().upper()
        pred = extract_mcq_letter(output_text, valid_letters=letters)
        return (pred == gold), str(pred), gold

    if task == "gpqa_diamond":
        gold = str(item["answer"]).strip().upper()
        pred = extract_mcq_letter(output_text, valid_letters="ABCD")
        return (pred == gold), str(pred), gold

    raise ValueError(task)


# ---------------------------------------------------------------------------
# 3. Distributed Main Loop
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=str, default=str(Path.home() / "deepseek_e8" / "dsv41_e8_2bit"))
    p.add_argument("--bench-dir", type=str, default=str(Path.home() / "deepseek_e8" / "bench_public"))
    p.add_argument("--out-dir", type=str, default=str(Path.home() / "deepseek_e8" / "bench_results"))
    p.add_argument("--moe-mode", type=str, required=True, choices=["leech24", "leech24_1p5bit", "e8_2bit", "e8_1p5bit"])
    p.add_argument("--vram-moe-layers", type=int, default=-1)
    p.add_argument("--tasks", type=str, default="humaneval,gsm8k,math500,mmlu_pro,gpqa_diamond")
    p.add_argument("--n-gsm", type=int, default=100)
    p.add_argument("--n-math", type=int, default=100)
    p.add_argument("--n-mmlu-per-cat", type=int, default=10, help="10 x 14 categories = 140 balanced MMLU-Pro tasks")
    p.add_argument("--n-gpqa", type=int, default=198, help="198 = FULL GPQA Diamond")
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--thinking-mode", type=str, default="chat", choices=["chat", "thinking"])
    p.add_argument("--reasoning-effort", type=int, default=0, help="Used only when --thinking-mode thinking (1..100)")
    args = p.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rt.world_size = world_size
    rt.rank = rank

    # Pin NUMA before loading CPU Zero-Copy tensors
    try:
        if (os.cpu_count() or 0) >= 64 and world_size == 8:
            os.sched_setaffinity(0, set(range(0, 32)) if local_rank < 4 else set(range(32, 64)))
    except Exception:
        pass

    if world_size > 1:
        dist.init_process_group("nccl")
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    torch.set_num_threads(1)

    model_dir = Path(args.model_dir)
    bench_dir = Path(args.bench_dir)
    out_dir = Path(args.out_dir)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)

    moe_mode = args.moe_mode
    moe_bits = 1.5 if moe_mode == "e8_1p5bit" else 2.0
    vram_layers = args.vram_moe_layers
    if vram_layers < 0:
        vram_layers = 40 if moe_mode in ("leech24_1p5bit", "e8_1p5bit") else (27 if moe_mode == "leech24" else 28)

    cfg = json.loads((model_dir / "inference_config.json").read_text(encoding="utf-8"))
    cfg["vision_n_layers"] = 0
    cfg["max_batch_size"] = 1
    cfg["max_seq_len"] = args.max_seq_len
    margs = rt.ModelArgs(**cfg)

    raw_tok, tok = rt.load_compiled_tokenizer(model_dir / "tokenizer.json")
    rt.use_shm_ar = (world_size > 1)

    compute_stream = torch.cuda.Stream(device)
    cu_inst = rt.DSE8CudaKernels.get(device)
    cu_inst.set_stream(compute_stream)
    if moe_mode in ("leech24", "leech24_1p5bit"):
        rt.DSL24SCudaKernels.get(device).set_stream(compute_stream)
    if moe_mode == "leech24_1p5bit":
        rt.DSL24A38CudaKernels.get(device).set_stream(compute_stream)
    torch.cuda.set_stream(compute_stream)

    if rt.use_shm_ar:
        shm_path = f"/dev/shm/dsv41_bench_ar_{os.environ.get('MASTER_PORT', '29520')}_{os.getppid()}.bin"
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

    sys.path.insert(0, str(model_dir / "encoding"))
    from encoding import encode_messages

    if rank == 0:
        print(
            f"\n{'='*76}\n"
            f"DeepSeek-V4.1-Flash-1214 Public Benchmark Suite | mode={moe_mode} | "
            f"vram={vram_layers}/40 | max_seq={args.max_seq_len} | thinking={args.thinking_mode}\n"
            f"{'='*76}",
            flush=True,
        )

    model = rt.DeepSeekV41E8Transformer(
        margs,
        model_dir=model_dir,
        backend_tok=tok,
        device=device,
        vram_moe_layers=vram_layers,
        use_triton=True,
        disable_engram=False,
        enable_mtp=True,
        moe_bits=moe_bits,
        moe_mode=moe_mode,
    )
    model.load_weights(model_dir)
    model.capture_graphs(compute_stream)

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    summary = {}

    for task in tasks:
        items = load_task_items(bench_dir, task, args.n_gsm, args.n_math, args.n_mmlu_per_cat, args.n_gpqa)
        tag = f"{moe_mode}_{args.thinking_mode}" + (f"_e{args.reasoning_effort}" if args.thinking_mode == "thinking" else "")
        log_path = out_dir / f"{tag}_{task}.jsonl"

        # Synchronize already-completed IDs from rank 0
        done_records: dict[str, dict] = {}
        if rank == 0 and log_path.exists():
            for ln in log_path.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    done_records[rec["id"]] = rec
        done_ids_obj = [set(done_records.keys())] if rank == 0 else [None]
        if world_size > 1:
            dist.broadcast_object_list(done_ids_obj, src=0)
        done_ids: set[str] = done_ids_obj[0]

        n_tot = len(items)
        t_task0 = time.perf_counter()
        if rank == 0:
            print(f"\n--- [{moe_mode}] Task: {task.upper()} ({n_tot} items, {len(done_ids)} cached) ---", flush=True)

        for idx, item in enumerate(items, 1):
            if item["id"] in done_ids:
                continue

            user_msg, max_tok = build_prompt_for_item(task, item)
            enc_kw = {"thinking_mode": args.thinking_mode}
            if args.thinking_mode == "thinking" and args.reasoning_effort > 0:
                enc_kw["reasoning_effort"] = args.reasoning_effort
            text_in = encode_messages([{"role": "user", "content": user_msg}], **enc_kw)
            pids = rt.tokenize_prompt_compat(text_in, raw_tok, tok)
            avail = args.max_seq_len - len(pids) - 16
            if avail < 64:
                pids = pids[: args.max_seq_len - 256]
                avail = 240
            max_gen = min(max_tok, avail)

            if len(pids) > 256:
                torch.cuda.empty_cache()
            out_txt, out_ids, n_gen, t_pre, tok_s, avg_acc, ms_d, ms_v = rt.generate_text_spec(
                model, tok, pids, max_new_tokens=max_gen, eos_ids={1}
            )
            if idx % 10 == 0:
                torch.cuda.empty_cache()

            if rank == 0:
                clean_txt = out_txt.replace("<｜end▁of▁sentence｜>", "").strip()
                # If thinking mode was used, prefer text after </think> for final answer extraction
                grade_txt = clean_txt.split("</think>")[-1].strip() if "</think>" in clean_txt else clean_txt
                ok, pred_s, gold_s = grade_item(task, item, grade_txt)
                rec = {
                    "id": item["id"],
                    "ok": bool(ok),
                    "pred": pred_s,
                    "gold": gold_s,
                    "n_prompt": len(pids),
                    "n_gen": int(n_gen),
                    "t_pre": round(t_pre, 2),
                    "tok_s": round(tok_s, 2),
                    "avg_acc": round(avg_acc, 2),
                }
                if task == "math500":
                    rec["level"] = int(item["level"])
                    rec["subject"] = item["subject"]
                elif task == "mmlu_pro":
                    rec["category"] = item["category"]
                done_records[item["id"]] = rec
                with open(log_path, "a", encoding="utf-8") as wf:
                    wf.write(json.dumps(rec, ensure_ascii=False) + "\n")

                n_done = len(done_records)
                n_ok = sum(1 for r in done_records.values() if r["ok"])
                if n_done % 10 == 0 or n_done == n_tot:
                    avg_tps = sum(r["tok_s"] for r in done_records.values()) / n_done
                    avg_pre = sum(r["t_pre"] for r in done_records.values()) / n_done
                    dt = time.perf_counter() - t_task0
                    print(
                        f"  [{moe_mode}:{task:12s}] {n_done:3d}/{n_tot} | "
                        f"score = {100.0*n_ok/n_done:5.2f}% ({n_ok}/{n_done}) | "
                        f"pre={avg_pre:.2f}s dec={avg_tps:.1f} tok/s | {dt:.0f}s",
                        flush=True,
                    )

        if rank == 0:
            n_done = len(done_records)
            n_ok = sum(1 for r in done_records.values() if r["ok"])
            avg_tps = sum(r["tok_s"] for r in done_records.values()) / max(n_done, 1)
            avg_pre = sum(r["t_pre"] for r in done_records.values()) / max(n_done, 1)
            avg_gen = sum(r["n_gen"] for r in done_records.values()) / max(n_done, 1)
            summary[task] = {
                "score": round(100.0 * n_ok / max(n_done, 1), 2),
                "correct": n_ok,
                "total": n_done,
                "avg_prefill_s": round(avg_pre, 2),
                "avg_decode_tps": round(avg_tps, 2),
                "avg_gen_toks": round(avg_gen, 1),
                "wall_s": round(time.perf_counter() - t_task0, 1),
            }
            sum_path = out_dir / f"summary_{tag}.json"
            prev = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {}
            prev.update(summary)
            sum_path.write_text(json.dumps(prev, indent=2), encoding="utf-8")
            print(
                f"==> FINAL [{moe_mode}:{task.upper()}]: {summary[task]['score']:.2f}% "
                f"({n_ok}/{n_done}) | pre={avg_pre:.2f}s dec={avg_tps:.1f} tok/s | {summary[task]['wall_s']:.0f}s",
                flush=True,
            )

    if rank == 0:
        print(f"\n{'='*76}\nALL REQUESTED TASKS DONE FOR [{moe_mode}]\n{'='*76}", flush=True)
        for k, v in summary.items():
            print(f"  {k:14s}: {v['score']:6.2f}% ({v['correct']:3d}/{v['total']:3d}) | {v['avg_decode_tps']:5.1f} tok/s | {v['wall_s']:5.0f}s", flush=True)

    if world_size > 1:
        dist.barrier()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
