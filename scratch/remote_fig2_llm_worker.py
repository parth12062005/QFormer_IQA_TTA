#!/usr/bin/env python3
"""
High-Throughput Figure-2 Localized Quality Description Synthesizer (ACM MM '26 Section 3.1.1 / Figure 2).
Synthesizes compact, prompt-grounded localized quality descriptions from (Prompt + Coarse Localized Annotations)
across SynArtifact (1,310 rows) and HADM (37,554 rows) using Qwen2.5-14B-Instruct (or 7B fallback on <45GB GPUs).
"""

import os
import re
import csv
import sys
import time
import argparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

SYSTEM_PROMPT_DISTORTED = (
    "You are an expert AI-generated image quality annotator constructing localized quality descriptions. "
    "Given the generation prompt and observed localized visual cues, write a short, compact 1-2 sentence reasoning "
    "description (20-45 words) that summarizes the exact localized visual quality issues and how they affect the "
    "depiction of the prompted scene. "
    "Rules: (1) Mention ONLY the distortions explicitly listed in the visual cues—never invent extra defects. "
    "(2) Do NOT mention bounding-box pixel numbers; use natural spatial or anatomical phrasing. "
    "(3) Output a single plain paragraph with no bullet points, labels, or introductory filler."
)

SYSTEM_PROMPT_CLEAN = (
    "You are an expert AI-generated image quality annotator. "
    "Given the generation prompt and visual cues indicating no localized anatomical or structural distortions, "
    "write a short, compact 1-2 sentence quality description (18-38 words) noting that the prompted subject and "
    "anatomical/structural details are coherently and accurately rendered without noticeable AI distortions. "
    "Output a single plain paragraph with no bullet points, labels, or introductory filler."
)


def build_fig2_user_prompt(prompt: str, coarse_annotations: str, has_artifact: bool) -> str:
    if has_artifact:
        return (
            f'An image was generated using a text prompt: "{prompt}".\n'
            f"The following visual cues were observed:\n{coarse_annotations}\n"
            f"Write a short and compact reasoning description that summarises the visual quality issues."
        )
    return (
        f'An image was generated using a text prompt: "{prompt}".\n'
        f"The following visual cues were observed:\n{coarse_annotations}\n"
        f"Write a short and compact quality description summarizing the visual fidelity and prompt alignment."
    )


def clean_generated_desc(text: str) -> str:
    t = str(text or "").strip()
    t = re.sub(r"^(Quality Description|Description|Summary)\s*:\s*", "", t, flags=re.IGNORECASE)
    t = t.strip().strip('"').strip("'").strip()
    t = re.sub(r"\s+", " ", t)
    # Remove accidental bbox coordinate numbers if any leaked
    t = re.sub(r"\s*\(?\bbbox\b[^)]*\)?", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[-1] not in ".!?":
        # Trim to last complete sentence if truncated, else add period
        last_p = max(t.rfind("."), t.rfind("!"), t.rfind("?"))
        if last_p >= 25:
            t = t[: last_p + 1]
        else:
            t = t + "."
    return t


def is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return ("out of memory" in msg) or ("cuda driver error: invalid argument" in msg) or ("cublas_status_alloc_failed" in msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csvs", nargs="+", required=True)
    ap.add_argument("--out_csvs", nargs="+", required=True)
    ap.add_argument("--batch_size", type=int, default=384)
    ap.add_argument("--max_new_tokens", type=int, default=88)
    args = ap.parse_args()

    assert len(args.in_csvs) == len(args.out_csvs)

    total_vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    model_id = "Qwen/Qwen2.5-14B-Instruct" if total_vram_gb >= 45.0 else "Qwen/Qwen2.5-7B-Instruct"
    init_bs = args.batch_size if total_vram_gb >= 70.0 else (192 if total_vram_gb >= 35.0 else 96)
    print(f"[SynthWorker] GPU={torch.cuda.get_device_name(0)} ({total_vram_gb:.1f} GiB) | Model={model_id} | init_bs={init_bs}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    attn_impl = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation=attn_impl,
    )
    model.eval()
    alloc_gb = torch.cuda.memory_allocated() / (1024**3)
    print(f"[SynthWorker] Loaded {model_id} in bf16 (weights={alloc_gb:.2f} GiB).", flush=True)

    for in_csv, out_csv in zip(args.in_csvs, args.out_csvs):
        with open(in_csv, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        done_map = {}
        if os.path.exists(out_csv):
            with open(out_csv, "r", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    desc = str(r.get("fig2_description", "")).strip()
                    if len(desc) >= 20:
                        done_map[r["image_id"]] = desc
            print(f"[SynthWorker] Resuming {os.path.basename(out_csv)}: {len(done_map)}/{len(rows)} already done.", flush=True)

        todo_indices = [i for i, r in enumerate(rows) if r["image_id"] not in done_map]
        if not todo_indices:
            print(f"[SynthWorker] {out_csv} already 100% complete ({len(rows)} rows).", flush=True)
            continue

        # Pre-render ChatML prompts and sort by character length to minimize left-padding waste
        rendered = []
        for idx in todo_indices:
            r = rows[idx]
            has_art = str(r["has_artifact"]).lower() == "true"
            sys_p = SYSTEM_PROMPT_DISTORTED if has_art else SYSTEM_PROMPT_CLEAN
            usr_p = build_fig2_user_prompt(r["prompt"], r["coarse_annotations"], has_art)
            msgs = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
            chat_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            rendered.append((len(chat_txt), idx, chat_txt))

        rendered.sort(key=lambda x: x[0])

        cur_bs = init_bs
        ptr = 0
        pbar = tqdm(total=len(rendered), desc=f"Synth {os.path.basename(out_csv)}", ascii=True, mininterval=2.0)
        last_ckpt_t = time.time()

        def flush_checkpoint():
            os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
            tmp_p = out_csv + ".tmp"
            out_fields = list(rows[0].keys()) + ["fig2_description"]
            with open(tmp_p, "w", newline="", encoding="utf-8") as fout:
                w = csv.DictWriter(fout, fieldnames=out_fields)
                w.writeheader()
                for r in rows:
                    iid = r["image_id"]
                    if iid in done_map:
                        r_out = dict(r)
                        r_out["fig2_description"] = done_map[iid]
                        w.writerow(r_out)
            os.replace(tmp_p, out_csv)

        while ptr < len(rendered):
            chunk = rendered[ptr : ptr + cur_bs]
            batch_texts = [x[2] for x in chunk]
            try:
                enc = tokenizer(batch_texts, return_tensors="pt", padding=True, truncation=True, max_length=768).to("cuda:0")
                in_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                new_tokens = gen_ids[:, in_len:]
                decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
                del enc, gen_ids, new_tokens

                for (_, orig_idx, _), raw_txt in zip(chunk, decoded):
                    cln = clean_generated_desc(raw_txt)
                    if len(cln) < 15:
                        cln = "The image exhibits localized visual quality issues affecting the depicted subject."
                    done_map[rows[orig_idx]["image_id"]] = cln

                ptr += len(chunk)
                pbar.set_postfix_str(f"bs={len(chunk)}, vram={peak_gb:.1f}/{total_vram_gb:.0f}G")
                pbar.update(len(chunk))

                # Step up batch size gently if plenty of VRAM headroom remains
                if peak_gb < 0.78 * total_vram_gb and cur_bs < 640 and len(chunk) == cur_bs:
                    cur_bs = min(640, int(cur_bs * 1.25))

                if time.time() - last_ckpt_t >= 45.0:
                    flush_checkpoint()
                    last_ckpt_t = time.time()

            except BaseException as e:
                if is_cuda_oom(e) and cur_bs > 8:
                    del e
                    torch.cuda.empty_cache()
                    cur_bs = max(8, cur_bs // 2)
                    print(f"\n[SynthWorker] OOM -> halved batch_size to {cur_bs}", flush=True)
                    continue
                raise

        pbar.close()
        flush_checkpoint()
        print(f"[SynthWorker] COMPLETED {out_csv}: {len(done_map)}/{len(rows)} rows saved!", flush=True)


if __name__ == "__main__":
    main()
