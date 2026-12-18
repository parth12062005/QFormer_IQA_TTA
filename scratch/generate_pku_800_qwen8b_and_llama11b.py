#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Two-Pass VLM Description Generation for PKU-AIGIQA-4K (800 Random Images, seed=42):
  - Pass 1: `Qwen/Qwen3-VL-8B-Instruct` for `gen_answer` -> `/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/pku_800_PT1_normalized.csv`
  - Pass 2: `meta-llama/Llama-3.2-11B-Vision-Instruct` with EXACT `UNIFIED_PROMPT` & `parse_categories`
    from `generate_evalmi_4desc_llama11b.py` -> `/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv`.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import re
import gc
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import (
    Qwen3VLForConditionalGeneration,
    MllamaForConditionalGeneration,
    AutoProcessor,
)
from qwen_vl_utils import process_vision_info

BASE_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/pku_800_base.csv"
IMG_ROOT = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/images"
OUT_PT1_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800/pku_800_PT1_normalized.csv"
OUT_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv"

MIN_PIX = 256 * 28 * 28
MAX_PIX = 512 * 28 * 28
QWEN_MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
LLAMA_MODEL_ID = "meta-llama/Llama-3.2-11B-Vision-Instruct"

OVERALL_PROMPT = (
    'This AI-generated image was created with the prompt: "{gen_prompt}"\n\n'
    "Write a concise 2 to 4 sentence paragraph evaluating the overall visual quality of this image "
    "and how well it depicts the prompt. Specifically note any visual distortions, anatomical or structural "
    "inaccuracies, blur, lighting or color issues, or strengths in clarity and composition. "
    "Output only the paragraph with no headings or bullet points."
)

UNIFIED_PROMPT = (
    'This AI-generated image was created with the prompt: "{gen_prompt}"\n\n'
    "You are an expert image quality assessor. You MUST follow this exact output format:\n\n"
    "STEP 1 - DETAILED INSPECTION:\n"
    "Describe exactly what you see in the image. Look at every region carefully. Note specific details about:\n"
    "- Sharpness, blur, noise, rendering artifacts in specific areas\n"
    "- Color palette, composition, lighting quality\n"
    "- Any signs of AI generation: plastic skin, unnatural lighting, floating objects, warped geometry\n"
    "- Specific defects: count fingers, check face symmetry, read any text, check object geometry\n\n"
    "STEP 2 - RECHECK:\n"
    "Go back and look at the image again. Did you miss anything? Are there subtle issues you overlooked?\n"
    "Be critical and honest. Do NOT say everything is perfect unless it truly is.\n\n"
    "STEP 3 - FINAL ANSWERS:\n"
    "Based on your analysis above, write exactly four lines:\n"
    "Technical Quality: <one specific sentence>\n"
    "Aesthetics: <one specific sentence>\n"
    "Naturalness: <one specific sentence>\n"
    "Generated Defects: <one specific sentence>\n\n"
    "Each sentence MUST reference specific visual evidence you observed. Do NOT be generic."
)


def parse_categories(raw_text):
    step1_match = re.search(r"STEP 1.*?(?=STEP 2|Technical Quality:)", raw_text, re.DOTALL | re.IGNORECASE)
    step2_match = re.search(r"STEP 2.*?(?=STEP 3|Technical Quality:)", raw_text, re.DOTALL | re.IGNORECASE)
    thinking = ""
    if step1_match:
        thinking += step1_match.group(0).strip()
    if step2_match:
        thinking += "\n\n" + step2_match.group(0).strip()

    categories = {}
    for cat in ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]:
        pattern = rf"{cat}:\s*(.+?)(?:\n|$)"
        match = re.search(pattern, raw_text)
        categories[cat] = match.group(1).strip() if match else ""
    return thinking, categories


def run_pass1_qwen(df):
    done_map = {}
    if os.path.exists(OUT_PT1_CSV):
        try:
            d = pd.read_csv(OUT_PT1_CSV)
            for _, r in d.iterrows():
                val = str(r.get("gen_answer", "")).strip()
                if val and val != "nan":
                    done_map[str(r["image_name"])] = val
        except Exception as e:
            print(f"Warning reading {OUT_PT1_CSV}: {e}", flush=True)

    pending = df[~df["image_name"].astype(str).isin(done_map)].reset_index(drop=True)
    print(f"[PKU Pass 1 Qwen3-VL-8B] Done: {len(done_map)}, Pending: {len(pending)}", flush=True)
    if len(pending) == 0:
        return

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        QWEN_MODEL_ID, torch_dtype=torch.float16, device_map="auto"
    ).eval()
    processor = AutoProcessor.from_pretrained(
        QWEN_MODEL_ID, min_pixels=MIN_PIX, max_pixels=MAX_PIX, padding_side="left"
    )

    bs = 12
    for i in tqdm(range(0, len(pending), bs), desc="PKU Qwen3-VL-8B Overall"):
        batch_df = pending.iloc[i : i + bs]
        batch_msgs, valid_rows = [], []
        for _, row in batch_df.iterrows():
            img_name = str(row["image_name"])
            img_path = os.path.join(IMG_ROOT, img_name)
            if not os.path.exists(img_path):
                continue
            p = OVERALL_PROMPT.format(gen_prompt=str(row["prompt"]))
            batch_msgs.append([{
                "role": "user",
                "content": [
                    {"type": "image", "image": f"file://{img_path}", "min_pixels": MIN_PIX, "max_pixels": MAX_PIX},
                    {"type": "text", "text": p},
                ],
            }])
            valid_rows.append(row)

        if not batch_msgs:
            continue

        try:
            texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_msgs]
            image_inputs, video_inputs = process_vision_info(batch_msgs)
            inputs = processor(text=texts, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=180, do_sample=False)
            for b_idx, r in enumerate(valid_rows):
                in_len = inputs.input_ids[b_idx].shape[0]
                gen_txt = processor.decode(out[b_idx][in_len:], skip_special_tokens=True).strip()
                done_map[str(r["image_name"])] = " ".join(gen_txt.split())
            del inputs, out
        except Exception:
            torch.cuda.empty_cache()
            gc.collect()
            for m, r in zip(batch_msgs, valid_rows):
                t1 = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                im1, vid1 = process_vision_info([m])
                inp1 = processor(text=[t1], images=im1, videos=vid1, padding=True, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    o1 = model.generate(**inp1, max_new_tokens=180, do_sample=False)
                in_len = inp1.input_ids[0].shape[0]
                gen_txt = processor.decode(o1[0][in_len:], skip_special_tokens=True).strip()
                done_map[str(r["image_name"])] = " ".join(gen_txt.split())
                del inp1, o1

        if (i // bs + 1) % 5 == 0 or (i + bs) >= len(pending):
            out_df = df.copy()
            out_df["gen_answer"] = out_df["image_name"].astype(str).map(lambda x: done_map.get(x, ""))
            out_df.to_csv(OUT_PT1_CSV, index=False)

    out_df = df.copy()
    out_df["gen_answer"] = out_df["image_name"].astype(str).map(lambda x: done_map.get(x, ""))
    out_df.to_csv(OUT_PT1_CSV, index=False)
    del model, processor
    torch.cuda.empty_cache()
    gc.collect()
    print(f"✓ Saved PKU Pass 1 descriptions to {OUT_PT1_CSV}", flush=True)


def run_pass2_llama(df):
    done_images = set()
    if os.path.exists(OUT_4DESC_CSV):
        try:
            done_df = pd.read_csv(OUT_4DESC_CSV, on_bad_lines="skip")
            done_images = set(done_df["image_name"].astype(str).tolist())
        except Exception as e:
            print(f"Warning reading {OUT_4DESC_CSV}: {e}", flush=True)

    pending = df[~df["image_name"].astype(str).isin(done_images)].reset_index(drop=True)
    print(f"[PKU Pass 2 Llama-3.2-11B] Done: {len(done_images)}, Pending: {len(pending)}", flush=True)
    if len(pending) == 0:
        return

    model = MllamaForConditionalGeneration.from_pretrained(
        LLAMA_MODEL_ID, torch_dtype=torch.float16, device_map="auto", attn_implementation="sdpa"
    ).eval()
    processor = AutoProcessor.from_pretrained(LLAMA_MODEL_ID)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    bs = 8
    all_results = []
    for i in tqdm(range(0, len(pending), bs), desc="PKU Llama-11B 4-Desc"):
        batch_df = pending.iloc[i : i + bs]
        images_batch, texts_batch, valid_rows = [], [], []
        for _, row in batch_df.iterrows():
            img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
            if not os.path.exists(img_path):
                continue
            image = Image.open(img_path).convert("RGB")
            p = UNIFIED_PROMPT.format(gen_prompt=str(row["prompt"]))
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            images_batch.append([image])
            texts_batch.append(text)
            valid_rows.append(row)

        if not valid_rows:
            continue

        try:
            inputs = processor(images=images_batch, text=texts_batch, padding=True, return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            for b_idx, row in enumerate(valid_rows):
                in_len = inputs.input_ids[b_idx].shape[0]
                raw = processor.decode(outputs[b_idx][in_len:], skip_special_tokens=True).strip()
                thinking, cats = parse_categories(raw)
                all_results.append({
                    "image_name": str(row["image_name"]),
                    "prompt": str(row["prompt"]),
                    "dataset": "PKU-AIGIQA-4K-800",
                    "thinking": thinking,
                    "Technical Quality": cats.get("Technical Quality", ""),
                    "Aesthetics": cats.get("Aesthetics", ""),
                    "Naturalness": cats.get("Naturalness", ""),
                    "Generated Defects": cats.get("Generated Defects", ""),
                    "raw": raw,
                })
            del inputs, outputs
        except Exception as e:
            print(f"\n  [Fallback BS=1 at idx {i}]: {str(e)[:80]}", flush=True)
            torch.cuda.empty_cache()
            gc.collect()
            for b_idx in range(len(texts_batch)):
                try:
                    inp1 = processor(images=images_batch[b_idx], text=texts_batch[b_idx], return_tensors="pt").to("cuda")
                    with torch.no_grad():
                        out1 = model.generate(**inp1, max_new_tokens=1024, do_sample=False)
                    in_len = inp1.input_ids[0].shape[0]
                    raw = processor.decode(out1[0][in_len:], skip_special_tokens=True).strip()
                    thinking, cats = parse_categories(raw)
                    row = valid_rows[b_idx]
                    all_results.append({
                        "image_name": str(row["image_name"]),
                        "prompt": str(row["prompt"]),
                        "dataset": "PKU-AIGIQA-4K-800",
                        "thinking": thinking,
                        "Technical Quality": cats.get("Technical Quality", ""),
                        "Aesthetics": cats.get("Aesthetics", ""),
                        "Naturalness": cats.get("Naturalness", ""),
                        "Generated Defects": cats.get("Generated Defects", ""),
                        "raw": raw,
                    })
                    del inp1, out1
                except Exception as ie:
                    print(f"  [Single failed]: {str(ie)[:80]}", flush=True)

        if len(all_results) >= 24 or (i + bs) >= len(pending):
            new_df = pd.DataFrame(all_results)
            write_header = not os.path.exists(OUT_4DESC_CSV)
            new_df.to_csv(OUT_4DESC_CSV, mode="a", header=write_header, index=False)
            all_results = []

    if all_results:
        new_df = pd.DataFrame(all_results)
        write_header = not os.path.exists(OUT_4DESC_CSV)
        new_df.to_csv(OUT_4DESC_CSV, mode="a", header=write_header, index=False)

    del model, processor
    torch.cuda.empty_cache()
    gc.collect()
    print(f"✓ Saved PKU Pass 2 4-aspect descriptions to {OUT_4DESC_CSV}", flush=True)


def main():
    df = pd.read_csv(BASE_CSV)
    run_pass1_qwen(df)
    run_pass2_llama(df)


if __name__ == "__main__":
    main()
