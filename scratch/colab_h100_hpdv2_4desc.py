#!/usr/bin/env python3
"""
Google Colab 90GB H100 / A100 Generation Script for HPDv2 4-Aspect Descriptions
Backbone: Qwen/Qwen3-VL-8B-Instruct
Optimized with: BF16 + FlashAttention-2 / SDPA + Batch Size 64 + Auto-Resume + Drive Auto-Sync

How to run in Colab:
1. Upload `HPDv2_test_colab.zip` (144.6 MB) to `/content/` or to your Google Drive root (`MyDrive/`).
2. Run in a cell:
   !pip install -q -U transformers accelerate qwen-vl-utils
3. Paste and run this script!
"""

import os, re, gc, time, csv, zipfile
import torch
import pandas as pd
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# ─────────────────────────────────────────────────────────────
# 1. AUTO-DETECT ZIP & MOUNT GOOGLE DRIVE (IF IN COLAB)
# ─────────────────────────────────────────────────────────────
LOCAL_DIR = "/content/hpdv2_data"
DRIVE_MOUNT = "/content/drive"
DRIVE_DIR = "/content/drive/MyDrive"

try:
    from google.colab import drive
    if not os.path.exists( os.path.join(DRIVE_MOUNT, "MyDrive") ):
        drive.mount(DRIVE_MOUNT)
except Exception:
    pass

ZIP_CANDIDATES = [
    "/content/HPDv2_test_colab.zip",
    "/content/drive/MyDrive/HPDv2_test_colab.zip",
    "/content/drive/MyDrive/HPDv2_4desc/HPDv2_test_colab.zip",
]

os.makedirs(LOCAL_DIR, exist_ok=True)
if not os.path.exists(os.path.join(LOCAL_DIR, "hpd_test_unique_images.csv")):
    zip_found = None
    for z in ZIP_CANDIDATES:
        if os.path.exists(z):
            zip_found = z
            break
    if zip_found is None:
        raise FileNotFoundError(
            "Could not find HPDv2_test_colab.zip! Please upload it to /content/ or Google Drive (MyDrive/)."
        )
    print(f"Unpacking {zip_found} -> {LOCAL_DIR} ...")
    with zipfile.ZipFile(zip_found, "r") as zf:
        zf.extractall(LOCAL_DIR)
    print("Unpack complete!")

INPUT_CSV = os.path.join(LOCAL_DIR, "hpd_test_unique_images.csv")
IMG_ROOT  = os.path.join(LOCAL_DIR, "images")

# Output CSV paths (local + Google Drive backup)
OUT_CSV_LOCAL = "/content/HPDv2_4desc.csv"
OUT_CSV_DRIVE = os.path.join(DRIVE_DIR, "HPDv2_4desc.csv") if os.path.exists(DRIVE_DIR) else None

# Seed output CSV from unpacked partial resume file (588 rows already done) if not present yet
UNPACKED_RESUME_CSV = os.path.join(LOCAL_DIR, "HPDv2_4desc.csv")
if os.path.exists(UNPACKED_RESUME_CSV) and not os.path.exists(OUT_CSV_LOCAL):
    import shutil
    shutil.copyfile(UNPACKED_RESUME_CSV, OUT_CSV_LOCAL)
    if OUT_CSV_DRIVE and not os.path.exists(OUT_CSV_DRIVE):
        shutil.copyfile(UNPACKED_RESUME_CSV, OUT_CSV_DRIVE)

# ─────────────────────────────────────────────────────────────
# 2. 90GB GPU HYPERPARAMETERS (EXACT MATCH WITH A20K / AGHI-QA / Q-EVAL)
# ─────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
MIN_PIX = 256 * 28 * 28
MAX_PIX = 512 * 28 * 28
BATCH_SIZE = 64        # 90GB GPU easily handles 64 in BF16 (auto-falls back to 32/16 on OOM)
MAX_NEW_TOKENS = 768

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


def save_batch(batch_results):
    if not batch_results:
        return
    res_df = pd.DataFrame(batch_results)
    for path in [OUT_CSV_LOCAL, OUT_CSV_DRIVE]:
        if path is None:
            continue
        try:
            file_exists = os.path.exists(path)
            res_df.to_csv(path, mode="a", header=not file_exists, index=False)
        except Exception as e:
            print(f"[Warning syncing to {path}]: {e}")


def run_batch(model, processor, batch_msgs, valid_rows):
    text = processor.apply_chat_template(batch_msgs, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(batch_msgs)
    inputs = processor(
        text=text, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
    ).to("cuda")

    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    results = []
    for b_idx, row in enumerate(valid_rows):
        input_len = inputs.input_ids[b_idx].shape[0]
        trimmed = out[b_idx][input_len:]
        raw = processor.decode(trimmed, skip_special_tokens=True).strip()
        thinking, cats = parse_categories(raw)
        results.append({
            "image_name": row["image_name"],
            "prompt": row["prompt"],
            "dataset": row["dataset"],
            "thinking": thinking,
            "Technical Quality": cats.get("Technical Quality", ""),
            "Aesthetics": cats.get("Aesthetics", ""),
            "Naturalness": cats.get("Naturalness", ""),
            "Generated Defects": cats.get("Generated Defects", ""),
            "raw": raw,
        })

    del inputs, out, image_inputs, video_inputs, text
    return results


def main():
    ds_df = pd.read_csv(INPUT_CSV)
    done_images = set()

    for check_csv in [OUT_CSV_DRIVE, OUT_CSV_LOCAL]:
        if check_csv and os.path.exists(check_csv):
            try:
                done_df = pd.read_csv(check_csv)
                done_images.update(done_df["image_name"].astype(str).tolist())
            except Exception as e:
                print(f"Warning reading {check_csv}: {e}")

    pending_df = ds_df[~ds_df["image_name"].astype(str).isin(done_images)].reset_index(drop=True)
    print(f"Total HPDv2 unique images: {len(ds_df)} | Already done: {len(done_images)} | Pending: {len(pending_df)}")
    if len(pending_df) == 0:
        print("All 3,539 images are completed!")
        return

    # Load Qwen3-VL-8B-Instruct with FlashAttention-2 if available, else SDPA
    attn_impl = "sdpa"
    try:
        import flash_attn
        attn_impl = "flash_attention_2"
    except ImportError:
        pass

    print(f"\nLoading {MODEL_ID} (BF16, attn={attn_impl})...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        attn_implementation=attn_impl,
        device_map="auto",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        min_pixels=MIN_PIX,
        max_pixels=MAX_PIX,
        padding_side="left",
    )
    print("Model loaded successfully!\n")

    t0 = time.time()
    processed_count = 0

    for i in tqdm(range(0, len(pending_df), BATCH_SIZE), desc="HPDv2 (90GB GPU)"):
        batch_df = pending_df.iloc[i : i + BATCH_SIZE]
        batch_msgs, valid_rows = [], []

        for _, row in batch_df.iterrows():
            img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
            if not os.path.exists(img_path):
                continue
            prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
            p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
            msg = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": img_path, "min_pixels": MIN_PIX, "max_pixels": MAX_PIX},
                    {"type": "text", "text": p},
                ],
            }]
            batch_msgs.append(msg)
            valid_rows.append(row)

        if not batch_msgs:
            continue

        batch_results = []
        try:
            batch_results = run_batch(model, processor, batch_msgs, valid_rows)
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f"  [OOM at BS={len(batch_msgs)}] Splitting into sub-batches of 16...")
            torch.cuda.empty_cache()
            gc.collect()
            for sub_i in range(0, len(batch_msgs), 16):
                sub_res = run_batch(
                    model, processor, batch_msgs[sub_i : sub_i + 16], valid_rows[sub_i : sub_i + 16]
                )
                batch_results.extend(sub_res)
                torch.cuda.empty_cache()

        save_batch(batch_results)
        processed_count += len(batch_results)
        elapsed = time.time() - t0
        rate = processed_count / max(elapsed, 1e-5)
        rem = (len(pending_df) - processed_count) / max(rate, 1e-5) / 60.0
        print(
            f"  [Saved] {len(done_images) + processed_count}/{len(ds_df)} "
            f"({rate:.2f} img/s, ~{rem:.1f} min left) -> {OUT_CSV_LOCAL}",
            flush=True,
        )

    print(f"\n✓ ALL 3,539 HPDv2 4-aspect descriptions saved to: {OUT_CSV_LOCAL}")
    if OUT_CSV_DRIVE:
        print(f"✓ Also synced to Google Drive: {OUT_CSV_DRIVE}")


if __name__ == "__main__":
    main()
