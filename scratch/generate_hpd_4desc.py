#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Generate 4-category descriptions (Technical Quality, Aesthetics, Naturalness, Generated Defects)
for HPDv2 test images (3,539 unique images across 400 prompts / 7,725 pairs) using Qwen3-VL-8B-Instruct.

Images are processed in Prompt-Group order so that every completed batch finishes full prompt groups
for immediate pairwise TTA evaluation while the full 3,539-image extraction continues.

Output: /home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/HPDv2_4desc.csv
"""

import os, re, gc, time
import torch
import pandas as pd
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

HPD_CSV  = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"
IMG_ROOT = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images"
OUT_DIR  = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc"
OUT_CSV  = os.path.join(OUT_DIR, "HPDv2_4desc.csv")
os.makedirs(OUT_DIR, exist_ok=True)

MIN_PIX = 256 * 28 * 28
MAX_PIX = 512 * 28 * 28
BATCH_SIZE = 12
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
    """Extract the 4 category sentences from the VLM output."""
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


def build_hpd_unique_df():
    df = pd.read_csv(HPD_CSV)
    rows = []
    seen = set()
    for _, r in df.iterrows():
        prompt_str = str(r["Prompt"]) if pd.notna(r["Prompt"]) else ""
        for col in ["Image1", "Image2"]:
            img = str(r[col])
            if img not in seen:
                seen.add(img)
                rows.append({
                    "image_name": img,
                    "prompt": prompt_str,
                    "dataset": "HPDv2",
                })
    return pd.DataFrame(rows)


def main():
    ds_df = build_hpd_unique_df()
    print(f"HPDv2 unique test images (in prompt-group order): {len(ds_df)}")

    done_images = set()
    if os.path.exists(OUT_CSV):
        try:
            done_df = pd.read_csv(OUT_CSV)
            done_images = set(done_df["image_name"].astype(str).tolist())
        except Exception as e:
            print(f"Warning: could not read existing {OUT_CSV}: {e}")

    pending_df = ds_df[~ds_df["image_name"].isin(done_images)].reset_index(drop=True)
    if len(pending_df) == 0:
        print(f"All {len(ds_df)} images already completed in {OUT_CSV}.")
        return

    print(f"Total: {len(ds_df)}, Already done: {len(done_images)}, Pending: {len(pending_df)}")

    print("\nLoading Qwen3-VL-8B-Instruct (FP16)...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct",
        min_pixels=MIN_PIX,
        max_pixels=MAX_PIX,
        padding_side="left",
    )
    print("Model loaded.\n")

    t0 = time.time()
    processed_count = 0

    for i in tqdm(range(0, len(pending_df), BATCH_SIZE), desc="HPDv2"):
        batch_df = pending_df.iloc[i : i + BATCH_SIZE]

        batch_msgs = []
        valid_rows = []

        for _, row in batch_df.iterrows():
            img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
            if not os.path.exists(img_path):
                continue

            prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
            p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
            msg = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img_path, "min_pixels": MIN_PIX, "max_pixels": MAX_PIX},
                        {"type": "text", "text": p},
                    ],
                }
            ]
            batch_msgs.append(msg)
            valid_rows.append(row)

        if len(batch_msgs) == 0:
            continue

        batch_results = []
        try:
            text = processor.apply_chat_template(batch_msgs, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(batch_msgs)
            inputs = processor(
                text=text, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
            ).to("cuda")

            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

            for b_idx, row in enumerate(valid_rows):
                input_len = inputs.input_ids[b_idx].shape[0]
                trimmed = out[b_idx][input_len:]
                raw = processor.decode(trimmed, skip_special_tokens=True).strip()
                thinking, cats = parse_categories(raw)

                batch_results.append({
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
            torch.cuda.empty_cache()

        except torch.cuda.OutOfMemoryError:
            print(f"  [OOM] Falling back to smaller sub-batches of 4 for index {i}")
            torch.cuda.empty_cache()
            gc.collect()
            for sub_i in range(0, len(batch_msgs), 4):
                sub_msgs = batch_msgs[sub_i : sub_i + 4]
                sub_rows = valid_rows[sub_i : sub_i + 4]
                try:
                    text = processor.apply_chat_template(sub_msgs, tokenize=False, add_generation_prompt=True)
                    image_inputs, video_inputs = process_vision_info(sub_msgs)
                    inputs = processor(
                        text=text, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt"
                    ).to("cuda")
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                    for b_idx, row in enumerate(sub_rows):
                        input_len = inputs.input_ids[b_idx].shape[0]
                        trimmed = out[b_idx][input_len:]
                        raw = processor.decode(trimmed, skip_special_tokens=True).strip()
                        thinking, cats = parse_categories(raw)
                        batch_results.append({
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
                    torch.cuda.empty_cache()
                except Exception as e:
                    print(f"  [ERROR] Sub-batch failed at {i}+{sub_i}: {e}")

        if batch_results:
            res_df = pd.DataFrame(batch_results)
            if os.path.exists(OUT_CSV):
                res_df.to_csv(OUT_CSV, mode="a", header=False, index=False)
            else:
                res_df.to_csv(OUT_CSV, index=False)
            processed_count += len(batch_results)
            if processed_count % 60 < BATCH_SIZE:
                elapsed = time.time() - t0
                rate = processed_count / max(elapsed, 1e-5)
                rem = (len(pending_df) - processed_count) / max(rate, 1e-5) / 60.0
                print(
                    f"  [Saved] {len(done_images) + processed_count}/{len(ds_df)} images "
                    f"({rate:.2f} img/s, ~{rem:.1f} min remaining)",
                    flush=True,
                )

    print(f"\n✓ HPDv2_4desc.csv complete! Saved to {OUT_CSV}")


if __name__ == "__main__":
    main()
