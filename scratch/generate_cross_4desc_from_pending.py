#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Generate 4-category descriptions (Technical Quality, Aesthetics, Naturalness, Generated Defects)
for cross-dataset test images using Qwen3-VL-8B-Instruct.

Uses pending_cross.csv as input (columns: image_name, prompt, path, dataset).
Images are resolved via remote_mirror.
Output: one CSV per dataset in OUT_DIR.

Run with: /home/ovais/miniconda/envs/qwen_vl/bin/python <this_script>
"""

import os, json, re, torch, gc
import pandas as pd
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

REMOTE_MIRROR = os.path.expanduser("~/QFormer_IQA_TTA/remote_mirror")
PENDING_CSV   = os.path.expanduser("~/QFormer_IQA_TTA/pending_cross.csv")
OUT_DIR       = os.path.expanduser("~/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc")
os.makedirs(OUT_DIR, exist_ok=True)

MIN_PIX = 256 * 28 * 28
MAX_PIX = 512 * 28 * 28
BATCH_SIZE = 8  # Use batch size 8 as requested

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
    # Extract thinking (steps 1 & 2)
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


def main():
    # Load pending CSV
    print("Loading pending_cross.csv...")
    df = pd.read_csv(PENDING_CSV)
    datasets = df["dataset"].unique().tolist()
    print(f"Datasets found: {datasets}")
    print(f"Total images: {len(df)}")

    # Load model
    print("\nLoading Qwen3-VL-8B-Instruct (FP16)...")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct",
        torch_dtype=torch.float16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(
        "Qwen/Qwen3-VL-8B-Instruct",
        min_pixels=MIN_PIX,
        max_pixels=MAX_PIX,
        padding_side="left"
    )
    print("Model loaded.\n")

    # Process each dataset separately
    for ds_name in datasets:
        print(f"\n{'='*60}")
        print(f"  Processing dataset: {ds_name}")
        print(f"{'='*60}")

        ds_df = df[df["dataset"] == ds_name].reset_index(drop=True)
        out_csv = os.path.join(OUT_DIR, f"{ds_name}_4desc.csv")

        # Check for already completed images (resume support)
        done_images = set()
        if os.path.exists(out_csv):
            try:
                done_df = pd.read_csv(out_csv)
                done_images = set(done_df["image_name"].tolist())
            except Exception as e:
                print(f"  Warning: could not read existing {out_csv}: {e}")

        pending_df = ds_df[~ds_df["image_name"].isin(done_images)].reset_index(drop=True)
        if len(pending_df) == 0:
            print(f"  All {len(ds_df)} images already completed. Skipping.")
            continue

        print(f"  Total: {len(ds_df)}, Already done: {len(done_images)}, Pending: {len(pending_df)}")

        all_results = []
        for i in tqdm(range(0, len(pending_df), BATCH_SIZE), desc=ds_name):
            batch_df = pending_df.iloc[i:i+BATCH_SIZE]

            batch_msgs = []
            valid_rows = []

            for _, row in batch_df.iterrows():
                # Resolve image path via remote_mirror
                remote_img_path = os.path.join(REMOTE_MIRROR, row["path"].lstrip("/"))

                if not os.path.exists(remote_img_path):
                    continue

                prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
                p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
                msg = [{"role": "user", "content": [
                    {"type": "image", "image": remote_img_path, "min_pixels": MIN_PIX, "max_pixels": MAX_PIX},
                    {"type": "text", "text": p}
                ]}]
                batch_msgs.append(msg)
                valid_rows.append(row)

            if len(batch_msgs) == 0:
                continue

            try:
                text = processor.apply_chat_template(batch_msgs, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(batch_msgs)

                inputs = processor(text=text, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")

                with torch.no_grad():
                    out = model.generate(**inputs, max_new_tokens=1200, do_sample=False)

                for b_idx, row in enumerate(valid_rows):
                    input_len = inputs.input_ids[b_idx].shape[0]
                    trimmed = out[b_idx][input_len:]
                    raw = processor.decode(trimmed, skip_special_tokens=True).strip()

                    thinking, cats = parse_categories(raw)

                    result = {
                        "image_name": row["image_name"],
                        "prompt": row["prompt"],
                        "dataset": row["dataset"],
                        "thinking": thinking,
                        "Technical Quality": cats.get("Technical Quality", ""),
                        "Aesthetics": cats.get("Aesthetics", ""),
                        "Naturalness": cats.get("Naturalness", ""),
                        "Generated Defects": cats.get("Generated Defects", ""),
                        "raw": raw,
                    }
                    all_results.append(result)

                del inputs, out, image_inputs, video_inputs, text
                torch.cuda.empty_cache()

            except torch.cuda.OutOfMemoryError:
                print(f"  [OOM] Falling back to batch size 1 for index {i}")
                torch.cuda.empty_cache()
                gc.collect()
                # Fallback to process one by one
                for b_idx in range(len(batch_msgs)):
                    try:
                        text = processor.apply_chat_template([batch_msgs[b_idx]], tokenize=False, add_generation_prompt=True)
                        image_inputs, video_inputs = process_vision_info([batch_msgs[b_idx]])
                        inputs = processor(text=text, images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")
                        with torch.no_grad():
                            out = model.generate(**inputs, max_new_tokens=1200, do_sample=False)
                        
                        input_len = inputs.input_ids[0].shape[0]
                        trimmed = out[0][input_len:]
                        raw = processor.decode(trimmed, skip_special_tokens=True).strip()
                        thinking, cats = parse_categories(raw)
                        
                        row = valid_rows[b_idx]
                        result = {
                            "image_name": row["image_name"],
                            "prompt": row["prompt"],
                            "dataset": row["dataset"],
                            "thinking": thinking,
                            "Technical Quality": cats.get("Technical Quality", ""),
                            "Aesthetics": cats.get("Aesthetics", ""),
                            "Naturalness": cats.get("Naturalness", ""),
                            "Generated Defects": cats.get("Generated Defects", ""),
                            "raw": raw,
                        }
                        all_results.append(result)
                        del inputs, out, image_inputs, video_inputs, text
                        torch.cuda.empty_cache()
                    except Exception as e:
                        print(f"  [ERROR] {str(e)[:100]}. Skipping single image fallback at index {i} offset {b_idx}")
                        continue
                continue
            except Exception as e:
                print(f"  [ERROR] {str(e)[:100]}. Skipping batch at index {i}")
                continue

            # Flush to disk every 50 images
            if len(all_results) >= 50:
                res_df = pd.DataFrame(all_results)
                if os.path.exists(out_csv):
                    res_df.to_csv(out_csv, mode='a', header=False, index=False)
                else:
                    res_df.to_csv(out_csv, index=False)
                print(f"  Flushed {len(all_results)} results to {out_csv}")
                all_results = []

        # Final flush
        if all_results:
            res_df = pd.DataFrame(all_results)
            if os.path.exists(out_csv):
                res_df.to_csv(out_csv, mode='a', header=False, index=False)
            else:
                res_df.to_csv(out_csv, index=False)
            print(f"  Flushed final {len(all_results)} results to {out_csv}")

        # Report
        if os.path.exists(out_csv):
            final_df = pd.read_csv(out_csv)
            print(f"  ✓ {ds_name} complete: {len(final_df)} total rows saved.")

    print("\n" + "="*60)
    print("  All datasets processed!")
    print(f"  Output directory: {OUT_DIR}")
    print("="*60)


if __name__ == "__main__":
    main()
