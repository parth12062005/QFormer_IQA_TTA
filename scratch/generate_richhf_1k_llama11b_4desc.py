#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Pass 2: Generate 4-category descriptions for RichHF-1K using `meta-llama/Llama-3.2-11B-Vision-Instruct`
with the EXACT `UNIFIED_PROMPT` and `parse_categories` from `generate_evalmi_4desc_llama11b.py`.
"""

import os, json, re, torch, gc
import pandas as pd
from PIL import Image
from transformers import MllamaForConditionalGeneration, AutoProcessor
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

CSV_PATH = "/home/ovais/QFormer_IQA_TTA/dataset/richhf_1k/richhf_1k_base.csv"
IMG_ROOT = "/home/ovais/QFormer_IQA_TTA/dataset/richhf_1k/images"
OUT_DIR  = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc"
OUT_CSV  = os.path.join(OUT_DIR, "RichHF_1k_4desc.csv")

os.makedirs(OUT_DIR, exist_ok=True)

BATCH_SIZE = 8
MODEL_ID = "meta-llama/Llama-3.2-11B-Vision-Instruct"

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


def main():
    print(f"Loading CSV: {CSV_PATH}", flush=True)
    df = pd.read_csv(CSV_PATH)
    if "prompt" not in df.columns:
        df["prompt"] = ""
    print(f"Total images in CSV: {len(df)}", flush=True)

    done_images = set()
    if os.path.exists(OUT_CSV):
        try:
            done_df = pd.read_csv(OUT_CSV, on_bad_lines="skip")
            done_images = set(done_df["image_name"].astype(str).tolist())
        except Exception as e:
            print(f"Warning: could not read existing {OUT_CSV}: {e}", flush=True)

    pending_df = df[~df["image_name"].astype(str).isin(done_images)].reset_index(drop=True)
    if len(pending_df) == 0:
        print(f"All images already completed! Output at {OUT_CSV}", flush=True)
        return

    print(f"Already done: {len(done_images)}, Pending: {len(pending_df)}", flush=True)

    print(f"\nLoading {MODEL_ID} in FP16...", flush=True)
    model = MllamaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
        attn_implementation="sdpa",
    )
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"
    model.eval()
    print("Model loaded.\n", flush=True)

    all_results = []
    for i in tqdm(range(0, len(pending_df), BATCH_SIZE), desc="Llama-11B RichHF-1K"):
        batch_df = pending_df.iloc[i : i + BATCH_SIZE]

        images_batch = []
        texts_batch = []
        valid_rows = []

        for _, row in batch_df.iterrows():
            img_path = os.path.join(IMG_ROOT, str(row["image_name"]))
            if not os.path.exists(img_path):
                continue
            try:
                image = Image.open(img_path).convert("RGB")
            except Exception as e:
                print(f"Error loading image {img_path}: {e}", flush=True)
                continue

            prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else "No prompt available."
            p = UNIFIED_PROMPT.format(gen_prompt=prompt_txt)
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            images_batch.append([image])
            texts_batch.append(text)
            valid_rows.append(row)

        if not valid_rows:
            continue

        try:
            inputs = processor(
                images=images_batch,
                text=texts_batch,
                padding=True,
                return_tensors="pt",
            ).to("cuda")

            with torch.no_grad():
                outputs = model.generate(**inputs, max_new_tokens=1024, do_sample=False)

            for b_idx, row in enumerate(valid_rows):
                in_len = inputs.input_ids[b_idx].shape[0]
                raw = processor.decode(outputs[b_idx][in_len:], skip_special_tokens=True).strip()
                thinking, cats = parse_categories(raw)
                all_results.append({
                    "image_name": str(row["image_name"]),
                    "prompt": str(row["prompt"]),
                    "dataset": "RichHF-1K",
                    "thinking": thinking,
                    "Technical Quality": cats.get("Technical Quality", ""),
                    "Aesthetics": cats.get("Aesthetics", ""),
                    "Naturalness": cats.get("Naturalness", ""),
                    "Generated Defects": cats.get("Generated Defects", ""),
                    "raw": raw,
                })
            del inputs, outputs
        except Exception as e:
            is_oom = isinstance(e, torch.cuda.OutOfMemoryError) or "OutOfMemory" in str(e)
            if is_oom:
                print(f"\n  [OOM] Falling back to batch size 1 for index {i}", flush=True)
            else:
                print(f"\n  [ERROR] {str(e)[:100]}... Falling back to batch size 1 for index {i}", flush=True)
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
                        "dataset": "RichHF-1K",
                        "thinking": thinking,
                        "Technical Quality": cats.get("Technical Quality", ""),
                        "Aesthetics": cats.get("Aesthetics", ""),
                        "Naturalness": cats.get("Naturalness", ""),
                        "Generated Defects": cats.get("Generated Defects", ""),
                        "raw": raw,
                    })
                    del inp1, out1
                except Exception as inner_e:
                    print(f"  [ERROR] Single image fallback failed at index {i} offset {b_idx}: {str(inner_e)[:100]}", flush=True)
                    continue

        if len(all_results) >= 32 or (i + BATCH_SIZE) >= len(pending_df):
            new_df = pd.DataFrame(all_results)
            write_header = not os.path.exists(OUT_CSV)
            new_df.to_csv(OUT_CSV, mode="a", header=write_header, index=False)
            all_results = []

    if all_results:
        new_df = pd.DataFrame(all_results)
        write_header = not os.path.exists(OUT_CSV)
        new_df.to_csv(OUT_CSV, mode="a", header=write_header, index=False)

    print(f"\n✓ Completed Llama-3.2-11B-Vision 4-desc generation -> {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
