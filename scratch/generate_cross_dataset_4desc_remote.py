import os, json, re, torch
import pandas as pd
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from tqdm import tqdm

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# On ovais, everything is inside remote_mirror mirroring the absolute path
REMOTE_MIRROR = os.path.expanduser("~/QFormer_IQA_TTA/remote_mirror")

SPLIT_BASE = os.path.expanduser("~/QFormer_IQA_TTA/evaluation/cross_database/important_split_files/important split files")
DATASET_BASE = "/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"
OUT_BASE = os.path.expanduser("~/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc")

os.makedirs(OUT_BASE, exist_ok=True)

DATASETS = [
    {"name": "AGHI-QA", "csv": "/home/ovais/dataset_extract/AGHI-QA/train_test_split/aghiqa_test_full_gen_responses_PT1_clean.csv", "img_root": "/home/ovais/dataset_extract/AGHI-QA/images/images"},
]

MIN_PIX = 256 * 28 * 28
MAX_PIX = 512 * 28 * 28
BATCH_SIZE = 8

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

def normalize_df(df, ds_name):
    if ds_name == "Hpd":
        df1 = df[["Image1", "Prompt"]].rename(columns={"Image1": "image_name", "Prompt": "prompt"})
        df2 = df[["Image2", "Prompt"]].rename(columns={"Image2": "image_name", "Prompt": "prompt"})
        df_merged = pd.concat([df1, df2]).drop_duplicates(subset=["image_name"]).reset_index(drop=True)
        return df_merged
    else:
        if "image_name" not in df.columns:
            if "name" in df.columns:
                df = df.rename(columns={"name": "image_name"})
        if "prompt" not in df.columns and "Prompt" in df.columns:
            df = df.rename(columns={"Prompt": "prompt"})
        if "prompt" not in df.columns:
            df["prompt"] = ""
        return df[["image_name", "prompt"]].drop_duplicates(subset=["image_name"]).reset_index(drop=True)

def get_remote_path(abs_path):
    # Strip leading slash and join with remote_mirror
    return os.path.join(REMOTE_MIRROR, abs_path.lstrip("/"))

def main():
    print("Loading Qwen3-VL-8B-Instruct (FP16)...")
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

    for ds in DATASETS:
        print(f"\n--- Processing {ds['name']} ---")
        
        # CSV path is now correctly pointing to ~/QFormer_IQA_TTA
        csv_path = ds["csv"]
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"Error loading {csv_path}: {e}")
            continue
            
        df = normalize_df(df, ds["name"])
        out_csv = os.path.join(OUT_BASE, f"{ds['name']}_4desc.csv")
        
        if os.path.exists(out_csv):
            try:
                done_df = pd.read_csv(out_csv)
                done_images = set(done_df["image_name"].tolist())
            except Exception as e:
                print(f"Error loading done csv {out_csv}: {e}")
                done_images = set()
        else:
            done_images = set()
            
        pending_df = df[~df["image_name"].isin(done_images)].reset_index(drop=True)
        if len(pending_df) == 0:
            print(f"All {ds['name']} completed. ({len(df)} total)")
            continue
            
        print(f"Pending: {len(pending_df)} / {len(df)}")
        
        all_results = []
        for i in tqdm(range(0, len(pending_df), BATCH_SIZE)):
            batch_df = pending_df.iloc[i:i+BATCH_SIZE]
            
            batch_msgs = []
            valid_rows = []
            
            for _, row in batch_df.iterrows():
                # Resolve image path to remote_mirror
                abs_img_path = os.path.join(ds["img_root"], str(row["image_name"]))
                remote_img_path = abs_img_path
                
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
            
            res_df = pd.DataFrame(all_results)
            all_results = []
            
            if os.path.exists(out_csv):
                res_df.to_csv(out_csv, mode='a', header=False, index=False)
            else:
                res_df.to_csv(out_csv, index=False)

if __name__ == "__main__":
    main()
