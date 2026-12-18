#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Pass 1: Generate Overall Holistic Quality Descriptions (`gen_answer`) for RichHF-1K
using `Qwen/Qwen3-VL-8B-Instruct` in FP16 with incremental CSV checkpointing.
"""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import gc
import torch
import pandas as pd
from tqdm import tqdm
from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

BASE_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/richhf_1k/richhf_1k_base.csv"
IMG_ROOT = "/home/ovais/QFormer_IQA_TTA/dataset/richhf_1k/images"
OUT_CSV = "/home/ovais/QFormer_IQA_TTA/dataset/richhf_1k/richhf_1k_PT1_normalized.csv"

MIN_PIX = 256 * 28 * 28
MAX_PIX = 512 * 28 * 28
BATCH_SIZE = 12
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"

OVERALL_PROMPT = (
    'This AI-generated image was created with the prompt: "{gen_prompt}"\n\n'
    "Write a concise 2 to 4 sentence paragraph evaluating the overall visual quality of this image "
    "and how well it depicts the prompt. Specifically note any visual distortions, anatomical or structural "
    "inaccuracies, blur, lighting or color issues, or strengths in clarity and composition. "
    "Output only the paragraph with no headings or bullet points."
)


def main():
    df = pd.read_csv(BASE_CSV)
    print(f"Loaded {len(df)} rows from {BASE_CSV}", flush=True)

    done_map = {}
    if os.path.exists(OUT_CSV):
        try:
            done_df = pd.read_csv(OUT_CSV)
            for _, r in done_df.iterrows():
                if pd.notna(r.get("gen_answer", "")) and str(r.get("gen_answer", "")).strip() != "":
                    done_map[str(r["image_name"])] = str(r["gen_answer"]).strip()
        except Exception as e:
            print(f"Warning reading existing {OUT_CSV}: {e}", flush=True)

    pending_df = df[~df["image_name"].astype(str).isin(done_map)].reset_index(drop=True)
    print(f"Already completed: {len(done_map)}, Pending: {len(pending_df)}", flush=True)
    if len(pending_df) == 0:
        print("All 1,000 overall descriptions already completed!", flush=True)
        return

    print(f"Loading {MODEL_ID} in FP16...", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        min_pixels=MIN_PIX,
        max_pixels=MAX_PIX,
        padding_side="left",
    )
    model.eval()
    print("Model loaded successfully.\n", flush=True)

    for i in tqdm(range(0, len(pending_df), BATCH_SIZE), desc="Qwen3-VL-8B Overall Desc"):
        batch_df = pending_df.iloc[i : i + BATCH_SIZE]
        batch_msgs = []
        valid_rows = []

        for _, row in batch_df.iterrows():
            img_name = str(row["image_name"])
            img_path = os.path.join(IMG_ROOT, img_name)
            if not os.path.exists(img_path):
                continue
            prompt_txt = str(row["prompt"]) if pd.notna(row["prompt"]) else ""
            p = OVERALL_PROMPT.format(gen_prompt=prompt_txt)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": f"file://{img_path}", "min_pixels": MIN_PIX, "max_pixels": MAX_PIX},
                        {"type": "text", "text": p},
                    ],
                }
            ]
            batch_msgs.append(messages)
            valid_rows.append(row)

        if not batch_msgs:
            continue

        try:
            texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in batch_msgs]
            image_inputs, video_inputs = process_vision_info(batch_msgs)
            inputs = processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to("cuda")

            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=180, do_sample=False)

            for b_idx, r in enumerate(valid_rows):
                in_len = inputs.input_ids[b_idx].shape[0]
                gen_txt = processor.decode(out[b_idx][in_len:], skip_special_tokens=True).strip()
                gen_txt = " ".join(gen_txt.split())
                done_map[str(r["image_name"])] = gen_txt
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            gc.collect()
            for m, r in zip(batch_msgs, valid_rows):
                t1 = processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                im1, vid1 = process_vision_info([m])
                inp1 = processor(text=[t1], images=im1, videos=vid1, padding=True, return_tensors="pt").to("cuda")
                with torch.no_grad():
                    o1 = model.generate(**inp1, max_new_tokens=256, do_sample=False)
                in_len = inp1.input_ids[0].shape[0]
                gen_txt = processor.decode(o1[0][in_len:], skip_special_tokens=True).strip()
                done_map[str(r["image_name"])] = " ".join(gen_txt.split())

        if (i // BATCH_SIZE + 1) % 5 == 0 or (i + BATCH_SIZE) >= len(pending_df):
            out_df = df.copy()
            out_df["gen_answer"] = out_df["image_name"].astype(str).map(lambda x: done_map.get(x, ""))
            out_df.to_csv(OUT_CSV, index=False)

    out_df = df.copy()
    out_df["gen_answer"] = out_df["image_name"].astype(str).map(lambda x: done_map.get(x, ""))
    out_df.to_csv(OUT_CSV, index=False)
    print(f"\n✓ Saved all {len(out_df)} overall descriptions to {OUT_CSV}", flush=True)


if __name__ == "__main__":
    main()
