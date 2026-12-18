#!/usr/bin/env python3
"""
Precomputes and caches Qwen-VL LLM-TTA quality prior scores S_I across all 7 evaluation datasets:
  - EvalMI-Test (800)
  - AGIQA-20K (1,320)
  - AGHI-QA (800)
  - Q-Eval Full (8,566)
  - AGIQA-3K (800)
  - HPDv2 (3,539 unique)
  - HPDv3 (4,133 unique)
Total: 19,158 unique images.

Equation (2) Formulation (Bashir et al., IEEE TAI):
  S_I = exp(l_good) / (exp(l_good) + exp(l_poor))

Saves mapping {image_name: float(S_I)} to:
  /home/ovais/QFormer_IQA_TTA/scratch/qwen_llm_tta_scores.pt
"""

import os
import sys
import time
from typing import Dict, List, Tuple
from PIL import Image

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

MODEL_PATH = "/home/ovais/.cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct/snapshots/eed13092ef92e448dd6875b2a00151bd3f7db0ac"
OUTPUT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/qwen_llm_tta_scores.pt"
PROMPT = "<|vision_start|><|image_pad|><|vision_end|>The quality of the image is"
BATCH_SIZE = 16

GOOD_TOKEN_ID = 1661  # " good"
POOR_TOKEN_ID = 7852  # " poor"


class QualityScoreDataset(Dataset):
    def __init__(self, items: List[Tuple[str, str]]):
        """items: List of (image_key, full_image_path)"""
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        key, path = self.items[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"[Warning] Error opening {path}: {e}")
            img = Image.new("RGB", (256, 256), color=(128, 128, 128))
        return key, img


def collate_fn_qwen(batch, processor):
    keys = [item[0] for item in batch]
    images = [item[1] for item in batch]
    prompts = [PROMPT] * len(images)
    inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True)
    return keys, inputs


def build_image_list() -> List[Tuple[str, str]]:
    """Gathers all image keys and file paths across all 7 evaluation splits."""
    items = []
    seen = set()

    # 1. EvalMI-Test (800)
    print("Collecting EvalMI-Test (800)...", flush=True)
    d_evalmi = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/evalmi_val_800_metagate_features.pt", map_location="cpu", weights_only=False)
    evalmi_root = "/home/ovais/EvalMi-50K/AIGI2025"
    for nm in d_evalmi["df"]["image_name"].astype(str):
        if nm not in seen:
            items.append((nm, os.path.join(evalmi_root, nm)))
            seen.add(nm)

    # 2 & 3. A20K (1,320) & AGHI-QA (800)
    print("Collecting A20K (1,320) & AGHI-QA (800)...", flush=True)
    bundle = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/evalmi_cross_metagate_bundle.pt", map_location="cpu", weights_only=False)
    a20k_root = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/agiqa-20k/AIGCQA-30K-Image/train"
    for nm in bundle["a20k_data"]["df"]["image_name"].astype(str):
        if nm not in seen:
            items.append((nm, os.path.join(a20k_root, nm)))
            seen.add(nm)

    aghi_root = "/home/ovais/dataset_extract/AGHI-QA/images/images"
    for nm in bundle["aghi_data"]["df"]["image_name"].astype(str):
        if nm not in seen:
            items.append((nm, os.path.join(aghi_root, nm)))
            seen.add(nm)
    del bundle

    # 4. Q-Eval Full (8,566)
    print("Collecting Q-Eval Full (8,566)...", flush=True)
    d_qeval = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/qeval_full_8566_metagate_features.pt", map_location="cpu", weights_only=False)
    qeval_root = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K"
    for nm in d_qeval["df"]["image_name"].astype(str):
        if nm not in seen:
            items.append((nm, os.path.join(qeval_root, nm)))
            seen.add(nm)
    del d_qeval

    # 5. AGIQA-3K (800)
    print("Collecting AGIQA-3K (800)...", flush=True)
    df_a3k = pd.read_csv("/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/a3k_800_PT1_normalized.csv")
    a3k_root = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800/images"
    for nm in df_a3k["image_name"].astype(str):
        if nm not in seen:
            items.append((nm, os.path.join(a3k_root, nm)))
            seen.add(nm)

    # 6. HPDv2 (3,539 unique)
    print("Collecting HPDv2 (3,539)...", flush=True)
    d_hpd2 = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/hpd_metagate_extracted_features.pt", map_location="cpu", weights_only=False)
    hpd2_root = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images"
    for nm in d_hpd2["df"]["image_name"].astype(str):
        if nm not in seen:
            items.append((nm, os.path.join(hpd2_root, nm)))
            seen.add(nm)
    del d_hpd2

    # 7. HPDv3 (4,133 unique)
    print("Collecting HPDv3 (4,133)...", flush=True)
    df_hpd3 = pd.read_csv("/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/hpdv3_test_unique_images.csv")
    hpd3_root = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv3/images"
    for nm in df_hpd3["image_name"].astype(str):
        if nm not in seen:
            items.append((nm, os.path.join(hpd3_root, nm)))
            seen.add(nm)

    print(f"[Total Images] Gathered {len(items)} unique images across all 7 datasets.", flush=True)
    return items


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[LLM-TTA-Score-Extractor] Initializing on {device}...", flush=True)

    # Check existing cache for resume
    scores_dict: Dict[str, float] = {}
    if os.path.exists(OUTPUT_CACHE_PT):
        scores_dict = torch.load(OUTPUT_CACHE_PT, map_location="cpu", weights_only=False)
        print(f"[LLM-TTA-Score-Extractor] Found existing cache with {len(scores_dict)} precomputed scores.", flush=True)

    all_items = build_image_list()
    pending_items = [it for it in all_items if it[0] not in scores_dict]
    print(f"[LLM-TTA-Score-Extractor] Pending images to extract: {len(pending_items)} / {len(all_items)}", flush=True)

    if not pending_items:
        print(f"[LLM-TTA-Score-Extractor] All {len(scores_dict)} scores already computed! Exiting.", flush=True)
        return

    print(f"[LLM-TTA-Score-Extractor] Loading Qwen2-VL processor & model...", flush=True)
    processor = AutoProcessor.from_pretrained(
        MODEL_PATH,
        min_pixels=256 * 28 * 28,
        max_pixels=384 * 28 * 28,
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map=device,
    )
    model.eval()

    dataset = QualityScoreDataset(pending_items)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        collate_fn=lambda b: collate_fn_qwen(b, processor),
    )

    print(f"[LLM-TTA-Score-Extractor] Beginning extraction loop over {len(loader)} batches...", flush=True)
    t0 = time.time()
    save_interval = 50  # save checkpoint every 50 batches (~800 images)

    with torch.no_grad():
        for batch_idx, (keys, inputs) in enumerate(tqdm(loader, desc="Qwen-VL S_I")):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            # Logits for the final next-token position
            next_logits = outputs.logits[:, -1, :]  # [B, V]
            l_good = next_logits[:, GOOD_TOKEN_ID]
            l_poor = next_logits[:, POOR_TOKEN_ID]

            # Binary softmax: S_I = exp(l_good) / (exp(l_good) + exp(l_poor))
            pair_logits = torch.stack([l_poor, l_good], dim=-1)  # [B, 2]
            s_i = torch.softmax(pair_logits, dim=-1)[:, 1]  # [B]

            for k, score in zip(keys, s_i.cpu().tolist()):
                scores_dict[k] = float(score)

            if (batch_idx + 1) % save_interval == 0:
                torch.save(scores_dict, OUTPUT_CACHE_PT)

    # Final save
    torch.save(scores_dict, OUTPUT_CACHE_PT)
    elapsed = time.time() - t0
    print(f"[LLM-TTA-Score-Extractor] Finished extraction! Saved {len(scores_dict)} scores to {OUTPUT_CACHE_PT} in {elapsed/60:.2f} min.", flush=True)


if __name__ == "__main__":
    main()
