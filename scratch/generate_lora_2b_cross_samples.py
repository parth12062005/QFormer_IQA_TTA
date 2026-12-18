#!/usr/bin/env python3
"""
Generate 4-Aspect Quality Descriptions (Technical Quality, Aesthetics, Naturalness, Generated Defects)
and IQA MOS predictions on 4 Cross-Dataset / OOD Test Images (from AGHI-QA, A20K, and Q-Eval)
using the trained Dual-Head Q-Former + Qwen2.5-1.5B LoRA Decoder (`best_qformer_lora_2b.pt`),
comparing generated descriptions and scores against Ground-Truth Teacher 4-Desc CSVs.
"""

import os
import json
import random
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms

from lavis.models import load_model_and_preprocess
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType


ASPECTS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
ASPECT_QUESTIONS = {
    "Technical Quality": "Define the technical quality, sharpness, blur, and noise of this image.",
    "Aesthetics": "Evaluate the aesthetic composition, color harmony, and visual appeal of this image.",
    "Naturalness": "Assess the naturalness, lighting realism, and physical plausibility of this image.",
    "Generated Defects": "Identify any AI generation defects, anatomical distortions, or rendering flaws in this image.",
}


class MultiHeadAttentivePooling(nn.Module):
    def __init__(self, query_dim=768, hidden_dim=256):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False),
        )

    def forward(self, queries):
        attn_logits = self.attn_net(queries)
        attn_weights = F.softmax(attn_logits, dim=1)
        h_att = torch.sum(attn_weights * queries, dim=1)
        h_mean = queries.mean(dim=1)
        h_std = queries.std(dim=1)
        h_pooled = torch.cat([h_att, h_mean, h_std], dim=-1)
        return h_pooled, attn_weights.squeeze(-1)


class IQARegressor(nn.Module):
    def __init__(self, input_dim=2304, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class QFormerToLMProjection(nn.Module):
    def __init__(self, qformer_dim=768, lm_dim=1536):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(qformer_dim, lm_dim),
            nn.LayerNorm(lm_dim),
        )

    def forward(self, qformer_tokens):
        return self.proj(qformer_tokens)


class QFormerDualHeadGenerator(nn.Module):
    def __init__(self, device, ckpt_path, decoder_id="Qwen/Qwen2.5-1.5B-Instruct"):
        super().__init__()
        self.device = device

        print("1. Loading BLIP-2 Q-Former...", flush=True)
        blip2_model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=True,
            device=device,
        )
        self.qformer = blip2_model.to(device)
        self.pooler = MultiHeadAttentivePooling(768, 256).to(device)
        self.regressor = IQARegressor(2304, 512).to(device)

        print(f"2. Loading 2B Decoder ({decoder_id}) + LoRA...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(decoder_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        base_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_id,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)

        lm_hidden_dim = base_decoder.config.hidden_size
        self.proj = QFormerToLMProjection(768, lm_hidden_dim).to(device)

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.decoder = get_peft_model(base_decoder, lora_config)

        print(f"3. Loading trained weights from {ckpt_path}...", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.qformer.Qformer.load_state_dict(ckpt["qformer"])
        if "query_tokens" in ckpt:
            self.qformer.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
        self.pooler.load_state_dict(ckpt["pooler"])
        self.regressor.load_state_dict(ckpt["regressor"])
        self.proj.load_state_dict(ckpt["proj"])
        self.decoder.load_state_dict(ckpt["lora_decoder"])
        print(f"✓ Checkpoint loaded (Epoch {ckpt.get('epoch')}, Val SRCC={ckpt.get('best_srcc'):.4f})", flush=True)

    @torch.no_grad()
    def extract_queries_and_score(self, image_tensor):
        B = image_tensor.size(0)
        with self.qformer.maybe_autocast():
            image_embeds = self.qformer.ln_vision(self.qformer.visual_encoder(image_tensor))
        image_embeds = image_embeds.float()
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)

        query_tokens = self.qformer.query_tokens.expand(B, -1, -1)
        query_output = self.qformer.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        mm_query_embeds = query_output.last_hidden_state[:, : query_tokens.size(1), :]
        h_pooled, attn_weights = self.pooler(mm_query_embeds)
        pred_score = self.regressor(h_pooled)
        return mm_query_embeds, pred_score.item(), attn_weights

    @torch.no_grad()
    def generate_aspect_description(self, mm_query_embeds, aspect):
        question = ASPECT_QUESTIONS[aspect]
        p_text = f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"

        enc = self.tokenizer([p_text], add_special_tokens=False, return_tensors="pt").to(self.device)
        input_ids = enc.input_ids
        attn_mask = enc.attention_mask

        soft_prompts = self.proj(mm_query_embeds).bfloat16()
        embed_tokens_fn = self.decoder.get_input_embeddings()
        text_embeds = embed_tokens_fn(input_ids)

        inputs_embeds = torch.cat([soft_prompts, text_embeds], dim=1)
        vis_mask = torch.ones((1, soft_prompts.size(1)), dtype=torch.long, device=self.device)
        full_attn_mask = torch.cat([vis_mask, attn_mask], dim=1)

        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        eos_ids = [self.tokenizer.eos_token_id]
        if isinstance(im_end_id, int) and im_end_id not in eos_ids:
            eos_ids.append(im_end_id)

        gen_ids = self.decoder.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attn_mask,
            max_new_tokens=96,
            do_sample=False,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=eos_ids,
        )
        gen_text = self.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        prefix = f"{aspect}:"
        if gen_text.startswith(prefix):
            gen_text = gen_text[len(prefix):].strip()
        return gen_text


def resolve_img(img_name, roots):
    name_str = str(img_name).strip()
    base_name = os.path.basename(name_str)
    for r in roots:
        for cand in [os.path.join(r, name_str), os.path.join(r, base_name)]:
            if os.path.exists(cand):
                return cand
    return None


def pick_cross_samples():
    split_base = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files"
    desc_base = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc"
    remote_base = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"

    configs = [
        {
            "dataset": "A20K",
            "orig_csv": f"{split_base}/A20K_new/A20k_test_full_PT1_normalized.csv",
            "desc_csv": f"{desc_base}/A20K_4desc.csv",
            "roots": [f"{remote_base}/agiqa-20k/AIGCQA-30K-Image/train", "/home/ovais/dataset_extract/A20K"],
            "quantiles": [0.15, 0.85],  # 1 low-quality, 1 high-quality from A20K
        },
        {
            "dataset": "Q-Eval",
            "orig_csv": f"{split_base}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
            "desc_csv": f"{desc_base}/Q-Eval_4desc.csv",
            "roots": [f"{remote_base}/Q-Eval-100K", "/home/ovais/dataset_extract/Q-Eval/Q-Eval-100K"],
            "quantiles": [0.50],        # 1 medium-quality from Q-Eval
        },
        {
            "dataset": "AGHI-QA",
            "orig_csv": f"{split_base}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
            "desc_csv": f"{desc_base}/AGHI-QA_4desc.csv",
            "roots": ["/home/ovais/dataset_extract/AGHI-QA/images/images"],
            "quantiles": [0.35],        # 1 human OOD sample from AGHI-QA
        },
    ]

    picked = []
    for cfg in configs:
        df_orig = pd.read_csv(cfg["orig_csv"])
        df_orig.columns = df_orig.columns.str.strip()
        df_desc = pd.read_csv(cfg["desc_csv"], on_bad_lines="skip")
        df_desc.columns = df_desc.columns.str.strip()

        df_m = pd.merge(
            df_orig[["image_name", "prompt", "gt_score"]],
            df_desc[["image_name"] + ASPECTS],
            on="image_name",
            how="inner",
        )
        df_m = df_m.dropna(subset=["gt_score"] + ASPECTS).reset_index(drop=True)
        df_m["resolved_path"] = df_m["image_name"].apply(lambda x: resolve_img(x, cfg["roots"]))
        df_m = df_m[df_m["resolved_path"].notna()].sort_values("gt_score").reset_index(drop=True)

        for q in cfg["quantiles"]:
            idx = int(len(df_m) * q)
            row = df_m.iloc[idx].to_dict()
            row["dataset"] = cfg["dataset"]
            picked.append(row)

    return picked


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/best_qformer_lora_2b.pt"

    samples = pick_cross_samples()
    print(f"Selected {len(samples)} cross-dataset test images:", [f"{s['dataset']}:{s['image_name']}" for s in samples], flush=True)

    image_tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ])

    model = QFormerDualHeadGenerator(device=device, ckpt_path=ckpt_path)
    model.eval()

    all_outputs = []
    for idx, row in enumerate(samples):
        ds_name = row["dataset"]
        img_name = str(row["image_name"])
        img_path = row["resolved_path"]
        image = Image.open(img_path).convert("RGB")
        img_tensor = image_tf(image).unsqueeze(0).to(device)

        mm_queries, pred_score, _ = model.extract_queries_and_score(img_tensor)
        gt_score = float(row["gt_score"])

        sample_record = {
            "sample_id": idx + 1,
            "dataset": ds_name,
            "image_name": img_name,
            "resolved_path": img_path,
            "prompt": str(row.get("prompt", "")),
            "gt_score": round(gt_score, 4),
            "pred_score": round(pred_score, 4),
            "aspects": {},
        }

        print(f"\n{'='*80}")
        print(f"CROSS-DATASET SAMPLE {idx+1} [{ds_name}]: {img_name}")
        print(f"Path     : {img_path}")
        print(f"Prompt   : {row.get('prompt', '')}")
        print(f"MOS Score: GT (Normalized) = {gt_score:.4f} | Predicted (EvalMI scale) = {pred_score:.4f}")
        print(f"{'-'*80}")

        for aspect in ASPECTS:
            gt_desc = str(row[aspect]).strip()
            gen_desc = model.generate_aspect_description(mm_queries, aspect)
            sample_record["aspects"][aspect] = {
                "real_teacher_desc": gt_desc,
                "model_generated_desc": gen_desc,
            }
            print(f"[{aspect}]")
            print(f"  Teacher (Qwen3-VL) : {gt_desc}")
            print(f"  Generated (Ours)   : {gen_desc}")

        all_outputs.append(sample_record)

    out_json = "/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/cross_domain_generated_samples.json"
    with open(out_json, "w") as f:
        json.dump(all_outputs, f, indent=2)
    print(f"\n✓ Saved cross-dataset generated comparisons to {out_json}", flush=True)


if __name__ == "__main__":
    main()
