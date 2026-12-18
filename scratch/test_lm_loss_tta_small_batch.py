#!/usr/bin/env python3
"""
Test Episodic LM-Loss Test-Time Adaptation (TTA) on:
  Part A: The 4 inspected cross-dataset samples (tracking step-by-step MOS shift, LM loss drop,
          and post-TTA description generation on Sample 4 `deepfly_214`).
  Part B: Stratified 60-image batches across AGHI-QA, A20K, and Q-Eval across T=1..5 steps
          and multiple TTA learning rates to measure SRCC & PLCC improvements.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import copy
import json
import time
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


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rankdata_numpy(a):
    inv = np.empty(a.shape, dtype=np.intp)
    inv[np.argsort(a)] = np.arange(len(a))
    a = np.asarray(a)
    obs = np.r_[True, a[1:] != a[:-1]]
    dense_rank = np.cumsum(obs)
    counts = np.bincount(dense_rank)
    cumulative = np.cumsum(counts)
    ranks = (cumulative[dense_rank] + cumulative[dense_rank - 1] + 1) / 2.0
    return ranks[inv]


def compute_srcc_plcc(preds, gts):
    preds = np.asarray(preds, dtype=np.float64).flatten()
    gts = np.asarray(gts, dtype=np.float64).flatten()
    rx = rankdata_numpy(preds)
    ry = rankdata_numpy(gts)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(np.sum(rx**2) * np.sum(ry**2))
    srcc = np.sum(rx * ry) / denom if denom > 0 else np.nan

    vx = preds - preds.mean()
    vy = gts - gts.mean()
    v_denom = np.sqrt(np.sum(vx**2) * np.sum(vy**2))
    plcc = np.sum(vx * vy) / v_denom if v_denom > 0 else np.nan
    return float(srcc), float(plcc)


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


class QFormerDualHeadTTA(nn.Module):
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
        self.tokenizer = AutoTokenizer.from_pretrained(decoder_id, local_files_only=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_id,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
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

        # Freeze everything by default; only unfreeze TTA parameters during adaptation
        self.eval()
        for p in self.parameters():
            p.requires_grad = False

    def configure_tta_params(self, mode="queries_and_ln"):
        """
        Unfreezes only the lightweight elastic parameters for episodic TTA:
          - mode="queries_only": 32 query tokens (24,576 params)
          - mode="queries_and_ln": 32 query tokens + Q-Former LayerNorms (~61K params)
          - mode="queries_ln_proj": 32 query tokens + Q-Former LayerNorms + soft-prompt LayerNorm
        Returns list of trainable parameters and snapshot dict for fast episodic reset.
        """
        for p in self.parameters():
            p.requires_grad = False

        tta_params = []
        # 1. 32 Learnable Query Tokens
        self.qformer.query_tokens.requires_grad = True
        tta_params.append(self.qformer.query_tokens)

        # 2. Q-Former LayerNorms
        if mode in ("queries_and_ln", "queries_ln_proj"):
            for name, module in self.qformer.Qformer.named_modules():
                if isinstance(module, nn.LayerNorm):
                    for p in module.parameters():
                        p.requires_grad = True
                        tta_params.append(p)

        if mode == "queries_ln_proj":
            for name, module in self.proj.named_modules():
                if isinstance(module, nn.LayerNorm):
                    for p in module.parameters():
                        p.requires_grad = True
                        tta_params.append(p)

        return tta_params

    def get_tta_snapshot(self):
        snap = {"query_tokens": self.qformer.query_tokens.data.clone()}
        ln_state = {}
        for name, param in self.qformer.Qformer.named_parameters():
            if param.requires_grad:
                ln_state[name] = param.data.clone()
        snap["qformer_ln"] = ln_state
        return snap

    def restore_tta_snapshot(self, snap):
        with torch.no_grad():
            self.qformer.query_tokens.data.copy_(snap["query_tokens"])
            for name, param in self.qformer.Qformer.named_parameters():
                if name in snap["qformer_ln"]:
                    param.data.copy_(snap["qformer_ln"][name])

    @torch.no_grad()
    def extract_vit_embeds(self, image_tensor):
        with self.qformer.maybe_autocast():
            image_embeds = self.qformer.ln_vision(self.qformer.visual_encoder(image_tensor))
        image_embeds = image_embeds.float()
        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)
        return image_embeds, image_atts

    def forward_qformer_from_vit(self, image_embeds, image_atts):
        B = image_embeds.size(0)
        query_tokens = self.qformer.query_tokens.expand(B, -1, -1)
        query_output = self.qformer.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        mm_query_embeds = query_output.last_hidden_state[:, : query_tokens.size(1), :]
        return mm_query_embeds

    def predict_score(self, mm_query_embeds):
        h_pooled, attn_weights = self.pooler(mm_query_embeds)
        pred_score = self.regressor(h_pooled)
        return pred_score, attn_weights

    def compute_lm_loss_for_aspects(self, mm_query_embeds, aspect_desc_dict, active_aspects=None):
        """
        Computes autoregressive Cross-Entropy LM loss across the given aspects for a single image.
        mm_query_embeds: [1, 32, 768]
        """
        if active_aspects is None:
            active_aspects = ASPECTS

        questions = []
        target_answers = []
        for asp in active_aspects:
            desc = str(aspect_desc_dict.get(asp, "")).strip()
            if not desc or desc == "nan":
                continue
            questions.append(ASPECT_QUESTIONS[asp])
            target_answers.append(f"{asp}: {desc}")

        K = len(questions)
        if K == 0:
            return torch.tensor(0.0, device=self.device, requires_grad=True)

        # Expand visual soft prompts across the K aspects: [K, 32, D_llm]
        soft_prompts = self.proj(mm_query_embeds).bfloat16().expand(K, -1, -1)
        N_vis = soft_prompts.size(1)

        self.tokenizer.padding_side = "right"
        prompt_texts = [f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n" for q in questions]
        full_texts = [f"{p}{a}<|im_end|>" for p, a in zip(prompt_texts, target_answers)]

        prompt_enc = self.tokenizer(prompt_texts, add_special_tokens=False)
        full_enc = self.tokenizer(
            full_texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)

        input_ids = full_enc.input_ids
        attention_mask = full_enc.attention_mask

        embed_tokens_fn = self.decoder.get_input_embeddings()
        with torch.no_grad():
            text_embeds = embed_tokens_fn(input_ids)

        inputs_embeds = torch.cat([soft_prompts, text_embeds], dim=1)
        visual_mask = torch.ones((K, N_vis), dtype=torch.long, device=self.device)
        full_attn_mask = torch.cat([visual_mask, attention_mask], dim=1)

        labels = input_ids.clone()
        for idx in range(K):
            prompt_len = len(prompt_enc["input_ids"][idx])
            labels[idx, :prompt_len] = -100
        labels[attention_mask == 0] = -100

        soft_labels = torch.full((K, N_vis), -100, dtype=torch.long, device=self.device)
        full_labels = torch.cat([soft_labels, labels], dim=1)

        outputs = self.decoder(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attn_mask,
            labels=full_labels,
            return_dict=True,
        )
        return outputs.loss

    @torch.no_grad()
    def generate_aspect_description(self, mm_query_embeds, aspect):
        self.tokenizer.padding_side = "left"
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


def load_cross_dataset_merged(score_csv, desc_csv, roots):
    df_s = pd.read_csv(score_csv)
    df_s.columns = df_s.columns.str.strip()
    df_d = pd.read_csv(desc_csv, on_bad_lines="skip")
    df_d.columns = df_d.columns.str.strip()
    keep_cols = ["image_name"] + [c for c in ASPECTS if c in df_d.columns]
    df_m = pd.merge(df_s, df_d[keep_cols], on="image_name", how="inner")
    df_m["resolved_path"] = df_m["image_name"].apply(lambda x: resolve_img(x, roots))
    df_m = df_m[df_m["resolved_path"].notna()].sort_values("gt_score").reset_index(drop=True)
    return df_m


def main():
    set_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/best_qformer_lora_2b.pt"

    model = QFormerDualHeadTTA(device=device, ckpt_path=ckpt_path)
    tta_params = model.configure_tta_params(mode="queries_and_ln")
    num_tta_params = sum(p.numel() for p in tta_params)
    print(f"✓ Configured Episodic TTA parameters (queries_and_ln): {num_tta_params:,} params", flush=True)
    base_snapshot = model.get_tta_snapshot()

    image_tf = transforms.Compose([
        transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.48145466, 0.4578275, 0.40821073),
            std=(0.26862954, 0.26130258, 0.27577711),
        ),
    ])

    # Load the 3 cross-datasets
    df_a20k = load_cross_dataset_merged(
        "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A20K_new/A20k_test_full_PT1_normalized.csv",
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A20K_4desc.csv",
        [
            "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/agiqa-20k/AIGCQA-30K-Image/train",
            "/home/ovais/dataset_extract/A20K",
        ],
    )
    df_qeval = load_cross_dataset_merged(
        "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/Q-Eval_4desc.csv",
        [
            "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset/Q-Eval-100K",
            "/home/ovais/dataset_extract/Q-Eval/Q-Eval-100K",
        ],
    )
    df_aghi = load_cross_dataset_merged(
        "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
        "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/AGHI-QA_4desc.csv",
        ["/home/ovais/dataset_extract/AGHI-QA/images/images"],
    )

    # =========================================================================
    # PART A: Detailed Step-by-Step Analysis on the 4 Inspected Cross-Dataset Images
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART A: STEP-BY-STEP EPISODIC LM-LOSS TTA ON THE 4 INSPECTED CROSS-DATASET SAMPLES")
    print("=" * 95)

    samples_4 = [
        ("A20K (Low 15%)", df_a20k.iloc[int(0.15 * len(df_a20k))]),
        ("A20K (High 85%)", df_a20k.iloc[int(0.85 * len(df_a20k))]),
        ("Q-Eval (Med 50%)", df_qeval.iloc[int(0.50 * len(df_qeval))]),
        ("AGHI-QA (OOD 35%)", df_aghi.iloc[int(0.35 * len(df_aghi))]),
    ]

    part_a_results = []
    for label, row in samples_4:
        img = Image.open(row["resolved_path"]).convert("RGB")
        img_tensor = image_tf(img).unsqueeze(0).to(device)
        gt_score = float(row["gt_score"])
        aspect_descs = {asp: str(row[asp]) for asp in ASPECTS}

        image_embeds, image_atts = model.extract_vit_embeds(img_tensor)

        print(f"\n[{label}] {row['image_name']} | GT Score = {gt_score:.4f}")
        for lr_tta in [1e-4, 5e-4, 1e-3]:
            model.restore_tta_snapshot(base_snapshot)
            optimizer = torch.optim.AdamW(tta_params, lr=lr_tta, weight_decay=0.0)

            step_trace = []
            for step in range(6):  # step 0 (Zero-shot) .. step 5
                optimizer.zero_grad()
                mm_queries = model.forward_qformer_from_vit(image_embeds, image_atts)
                with torch.no_grad():
                    pred_score_t, _ = model.predict_score(mm_queries)
                lm_loss = model.compute_lm_loss_for_aspects(mm_queries, aspect_descs)

                step_trace.append({
                    "step": step,
                    "pred_score": float(pred_score_t.item()),
                    "lm_loss": float(lm_loss.item()),
                    "abs_err": abs(float(pred_score_t.item()) - gt_score),
                })

                if step < 5:
                    lm_loss.backward()
                    optimizer.step()

            scores_str = " -> ".join([f"S{s['step']}:{s['pred_score']:.4f}(L={s['lm_loss']:.2f})" for s in step_trace])
            delta_mos = step_trace[-1]["pred_score"] - step_trace[0]["pred_score"]
            print(f"  LR={lr_tta:.0e} | {scores_str} | ΔMOS={delta_mos:+.4f}")

            # On Sample 4 (AGHI-QA deepfly_214) with lr=5e-4, also regenerate the 4 descriptions after T=5!
            if "AGHI-QA" in label and lr_tta == 5e-4:
                print("\n  >>> Regenerating 4-Aspect Descriptions on Sample 4 (deepfly_214) AFTER 5 TTA Steps (lr=5e-4):")
                with torch.no_grad():
                    mm_queries_after = model.forward_qformer_from_vit(image_embeds, image_atts)
                    post_tta_descs = {}
                    for asp in ASPECTS:
                        gen_after = model.generate_aspect_description(mm_queries_after, asp)
                        post_tta_descs[asp] = gen_after
                        print(f"    [{asp}]")
                        print(f"      Teacher  : {aspect_descs[asp]}")
                        print(f"      Post-TTA : {gen_after}")

                part_a_results.append({
                    "label": label,
                    "image_name": row["image_name"],
                    "gt_score": gt_score,
                    "lr": lr_tta,
                    "trace": step_trace,
                    "post_tta_descs": post_tta_descs,
                })
            elif lr_tta == 5e-4:
                part_a_results.append({
                    "label": label,
                    "image_name": row["image_name"],
                    "gt_score": gt_score,
                    "lr": lr_tta,
                    "trace": step_trace,
                })

        model.restore_tta_snapshot(base_snapshot)

    # =========================================================================
    # PART B: Small-Batch Stratified Evaluation (N=60 per dataset) across LRs & Steps
    # =========================================================================
    print("\n" + "=" * 95)
    print("PART B: SMALL-BATCH STRATIFIED EVALUATION (N=60 PER DATASET: AGHI-QA, A20K, Q-EVAL)")
    print("=" * 95)

    N_BATCH = 60
    datasets_to_test = [
        ("AGHI-QA", df_aghi),
        ("A20K", df_a20k),
        ("Q-Eval", df_qeval),
    ]

    part_b_summary = {}
    for ds_name, df_full in datasets_to_test:
        # Stratified sample of N_BATCH across the score distribution
        indices = np.linspace(0, len(df_full) - 1, N_BATCH, dtype=int)
        df_sub = df_full.iloc[indices].reset_index(drop=True)
        gts = df_sub["gt_score"].values.astype(np.float64)

        print(f"\n--- Dataset: {ds_name} (Stratified N={len(df_sub)}) ---", flush=True)
        ds_results = {}

        for lr_tta in [1e-4, 3e-4, 5e-4]:
            # Track predictions at each step t=0..5 across all N_BATCH images
            preds_by_step = {t: [] for t in range(6)}
            losses_by_step = {t: [] for t in range(6)}

            t0 = time.time()
            for idx, row in df_sub.iterrows():
                model.restore_tta_snapshot(base_snapshot)
                optimizer = torch.optim.AdamW(tta_params, lr=lr_tta, weight_decay=0.0)

                img = Image.open(row["resolved_path"]).convert("RGB")
                img_tensor = image_tf(img).unsqueeze(0).to(device)
                aspect_descs = {asp: str(row[asp]) for asp in ASPECTS}

                image_embeds, image_atts = model.extract_vit_embeds(img_tensor)

                for step in range(6):
                    optimizer.zero_grad()
                    mm_queries = model.forward_qformer_from_vit(image_embeds, image_atts)
                    with torch.no_grad():
                        pred_s, _ = model.predict_score(mm_queries)
                    lm_loss = model.compute_lm_loss_for_aspects(mm_queries, aspect_descs)

                    preds_by_step[step].append(float(pred_s.item()))
                    losses_by_step[step].append(float(lm_loss.item()))

                    if step < 5:
                        lm_loss.backward()
                        optimizer.step()

            elapsed = time.time() - t0
            model.restore_tta_snapshot(base_snapshot)

            zs_srcc, zs_plcc = compute_srcc_plcc(preds_by_step[0], gts)
            print(f"  [LR={lr_tta:.0e}] ({elapsed:.1f}s) | Step 0 (Zero-Shot): SRCC={zs_srcc:.4f}, PLCC={zs_plcc:.4f}, Loss={np.mean(losses_by_step[0]):.3f}")
            step_metrics = {}
            for step in range(6):
                srcc_t, plcc_t = compute_srcc_plcc(preds_by_step[step], gts)
                mean_l = float(np.mean(losses_by_step[step]))
                step_metrics[step] = {
                    "srcc": srcc_t,
                    "plcc": plcc_t,
                    "delta_srcc": srcc_t - zs_srcc,
                    "delta_plcc": plcc_t - zs_plcc,
                    "mean_lm_loss": mean_l,
                }
                if step > 0:
                    print(
                        f"    Step {step}: SRCC={srcc_t:.4f} ({srcc_t - zs_srcc:+.4f}) | "
                        f"PLCC={plcc_t:.4f} ({plcc_t - zs_plcc:+.4f}) | Mean LM Loss={mean_l:.3f}",
                        flush=True,
                    )
            ds_results[f"lr_{lr_tta:.0e}"] = step_metrics
        part_b_summary[ds_name] = ds_results

    out_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/lm_loss_tta_small_batch_results.json"
    with open(out_path, "w") as f:
        json.dump({"part_a_samples": part_a_results, "part_b_batches": part_b_summary}, f, indent=2)
    print(f"\n✓ Saved full LM-Loss TTA results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
