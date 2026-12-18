#!/usr/bin/env python3
"""
Dual-Task Q-Former + 2B Decoder with LoRA Training Script
Tasks:
  1. IQA Score Regression: 32 Q-Former queries -> Multi-Head Attentive Pooling -> IQA Score (MSE + Rank Loss)
  2. Language Grounding: 32 Q-Former queries -> Linear Soft-Prompt Proj -> 2B Decoder with LoRA (Cross-Entropy LM Loss)
Data Augmentation:
  - Dynamic dual-LLM sampling (LLaMA-3.2-11B + Gemma-3-12B) across 4 quality aspects.
Tracking:
  - Full Weights & Biases (WandB) step-level and epoch-level logging.
"""

import os
import sys
import math
import time
import random
import argparse
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from scipy.stats import spearmanr, pearsonr

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Q-Former from LAVIS
try:
    from lavis.models import load_model_and_preprocess
except ImportError:
    raise ImportError("Please install lavis: pip install salesforce-lavis")

# Transformers & PEFT for 2B Decoder
from transformers import AutoTokenizer, AutoModelForCausalLM, get_cosine_schedule_with_warmup
try:
    from peft import LoraConfig, get_peft_model, TaskType
    HAS_PEFT = True
except ImportError:
    HAS_PEFT = False

# Weights & Biases
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


# ─────────────────────────────────────────────────────────────
# 1. SEED & UTILITIES
# ─────────────────────────────────────────────────────────────
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    preds = np.asarray(preds).flatten()
    gts = np.asarray(gts).flatten()
    assert preds.shape == gts.shape, "preds and gts must match"

    # SRCC
    rx = rankdata_numpy(preds)
    ry = rankdata_numpy(gts)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(np.sum(rx**2) * np.sum(ry**2))
    srcc = np.sum(rx * ry) / denom if denom > 0 else np.nan

    # PLCC
    vx = preds - preds.mean()
    vy = gts - gts.mean()
    v_denom = np.sqrt(np.sum(vx**2) * np.sum(vy**2))
    plcc = np.sum(vx * vy) / v_denom if v_denom > 0 else np.nan

    return float(srcc), float(plcc)


# ─────────────────────────────────────────────────────────────
# 2. DUAL-LLM DATASET WITH DYNAMIC AUGMENTATION
# ─────────────────────────────────────────────────────────────
class DualLLMQualityDataset(Dataset):
    """
    Loads images and descriptions from two LLM sources (LLaMA-3.2-11B and Gemma-3-12B).
    Dynamically flips a coin to choose the LLM target and samples across the 4 aspects.
    """
    ASPECTS = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
    
    ASPECT_QUESTIONS = {
        "Technical Quality": "Define the technical quality, sharpness, blur, and noise of this image.",
        "Aesthetics": "Evaluate the aesthetic composition, color harmony, and visual appeal of this image.",
        "Naturalness": "Assess the naturalness, lighting realism, and physical plausibility of this image.",
        "Generated Defects": "Identify any AI generation defects, anatomical distortions, or rendering flaws in this image."
    }

    def __init__(self, img_root, orig_csv, llama_desc_csv=None, gemma_desc_csv=None, is_train=True, sample_n=None):
        self.img_root = img_root
        self.is_train = is_train

        # 1. Base dataset with ground truth scores
        df_orig = pd.read_csv(orig_csv)
        df_orig.columns = df_orig.columns.str.strip()
        df_orig = df_orig.dropna(subset=['gt_score']).reset_index(drop=True)
        cols_to_keep = ['image_name', 'gt_score']
        if 'prompt' in df_orig.columns:
            cols_to_keep.append('prompt')
        df_merged = df_orig[cols_to_keep].copy()

        # 2. Merge LLaMA-11B descriptions
        self.has_llama = False
        if llama_desc_csv and os.path.exists(llama_desc_csv):
            try:
                df_llama = pd.read_csv(llama_desc_csv, on_bad_lines='skip')
                df_llama.columns = df_llama.columns.str.strip()
                llama_rename = {col: f"llama_{col}" for col in self.ASPECTS if col in df_llama.columns}
                df_llama = df_llama.rename(columns=llama_rename)
                keep_llama = ['image_name'] + list(llama_rename.values())
                df_merged = pd.merge(df_merged, df_llama[keep_llama], on='image_name', how='left')
                self.has_llama = True
                print(f"Loaded LLaMA descriptions: {len(df_llama)} entries")
            except Exception as e:
                print(f"Warning loading LLaMA CSV: {e}")

        # 3. Merge Gemma-3 descriptions
        self.has_gemma = False
        if gemma_desc_csv and os.path.exists(gemma_desc_csv):
            try:
                df_gemma = pd.read_csv(gemma_desc_csv, on_bad_lines='skip')
                df_gemma.columns = df_gemma.columns.str.strip()
                gemma_rename = {col: f"gemma_{col}" for col in self.ASPECTS if col in df_gemma.columns}
                df_gemma = df_gemma.rename(columns=gemma_rename)
                keep_gemma = ['image_name'] + list(gemma_rename.values())
                df_merged = pd.merge(df_merged, df_gemma[keep_gemma], on='image_name', how='left')
                self.has_gemma = True
                print(f"Loaded Gemma descriptions: {len(df_gemma)} entries")
            except Exception as e:
                print(f"Warning loading Gemma CSV: {e}")

        # Drop rows with no valid descriptions at all
        valid_mask = pd.Series(False, index=df_merged.index)
        for col in self.ASPECTS:
            if f"llama_{col}" in df_merged.columns:
                valid_mask |= df_merged[f"llama_{col}"].notna()
            if f"gemma_{col}" in df_merged.columns:
                valid_mask |= df_merged[f"gemma_{col}"].notna()
        self.df = df_merged[valid_mask].reset_index(drop=True)

        if sample_n and len(self.df) > sample_n:
            self.df = self.df.sample(n=sample_n, random_state=42).reset_index(drop=True)

        print(f"DualLLMQualityDataset: {len(self.df)} verified samples (has_llama={self.has_llama}, has_gemma={self.has_gemma})")

        # Standard EVA-CLIP / BLIP-2 transform
        self.image_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])

    def __len__(self):
        return len(self.df)

    def _resolve_image_path(self, img_name):
        candidates = [
            os.path.join(self.img_root, img_name),
            os.path.join(self.img_root, "images", img_name),
            os.path.join(self.img_root, "AIGI2025", img_name),
            os.path.join(self.img_root, os.path.basename(img_name)),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c
        return None

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row['image_name'])

        path = self._resolve_image_path(img_name)
        if path:
            try:
                image = Image.open(path).convert("RGB")
            except Exception:
                image = Image.new("RGB", (224, 224), (128, 128, 128))
        else:
            image = Image.new("RGB", (224, 224), (128, 128, 128))

        image = self.image_tf(image)
        gt_score = torch.tensor(float(row['gt_score']), dtype=torch.float32)

        # 1. Randomly pick an aspect
        aspect = random.choice(self.ASPECTS)
        question = self.ASPECT_QUESTIONS[aspect]

        # 2. Dynamic multi-LLM sampling (coin-flip between LLaMA and Gemma)
        desc_text = None
        use_gemma = random.random() < 0.5 if (self.has_llama and self.has_gemma) else self.has_gemma

        if use_gemma and f"gemma_{aspect}" in row and pd.notna(row[f"gemma_{aspect}"]):
            desc_text = str(row[f"gemma_{aspect}"]).strip()
            source_llm = "gemma"
        elif self.has_llama and f"llama_{aspect}" in row and pd.notna(row[f"llama_{aspect}"]):
            desc_text = str(row[f"llama_{aspect}"]).strip()
            source_llm = "llama"
        else:
            # Fallback
            for opt in [f"llama_{aspect}", f"gemma_{aspect}"]:
                if opt in row and pd.notna(row[opt]):
                    desc_text = str(row[opt]).strip()
                    break
            source_llm = "fallback"

        if not desc_text:
            desc_text = f"The {aspect.lower()} of this image is typical of AI generation."

        target_answer = f"{aspect}: {desc_text}"

        return {
            "image": image,
            "image_name": img_name,
            "gt_score": gt_score,
            "aspect": aspect,
            "question": question,
            "target_answer": target_answer,
            "source_llm": source_llm,
        }


def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    gt_scores = torch.stack([b["gt_score"] for b in batch], dim=0)
    questions = [b["question"] for b in batch]
    target_answers = [b["target_answer"] for b in batch]
    image_names = [b["image_name"] for b in batch]
    aspects = [b["aspect"] for b in batch]

    return {
        "images": images,
        "gt_scores": gt_scores,
        "questions": questions,
        "target_answers": target_answers,
        "image_names": image_names,
        "aspects": aspects,
    }


# ─────────────────────────────────────────────────────────────
# 3. BRANCH 1: MULTI-HEAD ATTENTIVE QUERY POOLING & REGRESSOR
# ─────────────────────────────────────────────────────────────
class MultiHeadAttentivePooling(nn.Module):
    """
    Learns dynamic attention weights across the 32 Q-Former queries.
    Combines Attentive Pool + Mean Pool + Std Pool -> [B, 3 * 768 = 2304].
    """
    def __init__(self, query_dim=768, hidden_dim=256):
        super().__init__()
        self.attn_net = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1, bias=False)
        )

    def forward(self, queries):
        # queries: [B, 32, 768]
        attn_logits = self.attn_net(queries)                  # [B, 32, 1]
        attn_weights = F.softmax(attn_logits, dim=1)           # [B, 32, 1]
        h_att = torch.sum(attn_weights * queries, dim=1)      # [B, 768]

        h_mean = queries.mean(dim=1)                          # [B, 768]
        h_std = queries.std(dim=1)                            # [B, 768]

        h_pooled = torch.cat([h_att, h_mean, h_std], dim=-1)   # [B, 2304]
        return h_pooled, attn_weights.squeeze(-1)


class IQARegressor(nn.Module):
    """
    High-capacity MLP regressor with LayerNorm and Dropout for robust score prediction.
    """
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


class PairwiseRankingLoss(nn.Module):
    """
    Directly optimizes monotonic rank ordering for higher SRCC.
    """
    def __init__(self, margin=0.05):
        super().__init__()
        self.margin = margin

    def forward(self, preds, targets):
        # preds, targets: [B]
        diff_targets = targets.unsqueeze(1) - targets.unsqueeze(0)  # [B, B]
        diff_preds = preds.unsqueeze(1) - preds.unsqueeze(0)        # [B, B]

        # Target sign: +1 if i > j, -1 if i < j, 0 if equal
        target_sign = torch.sign(diff_targets)
        mask = (target_sign != 0).float()

        # Margin ranking loss: max(0, -sign(y_i - y_j)*(pred_i - pred_j) + margin)
        loss_matrix = F.relu(-target_sign * diff_preds + self.margin) * mask
        num_pairs = mask.sum()

        if num_pairs > 0:
            return loss_matrix.sum() / num_pairs
        return torch.tensor(0.0, device=preds.device)


# ─────────────────────────────────────────────────────────────
# 4. BRANCH 2: Q-FORMER TO 2B DECODER (LoRA)
# ─────────────────────────────────────────────────────────────
class QFormerToLMProjection(nn.Module):
    """
    Projects 32 Q-Former visual queries [B, 32, 768] -> [B, 32, D_llm].
    """
    def __init__(self, qformer_dim=768, lm_dim=1536):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(qformer_dim, lm_dim),
            nn.LayerNorm(lm_dim)
        )
        nn.init.xavier_uniform_(self.proj[0].weight)

    def forward(self, qformer_tokens):
        return self.proj(qformer_tokens)


# ─────────────────────────────────────────────────────────────
# 5. FULL DUAL-TASK FOUNDATION MODEL WRAPPER
# ─────────────────────────────────────────────────────────────
class QFormerDualHeadModel(nn.Module):
    def __init__(self, device, decoder_id="Qwen/Qwen2.5-1.5B-Instruct", lora_r=16, lora_alpha=32):
        super().__init__()
        self.device = device

        # 1. Load BLIP-2 Q-Former
        print("Loading BLIP-2 Q-Former feature extractor...")
        blip2_model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=False,
            device=device,
        )
        self.qformer = blip2_model.to(device)

        # Freeze ViT encoder (EVA-CLIP)
        for param in self.qformer.visual_encoder.parameters():
            param.requires_grad = False
        for param in self.qformer.ln_vision.parameters():
            param.requires_grad = False
        print("✓ EVA-CLIP ViT-g encoder frozen.")

        # 2. Branch 1: Attentive Pooling & IQA Regressor
        self.pooler = MultiHeadAttentivePooling(query_dim=768, hidden_dim=256).to(device)
        self.regressor = IQARegressor(input_dim=2304, hidden_dim=512).to(device)

        # 3. Branch 2: 2B Decoder with LoRA
        print(f"Loading 2B Decoder: {decoder_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(decoder_id, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"

        base_decoder = AutoModelForCausalLM.from_pretrained(
            decoder_id,
            torch_dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.device_count() > 1 else None,
            trust_remote_code=True
        )
        if torch.cuda.device_count() <= 1:
            base_decoder = base_decoder.to(device)

        lm_hidden_dim = base_decoder.config.hidden_size
        print(f"Decoder Hidden Size: {lm_hidden_dim}")

        # Soft Prompt Projector: 768 -> lm_hidden_dim
        self.proj = QFormerToLMProjection(qformer_dim=768, lm_dim=lm_hidden_dim).to(device)

        # Apply LoRA to Decoder
        if HAS_PEFT:
            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type=TaskType.CAUSAL_LM
            )
            self.decoder = get_peft_model(base_decoder, lora_config)
            self.decoder.print_trainable_parameters()
        else:
            print("Warning: PEFT not found, freezing base decoder embeddings and keeping attention trainable.")
            self.decoder = base_decoder
            for p in self.decoder.model.embed_tokens.parameters():
                p.requires_grad = False

    def forward_qformer(self, images):
        """Extracts 32 visual queries from frozen ViT through trainable Q-Former."""
        B = images.size(0)
        with torch.no_grad():
            with self.qformer.maybe_autocast():
                image_embeds = self.qformer.ln_vision(self.qformer.visual_encoder(images))
            image_embeds = image_embeds.float()
            image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long, device=self.device)

        query_tokens = self.qformer.query_tokens.expand(B, -1, -1)

        # Cross-attend queries to visual patches
        query_output = self.qformer.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        mm_query_embeds = query_output.last_hidden_state[:, : query_tokens.size(1), :]  # [B, 32, 768]
        return mm_query_embeds

    def compute_iqa_score(self, mm_query_embeds):
        """Branch 1: Attentive Pooling -> Quality Score Prediction."""
        h_pooled, attn_weights = self.pooler(mm_query_embeds)
        pred_scores = self.regressor(h_pooled)
        return pred_scores, attn_weights

    def compute_lm_loss(self, mm_query_embeds, questions, target_answers):
        """Branch 2: Soft Prompt Proj -> 2B Decoder (LoRA) Autoregressive Loss."""
        B, N_vis, _ = mm_query_embeds.shape

        # 1. Project visual queries to soft prompts: [B, 32, D_llm]
        soft_prompts = self.proj(mm_query_embeds).bfloat16()

        # 2. Format Chat Template for each item: [Prompt] + [Answer]
        prompt_texts = []
        full_texts = []
        for q, a in zip(questions, target_answers):
            p_text = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
            full_text = f"{p_text}{a}<|im_end|>"
            prompt_texts.append(p_text)
            full_texts.append(full_text)

        # Tokenize prompt only (to get length for label masking)
        prompt_enc = self.tokenizer(prompt_texts, add_special_tokens=False)
        full_enc = self.tokenizer(full_texts, padding=True, truncation=True, max_length=256, return_tensors="pt").to(self.device)

        input_ids = full_enc.input_ids
        attention_mask = full_enc.attention_mask

        # Text embeddings from decoder's token embedder
        embed_tokens_fn = self.decoder.get_input_embeddings()
        text_embeds = embed_tokens_fn(input_ids)  # [B, L_text, D_llm]

        # Prepend 32 soft prompt visual tokens
        inputs_embeds = torch.cat([soft_prompts, text_embeds], dim=1)  # [B, 32 + L_text, D_llm]

        # Full attention mask (all 32 visual tokens are valid 1s)
        visual_mask = torch.ones(B, N_vis, dtype=torch.long, device=self.device)
        full_attn_mask = torch.cat([visual_mask, attention_mask], dim=1)

        # Build labels with masking (-100 for visual soft prompts and user question tokens)
        labels = input_ids.clone()
        for idx in range(B):
            prompt_len = len(prompt_enc["input_ids"][idx])
            labels[idx, :prompt_len] = -100  # Mask out user prompt tokens
        labels[attention_mask == 0] = -100   # Mask out padding tokens

        # Prepend -100 for the 32 visual queries
        soft_labels = torch.full((B, N_vis), -100, dtype=torch.long, device=self.device)
        full_labels = torch.cat([soft_labels, labels], dim=1)

        # Decoder forward pass
        outputs = self.decoder(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attn_mask,
            labels=full_labels,
            return_dict=True,
        )

        return outputs.loss


# ─────────────────────────────────────────────────────────────
# 6. TRAINING & EVALUATION PIPELINE
# ─────────────────────────────────────────────────────────────
def parse_args():
    parser = argparse.ArgumentParser(description="Train Q-Former + 2B Decoder with LoRA & Attentive IQA Regressor")
    parser.add_argument("--img_root", type=str, default="/home/ovais/EvalMi-50K/AIGI2025", help="Path to images directory")
    parser.add_argument("--orig_csv", type=str, default="/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1.csv")
    parser.add_argument("--llama_desc_csv", type=str, default="/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_Llama-3.2-11B-Vision-Instruct.csv")
    parser.add_argument("--gemma_desc_csv", type=str, default="/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_4desc/evalmi_train_4desc_gemma-3-12b-it.csv")
    parser.add_argument("--decoder_id", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    
    # Hyperparameters
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate for heads and LoRA")
    parser.add_argument("--lr_qformer", type=float, default=5e-5, help="Learning rate for Q-Former")
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["cosine", "warmup_cosine", "constant"], help="LR scheduler: 'cosine' starts at full high LR immediately without zero-warmup delay")
    parser.add_argument("--warmup_steps", type=int, default=0, help="Number of warmup steps (0 = start at full LR immediately)")
    parser.add_argument("--min_lr", type=float, default=1e-6, help="Minimum LR at end of cosine decay")
    parser.add_argument("--lambda_lm", type=float, default=1.0, help="Weight for LM loss")
    parser.add_argument("--lambda_rank", type=float, default=0.5, help="Weight for IQA ranking loss")
    
    # WandB
    parser.add_argument("--wandb", action="store_true", help="Enable WandB logging")
    parser.add_argument("--project", type=str, default="QFormer-LoRA-2B-IQA")
    parser.add_argument("--run_name", type=str, default="dual_head_attentive_qwen1.5b")
    parser.add_argument("--save_dir", type=str, default="/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Initialize WandB
    if args.wandb:
        if HAS_WANDB:
            wandb.init(
                project=args.project,
                name=args.run_name,
                config=vars(args)
            )
            print(f"✓ WandB initialized: {args.project} / {args.run_name}")
        else:
            print("Warning: wandb library not installed, disabling WandB tracking.")
            args.wandb = False

    # 2. Build Dataset & Split (80/20 train/val)
    full_dataset = DualLLMQualityDataset(
        img_root=args.img_root,
        orig_csv=args.orig_csv,
        llama_desc_csv=args.llama_desc_csv,
        gemma_desc_csv=args.gemma_desc_csv,
        is_train=True,
    )

    total_len = len(full_dataset)
    train_size = int(0.85 * total_len)
    val_size = total_len - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4, collate_fn=collate_fn, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4, collate_fn=collate_fn, pin_memory=True)
    print(f"Dataset split: Train = {len(train_dataset)} | Val = {len(val_dataset)}")

    # 3. Instantiate Dual-Head Model
    model = QFormerDualHeadModel(device=device, decoder_id=args.decoder_id)

    # Losses
    mse_criterion = nn.MSELoss()
    rank_criterion = PairwiseRankingLoss(margin=0.05)

    # 4. Parameter Groups & Optimizer
    # Lower learning rate for pre-trained Q-Former, standard for fresh heads & LoRA
    optimizer_grouped_parameters = [
        {
            "params": [p for p in model.qformer.Qformer.parameters() if p.requires_grad],
            "lr": args.lr_qformer,
        },
        {
            "params": list(model.pooler.parameters()) + list(model.regressor.parameters()) + list(model.proj.parameters()),
            "lr": args.lr,
        },
        {
            "params": [p for p in model.decoder.parameters() if p.requires_grad],
            "lr": args.lr,
        }
    ]

    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, weight_decay=1e-4)
    total_steps = (len(train_loader) // args.grad_accum) * args.epochs
    if args.scheduler == "cosine" or args.warmup_steps == 0:
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.min_lr)
        print(f"✓ Starting at full high LR immediately: Heads/LoRA = {args.lr:.1e} | Q-Former = {args.lr_qformer:.1e} (CosineAnnealingLR down to {args.min_lr:.1e})")
    elif args.scheduler == "constant":
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
        print(f"✓ Constant LR: Heads/LoRA = {args.lr:.1e} | Q-Former = {args.lr_qformer:.1e}")
    else:
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=args.warmup_steps, num_training_steps=total_steps)
        print(f"✓ Warmup Cosine: {args.warmup_steps} warmup steps to peak LR = {args.lr:.1e}")

    os.makedirs(args.save_dir, exist_ok=True)
    best_srcc = -1.0

    print(f"\n=== Starting Training: {args.epochs} Epochs | Effective BS = {args.batch_size * args.grad_accum} ===")

    for epoch in range(args.epochs):
        model.train()
        total_mse, total_rank, total_lm, total_loss_accum = 0.0, 0.0, 0.0, 0.0
        optimizer.zero_grad()

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Train]")
        for step, batch in enumerate(pbar):
            images = batch["images"].to(device, non_blocking=True)
            gt_scores = batch["gt_scores"].to(device, non_blocking=True)
            questions = batch["questions"]
            target_answers = batch["target_answers"]

            # 1. Forward Q-Former
            mm_query_embeds = model.forward_qformer(images)

            # 2. Branch 1: IQA Prediction & Loss
            pred_scores, _ = model.compute_iqa_score(mm_query_embeds)
            loss_mse = mse_criterion(pred_scores, gt_scores)
            loss_rank = rank_criterion(pred_scores, gt_scores)
            loss_iqa = loss_mse + args.lambda_rank * loss_rank

            # 3. Branch 2: Grounded 2B Decoder LM Loss
            loss_lm = model.compute_lm_loss(mm_query_embeds, questions, target_answers)

            # Combined Objective
            batch_loss = (loss_iqa + args.lambda_lm * loss_lm) / args.grad_accum
            batch_loss.backward()

            total_mse += loss_mse.item()
            total_rank += loss_rank.item()
            total_lm += loss_lm.item()
            total_loss_accum += (loss_iqa + args.lambda_lm * loss_lm).item()

            if (step + 1) % args.grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            pbar.set_postfix({
                "mse": f"{total_mse / (step + 1):.4f}",
                "rank": f"{total_rank / (step + 1):.4f}",
                "lm": f"{total_lm / (step + 1):.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.1e}"
            })

            if args.wandb and step % 10 == 0:
                wandb.log({
                    "train/step_iqa_mse": loss_mse.item(),
                    "train/step_iqa_rank": loss_rank.item(),
                    "train/step_lm_loss": loss_lm.item(),
                    "train/step_total_loss": (loss_iqa + args.lambda_lm * loss_lm).item(),
                    "train/lr": scheduler.get_last_lr()[0],
                    "epoch": epoch + 1,
                })

        # ─── Validation ───
        model.eval()
        val_preds, val_gts = [], []
        val_lm_loss = 0.0

        with torch.no_grad():
            for val_batch in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [Val]"):
                v_images = val_batch["images"].to(device, non_blocking=True)
                v_gts = val_batch["gt_scores"].to(device, non_blocking=True)
                v_q = val_batch["questions"]
                v_ans = val_batch["target_answers"]

                v_queries = model.forward_qformer(v_images)
                v_preds, _ = model.compute_iqa_score(v_queries)
                v_lm = model.compute_lm_loss(v_queries, v_q, v_ans)

                val_preds.extend(v_preds.cpu().tolist())
                val_gts.extend(v_gts.cpu().tolist())
                val_lm_loss += v_lm.item()

        val_srcc, val_plcc = compute_srcc_plcc(val_preds, val_gts)
        val_mse = np.mean((np.array(val_preds) - np.array(val_gts))**2)
        avg_val_lm = val_lm_loss / len(val_loader)

        print(f"\n[Epoch {epoch+1} Results] SRCC: {val_srcc:.4f} | PLCC: {val_plcc:.4f} | MSE: {val_mse:.4f} | Val LM Loss: {avg_val_lm:.4f}")

        if args.wandb:
            wandb.log({
                "val/srcc": val_srcc,
                "val/plcc": val_plcc,
                "val/mse": val_mse,
                "val/lm_loss": avg_val_lm,
                "epoch": epoch + 1
            })

        # Save Best Model Checkpoint
        if val_srcc > best_srcc:
            best_srcc = val_srcc
            save_path = os.path.join(args.save_dir, "best_qformer_lora_2b.pt")
            torch.save({
                "epoch": epoch + 1,
                "best_srcc": best_srcc,
                "best_plcc": val_plcc,
                "pooler": model.pooler.state_dict(),
                "regressor": model.regressor.state_dict(),
                "proj": model.proj.state_dict(),
                "qformer": model.qformer.Qformer.state_dict(),
                "lora_decoder": model.decoder.state_dict(),
            }, save_path)
            print(f"★ New Best Model Saved to {save_path} (SRCC = {best_srcc:.4f})")

    if args.wandb:
        wandb.finish()
    print("\n✓ Training Complete!")


if __name__ == "__main__":
    main()
