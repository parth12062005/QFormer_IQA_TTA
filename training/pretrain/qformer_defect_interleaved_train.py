#### Script: QFormer with Interleaved Defect Cross-Attention
#### Architecture: Even CA layers (0,2,4) attend to ViT patches (standard)
####              Odd CA layers (1,3,5) attend to visually-grounded defect tokens
####              DefectGrounder runs once: defects cross-attend to ViT → grounded defects
import os
import copy
import time
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from lavis.models import load_model_and_preprocess

# -----------------------------
# 1) SEED
# -----------------------------
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

SEED = 42
set_seed(SEED)

# -----------------------------
# 2) METRICS (SRCC)
# -----------------------------
def rankdata_numpy(a):
    a = np.asarray(a)
    sorter = np.argsort(a)
    inv = np.empty_like(sorter)
    inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]
    obs = np.concatenate(([True], a_sorted[1:] != a_sorted[:-1]))
    dense_rank = np.cumsum(obs)
    counts = np.bincount(dense_rank)
    cumulative = np.cumsum(counts)
    ranks = (cumulative[dense_rank] + cumulative[dense_rank - 1] + 1) / 2.0
    return ranks[inv]

def spearmanr_numpy(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    assert x.shape == y.shape
    rx = rankdata_numpy(x)
    ry = rankdata_numpy(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(np.sum(rx**2) * np.sum(ry**2))
    if denom == 0:
        return np.nan
    return np.sum(rx * ry) / denom

# -----------------------------
# 3) DATASET + COLLATE
# -----------------------------
class QFormerQualityDataset(Dataset):
    def __init__(self, img_root, csv_path, embeddings_path, image_tf=None, 
                 img_col="image_name", prompt_col="prompt", desc_col="gen_answer", score_col="gt_score",
                 sample_n=None, head_n=None):
        self.df = pd.read_csv(csv_path)
        self.df.columns = self.df.columns.str.strip()
        
        if score_col in self.df.columns:
            self.df = self.df.dropna(subset=[score_col]).reset_index(drop=True)
            
        if sample_n is not None and len(self.df) > sample_n:
            self.df = self.df.sample(n=sample_n, random_state=SEED).reset_index(drop=True)
        if head_n is not None and len(self.df) > head_n:
            self.df = self.df.head(head_n).reset_index(drop=True)
            
        if prompt_col in self.df.columns:
            self.df[prompt_col] = self.df[prompt_col].fillna("")
        else:
            self.df[prompt_col] = ""
            
        if desc_col in self.df.columns:
            self.df[desc_col] = self.df[desc_col].fillna("")
        else:
            self.df[desc_col] = ""
            
        self.img_root = img_root
        self.img_col = img_col
        self.prompt_col = prompt_col
        self.desc_col = desc_col
        self.score_col = score_col
        
        print(f"Loading embeddings from {embeddings_path}...")
        self.defect_embeddings = torch.load(embeddings_path, map_location='cpu')

        if image_tf is None:
            self.image_tf = transforms.Compose([
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.48145466, 0.4578275, 0.40821073),
                    std=(0.26862954, 0.26130258, 0.27577711),
                ),
            ])
        else:
            self.image_tf = image_tf

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row[self.img_col])

        image_path = os.path.join(self.img_root, img_name)
        if not os.path.exists(image_path):
            fallback = os.path.join(self.img_root, os.path.basename(img_name))
            if os.path.exists(fallback):
                image_path = fallback
            else:
                for sub in ['train', 'val', 'test']:
                    sub_fallback = os.path.join(self.img_root, sub, os.path.basename(img_name))
                    if os.path.exists(sub_fallback):
                        image_path = sub_fallback
                        break

        image = Image.open(image_path).convert("RGB")
        image = self.image_tf(image)

        prompt = str(row[self.prompt_col])
        desc   = str(row[self.desc_col])
        gt     = torch.tensor(float(row[self.score_col]), dtype=torch.float32) if self.score_col in self.df.columns else torch.tensor(0.0)

        defect_embed = self.defect_embeddings.get(img_name, torch.zeros(5, 768))

        return {
            "image": image,
            "prompt": prompt,
            "description": desc,
            "image_name": img_name,
            "gt_score": gt,
            "defect_embeds": defect_embed
        }

def collate_fn(batch):
    images = torch.stack([b["image"] for b in batch], dim=0)
    prompts = [b["prompt"] for b in batch]
    descs = [b["description"] for b in batch]
    image_names = [b["image_name"] for b in batch]
    gt_scores = torch.stack([b["gt_score"] for b in batch], dim=0)
    defect_embeds = torch.stack([b["defect_embeds"] for b in batch], dim=0)
    
    return {
        "images": images,
        "prompts": prompts,
        "descs": descs,
        "image_names": image_names,
        "gt_scores": gt_scores,
        "defect_embeds": defect_embeds
    }

# ---------------------------------------------------------------
# 4) ARCHITECTURE: Interleaved Cross-Attention
# ---------------------------------------------------------------
# Q-Former has 6 cross-attention layers (indices 0-5).
# EVEN layers (0, 2, 4): standard cross-attention to ViT patches
# ODD layers (1, 3, 5):  cross-attention to grounded defect tokens
#
# DefectGrounder: runs once per forward pass
#   defect_embeds(768) cross-attend to ViT(1408) → grounded(768) → proj to 1408
# ---------------------------------------------------------------

class DefectGrounder(nn.Module):
    """Grounds defect embeddings in ViT patch features. Runs once per forward."""
    def __init__(self, hidden_dim=768, vit_dim=1408, num_heads=8):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.k_proj = nn.Linear(vit_dim, hidden_dim)
        self.v_proj = nn.Linear(vit_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, vit_dim)
        self.ln_in = nn.LayerNorm(hidden_dim)
        self.ln_out = nn.LayerNorm(vit_dim)

    def forward(self, defect_embeds, vit_patches):
        # defect_embeds: [B, 5, 768], vit_patches: [B, 257, 1408]
        q = self.ln_in(defect_embeds)
        k = self.k_proj(vit_patches)
        v = self.v_proj(vit_patches)
        grounded, _ = self.cross_attn(q, k, v)  # [B, 5, 768]
        grounded = grounded + defect_embeds      # residual
        return self.ln_out(self.out_proj(grounded))  # [B, 5, 1408]


class InterleavedDefectCA(nn.Module):
    """Wraps a QFormer cross-attention layer to attend to grounded defects instead of ViT."""
    def __init__(self, original_cross_attn):
        super().__init__()
        self.original_ca = original_cross_attn

    def forward(self, hidden_states, attention_mask=None, head_mask=None,
                encoder_hidden_states=None, encoder_attention_mask=None,
                output_attentions=False):
        grounded = getattr(self, "_grounded_defects", None)  # [B, 5, 1408]
        grounded_mask = getattr(self, "_grounded_mask", None)

        if grounded is not None:
            # Swap: attend to grounded defects instead of ViT patches
            return self.original_ca(
                hidden_states, attention_mask, head_mask,
                grounded, grounded_mask, output_attentions)
        else:
            # Fallback (text-only pass): standard behavior
            return self.original_ca(
                hidden_states, attention_mask, head_mask,
                encoder_hidden_states, encoder_attention_mask, output_attentions)


# -----------------------------
# 5) DEVICE & MODELS
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

class Regressor(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, output_dim))
    def forward(self, x): return self.layer(x)


class QformerWrapper(nn.Module):
    def __init__(self, device, is_eval=False):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor", model_type="pretrain",
            is_eval=is_eval, device=device)
        self.model = model.to(device)
        self.device = device

        # Shared grounder module
        self.defect_grounder = DefectGrounder(hidden_dim=768, vit_dim=1408).to(device)

        # Inject interleaved CA: only modify ODD cross-attention layers
        self.interleaved_layers = nn.ModuleList()
        ca_idx = 0
        for layer in self.model.Qformer.bert.encoder.layer:
            if hasattr(layer, 'crossattention'):
                if ca_idx % 2 == 1:  # ODD: defect layers
                    layer.crossattention = InterleavedDefectCA(layer.crossattention)
                    self.interleaved_layers.append(layer.crossattention)
                ca_idx += 1

        print(f"Interleaved: {ca_idx} total CA layers, {len(self.interleaved_layers)} replaced (odd indices)")

    def forward(self, images, prompts, descs, defect_embeds):
        B = images.size(0)
        images = images.to(self.device)
        defect_embeds = defect_embeds.to(self.device).float()

        # (1) Frozen ViT
        with torch.no_grad():
            with self.model.maybe_autocast():
                image_embeds_frozen = self.model.ln_vision(self.model.visual_encoder(images))
            image_embeds_frozen = image_embeds_frozen.float()
            image_atts = torch.ones(image_embeds_frozen.size()[:-1], dtype=torch.long, device=self.device)

        # (2) Ground defects in ViT features (runs once)
        grounded_defects = self.defect_grounder(defect_embeds, image_embeds_frozen)  # [B,5,1408]
        grounded_mask = torch.ones(B, 1, 1, grounded_defects.size(1),
                                   dtype=self.model.Qformer.dtype, device=self.device)
        grounded_mask = (1.0 - grounded_mask) * -10000.0  # all attend

        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        # --- Text-only pass (clear interleaved layers) ---
        for layer in self.interleaved_layers:
            layer._grounded_defects = None
            layer._grounded_mask = None

        text_desc = self.model.tokenizer(
            descs, return_tensors="pt", padding=True, truncation=True).to(self.device)
        text_out = self.model.Qformer.bert(
            text_desc.input_ids, attention_mask=text_desc.attention_mask, return_dict=True)
        text_cls = text_out.last_hidden_state[:, 0, :]
        text_feats = self.model.text_proj(text_cls)

        # --- Multimodal pass (set grounded defects for odd layers) ---
        for layer in self.interleaved_layers:
            layer._grounded_defects = grounded_defects
            layer._grounded_mask = grounded_mask

        text_prompt = self.model.tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        query_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=self.device)
        mm_attention_mask = torch.cat([query_atts, text_prompt.attention_mask], dim=1)

        mm_out = self.model.Qformer.bert(
            text_prompt.input_ids, query_embeds=query_tokens,
            attention_mask=mm_attention_mask,
            encoder_hidden_states=image_embeds_frozen,
            encoder_attention_mask=image_atts,
            return_dict=True)

        # Clean up
        for layer in self.interleaved_layers:
            layer._grounded_defects = None
            layer._grounded_mask = None

        mm_query_embeds = mm_out.last_hidden_state[:, :query_tokens.size(1), :]
        mm_mean = mm_query_embeds.mean(dim=1)
        return text_feats.float(), mm_mean.float()

# -----------------------------
# 6) MAIN
# -----------------------------
def main():
    print("STARTING QFORMER INTERLEAVED DEFECT CROSS-ATTN PRETRAINING (defects-only 11k)")

    EVALMI_IMG_ROOT = "/home/ovais/EvalMi-50K/AIGI2025"
    CSV_DIR = "/home/ovais/QFormer_IQA_TTA/distortion_viewer_100"
    EMBED_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/defect_embeddings"
    
    train_dataset = QFormerQualityDataset(
        csv_path=f"{CSV_DIR}/evalmi_42k_grounded_train.csv",
        embeddings_path=f"{EMBED_DIR}/evalmi_full_vlm_defects_embeddings.pt",
        img_root=EVALMI_IMG_ROOT,
        sample_n=None
    )
    train_dataloader = DataLoader(train_dataset, batch_size=8, shuffle=True, collate_fn=collate_fn)

    val_dataset = QFormerQualityDataset(
        csv_path=f"{CSV_DIR}/evalmi_42k_grounded_val.csv",
        embeddings_path=f"{EMBED_DIR}/evalmi_full_vlm_defects_embeddings.pt",
        img_root=EVALMI_IMG_ROOT,
        sample_n=None
    )
    val_dataloader = DataLoader(val_dataset, batch_size=8, shuffle=False, collate_fn=collate_fn)

    # Initialize model
    qformer = QformerWrapper(device=device, is_eval=False).to(device)
    TEXT_DIM = qformer.model.text_proj.out_features if hasattr(qformer.model.text_proj, "out_features") else 256
    regressor_mm = Regressor(input_dim=768, hidden_dim=256, output_dim=1).to(device)
    regressor_text = Regressor(input_dim=TEXT_DIM, hidden_dim=128, output_dim=1).to(device)

    # Freeze vision encoder
    for p in qformer.model.parameters():
        p.requires_grad = False
        
    # Unfreeze QFormer (includes injected grounded cross-attn layers)
    qformer.model.query_tokens.requires_grad = True
    for p in qformer.model.Qformer.parameters():
        p.requires_grad = True
    for p in qformer.model.text_proj.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(
        [p for p in qformer.parameters() if p.requires_grad]
        + list(regressor_mm.parameters())
        + list(regressor_text.parameters()),
        lr=1e-4,
    )
    # Add LR Scheduler based on validation SRCC
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    
    reg_criterion = nn.MSELoss()

    OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/evalmi_42k_defect_interleaved"
    os.makedirs(OUT_DIR, exist_ok=True)
    checkpoint_path = os.path.join(OUT_DIR, "evalmi_42k_qf_defect_interleaved_best.pth")

    best_srcc = -1.0
    NUM_EPOCHS = 15
    epoch_times = []

    for epoch in range(NUM_EPOCHS):
        epoch_start = time.time()

        qformer.train()
        regressor_mm.train()
        regressor_text.train()
        
        total_loss = 0.0
        pbar = tqdm(train_dataloader, total=len(train_dataloader),
                    desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]")
        for step, batch in enumerate(pbar):
            images = batch["images"].to(device)
            prompts = batch["prompts"]
            descs = batch["descs"]
            defect_embeds = batch["defect_embeds"].to(device)
            gt_scores = batch["gt_scores"].to(device)

            optimizer.zero_grad()
            text_feat, mm_mean = qformer(images, prompts, descs, defect_embeds)
            
            pred_mm = regressor_mm(mm_mean).squeeze(-1)
            pred_text = regressor_text(text_feat).squeeze(-1)
            loss = reg_criterion(pred_mm, gt_scores) + reg_criterion(pred_text, gt_scores)
            
            loss.backward()
            optimizer.step()
            
            total_loss += float(loss.detach().item())
            avg_loss = total_loss / (step + 1)
            pbar.set_postfix(loss=f"{float(loss):.4f}", avg_loss=f"{avg_loss:.4f}", lr=f"{optimizer.param_groups[0]['lr']:.1e}")

        train_loss = total_loss / max(1, len(train_dataloader))

        # Eval
        qformer.eval()
        regressor_mm.eval()
        regressor_text.eval()
        
        pred_mm_list, gt_list = [], []
        with torch.no_grad():
            for batch in tqdm(val_dataloader, total=len(val_dataloader), desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Val]"):
                images = batch["images"].to(device, non_blocking=True)
                prompts = batch["prompts"]
                descs = batch["descs"]
                defect_embeds = batch["defect_embeds"].to(device, non_blocking=True)
                gt_scores = batch["gt_scores"].to(device, non_blocking=True)

                _, mm_mean = qformer(images, prompts, descs, defect_embeds)
                pred_mm = regressor_mm(mm_mean).squeeze(-1)
                
                pred_mm_list.append(pred_mm.detach().cpu())
                gt_list.append(gt_scores.detach().cpu())

        pred_mm_scores = torch.cat(pred_mm_list, dim=0).numpy()
        gt_scores = torch.cat(gt_list, dim=0).numpy()
        val_srcc = spearmanr_numpy(pred_mm_scores, gt_scores)

        epoch_elapsed = time.time() - epoch_start
        epoch_times.append(epoch_elapsed)
        eta_seconds = (sum(epoch_times) / len(epoch_times)) * (NUM_EPOCHS - (epoch + 1))

        improved = ""
        if val_srcc > best_srcc:
            best_srcc = val_srcc
            improved = " \u2605 NEW BEST"
            torch.save(
                {
                    "qformer.Qformer": qformer.model.Qformer.state_dict(),
                    "query_tokens": qformer.model.query_tokens.detach().cpu(),
                    "defect_grounder": qformer.defect_grounder.state_dict(),
                    "interleaved_layers": qformer.interleaved_layers.state_dict(),
                    "regressor_mm": regressor_mm.state_dict(),
                    "regressor_text": regressor_text.state_dict(),
                    "text_proj": qformer.model.text_proj.state_dict(),
                },
                checkpoint_path,
            )

        scheduler.step(val_srcc)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"\n{'='*60}")
        print(f"  Epoch {epoch+1}/{NUM_EPOCHS}  |  {NUM_EPOCHS - (epoch + 1)} epochs left{improved}")
        print(f"{chr(9472)*60}")
        print(f"  Train Loss      : {train_loss:.6f}")
        print(f"  Val SRCC         : {val_srcc:.4f}")
        print(f"  Best Val SRCC    : {best_srcc:.4f}")
        print(f"  Learning Rate    : {current_lr:.2e}")
        print(f"{chr(9472)*60}")
        print(f"  Epoch Time       : {epoch_elapsed/60:.1f} min")
        print(f"  ETA              : {eta_seconds/60:.1f} min ({eta_seconds/3600:.1f} hr)")
        print(f"{'='*60}\n")

    print("\nTraining complete! Proceeding to benchmark...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    qformer.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    qformer.model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
    qformer.defect_grounder.load_state_dict(ckpt["defect_grounder"])
    qformer.interleaved_layers.load_state_dict(ckpt["interleaved_layers"])
    regressor_mm.load_state_dict(ckpt["regressor_mm"])
    
    qformer.eval()
    regressor_mm.eval()
    
    SPLIT_BASE = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important_split_files/important split files"
    DATASET_BASE = "/home/ovais/QFormer_IQA_TTA/dataset"

    CROSS_DATASETS = [
        {"name": "Q-Eval", "csv": f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_clean.csv", "img_root": f"{DATASET_BASE}/Q-Eval-100K"},
        {"name": "A20K", "csv": f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_clean.csv", "img_root": f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"},
        {"name": "AGHIQA", "csv": f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv", "img_root": "/home/ovais/QFormer_IQA_TTA/dataset/AGHIQA/images"}
    ]
    
    # NOTE: Test embeddings may not cover all test images.
    # Missing images fall back to torch.zeros(5, 768), so defect grounding is inactive for those.
    # This is fine for model comparison since all defect-based models share this limitation.
    test_embed_path = f"{EMBED_DIR}/multi_dataset_vlm_defects_2000_embeddings.pt"

    for ds in CROSS_DATASETS:
        if not os.path.exists(ds['csv']):
            print(f"Warning: {ds['csv']} not found. Skipping {ds['name']}.")
            continue
        test_ds = QFormerQualityDataset(
            csv_path=ds['csv'],
            embeddings_path=test_embed_path,
            img_root=ds['img_root'],
            head_n=1500
        )
        test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=collate_fn)
        
        pred_mm_list, gt_list = [], []
        with torch.no_grad():
            for batch in tqdm(test_loader, desc=f"Testing {ds['name']}"):
                images = batch["images"].to(device)
                prompts = batch["prompts"]
                descs = batch["descs"]
                defect_embeds = batch["defect_embeds"].to(device)
                gt_scores = batch["gt_scores"].to(device)

                _, mm_mean = qformer(images, prompts, descs, defect_embeds)
                pred_mm = regressor_mm(mm_mean).squeeze(-1)
                
                pred_mm_list.append(pred_mm.detach().cpu())
                gt_list.append(gt_scores.detach().cpu())
                
        pred_mm_scores = torch.cat(pred_mm_list, dim=0).numpy()
        gt_scores = torch.cat(gt_list, dim=0).numpy()
        test_srcc = spearmanr_numpy(pred_mm_scores, gt_scores)
        print(f"-> {ds['name']} SRCC: {test_srcc:.4f}")

if __name__ == "__main__":
    main()
