#### Q-Former + Desc Regularization + Inverse Split-Layer MHA 4-Aspect Prediction
#### Variant: Technical + Defects at BERT Layer 4 | Aesthetics + Naturalness at BERT Layer 10
# --------------------------------------------------------------------------------------------

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["WANDB_MODE"] = "offline"

import sys, time, json, argparse, numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

import wandb
from lavis.models import load_model_and_preprocess

# ─────────────────────────────────────────────
# CONFIG (100% Identical to qformer_4desc_split_l4_l10.py except Inverted Routing)
# ─────────────────────────────────────────────
TAP_LAYER_LOW   = 4         # BERT Layer 4 for Technical Quality (idx 0) + Generated Defects (idx 3)
TAP_LAYER_HIGH  = 10        # BERT Layer 10 for Aesthetics (idx 1) + Naturalness (idx 2)
LAMBDA_AUX      = 0.5       # Auxiliary cosine loss weight
EVA_CLIP_DIM    = 50
QFORMER_DIM     = 768
BATCH_SIZE      = 8
NUM_EPOCHS      = 10
LR              = 1e-4

_parser = argparse.ArgumentParser()
_parser.add_argument("--seed", type=int, default=42)
_args = _parser.parse_args()
SEED = _args.seed

EMBEDDINGS_PT   = "/home/ovais/xaigd_work/evalmi_10_samples/linear50/evalmi_20k_4desc_linear50_embeddings.pt"
CROSS_EMB_PT    = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_linear50.pt"
CROSS_4DESC_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc"

EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
EVALMI_IMG_ROOT  = "/home/ovais/EvalMi-50K/AIGI2025"

SPLIT_BASE    = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files"
DATASET_BASE  = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"
AGHI_IMG_ROOT = "/home/ovais/dataset_extract/AGHI-QA/images/images"

OUT_DIR = f"/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_inverse_split_l4_l10_seed{SEED}"


# ─────────────────────────────────────────────
# SEED
# ─────────────────────────────────────────────
def set_seed(s):
    import random; random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

set_seed(SEED)


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────
def rankdata_numpy(a):
    a = np.asarray(a); sorter = np.argsort(a)
    inv = np.empty_like(sorter); inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]; obs = np.concatenate(([True], a_sorted[1:] != a_sorted[:-1]))
    dense = np.cumsum(obs); counts = np.bincount(dense); cum = np.cumsum(counts)
    return ((cum[dense] + cum[dense - 1] + 1) / 2.0)[inv]

def spearmanr_numpy(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    rx, ry = rankdata_numpy(x), rankdata_numpy(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt(np.sum(rx**2) * np.sum(ry**2))
    return float(np.sum(rx * ry) / d) if d != 0 else 0.0

def pearsonr_numpy(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    vx, vy = x - x.mean(), y - y.mean()
    d = np.sqrt(np.sum(vx**2) * np.sum(vy**2))
    return float(np.sum(vx * vy) / d) if d != 0 else 0.0


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class QFormerQualityDataset(Dataset):
    def __init__(self, img_root, csv_path=None, df=None, image_tf=None,
                 embeddings_dict=None,
                 img_col="image_name", prompt_col="prompt",
                 desc_col="gen_answer", score_col="gt_score",
                 sample_n=None, head_n=None):
        assert (csv_path is not None) ^ (df is not None)
        self.df = pd.read_csv(csv_path) if csv_path is not None else df.reset_index(drop=True)
        self.df.columns = self.df.columns.str.strip()
        self.df = self.df.dropna(subset=[score_col]).reset_index(drop=True)
        if sample_n and len(self.df) > sample_n:
            self.df = self.df.sample(n=sample_n, random_state=SEED).reset_index(drop=True)
        if head_n and len(self.df) > head_n:
            self.df = self.df.head(head_n).reset_index(drop=True)
        self.df[prompt_col] = self.df[prompt_col].fillna("")
        self.df[desc_col]   = self.df[desc_col].fillna("")
        self.img_root = img_root
        self.img_col, self.prompt_col, self.desc_col, self.score_col = img_col, prompt_col, desc_col, score_col
        self.embeddings_dict = embeddings_dict
        self.skip_pil = False
        self.dummy_img = torch.zeros(3, 224, 224, dtype=torch.float32)

        self.image_tf = image_tf or transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                 std=(0.26862954, 0.26130258, 0.27577711)),
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row[self.img_col])
        if self.skip_pil:
            image = self.dummy_img
        else:
            image_path = os.path.join(self.img_root, img_name)
            if not os.path.exists(image_path):
                fb = os.path.join(self.img_root, os.path.basename(img_name))
                if os.path.exists(fb): image_path = fb
                else:
                    for sub in ['train', 'val', 'test', 'images']:
                        sf = os.path.join(self.img_root, sub, os.path.basename(img_name))
                        if os.path.exists(sf): image_path = sf; break
            image = self.image_tf(Image.open(image_path).convert("RGB"))

        gt = torch.tensor(float(row[self.score_col]), dtype=torch.float32)

        desc_emb = torch.zeros(4, EVA_CLIP_DIM)
        if self.embeddings_dict is not None and img_name in self.embeddings_dict:
            desc_emb = self.embeddings_dict[img_name]

        return {"image": image, "prompt": str(row[self.prompt_col]),
                "description": str(row[self.desc_col]), "image_name": img_name,
                "gt_score": gt, "desc_embeddings": desc_emb}


def collate_fn(batch):
    return {
        "images":          torch.stack([b["image"] for b in batch]),
        "prompts":         [b["prompt"] for b in batch],
        "descs":           [b["description"] for b in batch],
        "image_names":     [b["image_name"] for b in batch],
        "gt_scores":       torch.stack([b["gt_score"] for b in batch]),
        "desc_embeddings": torch.stack([b["desc_embeddings"] for b in batch]),
    }


# ─────────────────────────────────────────────
# MODELS (Basic Dual-Head Regressor + INVERSE Split-Layer MHA Routing)
# ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class Regressor(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))
    def forward(self, x):
        return self.net(x)


class InverseSplitLayerAttentionDescriptionHeads(nn.Module):
    """
    INVERSE MHA Routing across two Q-Former layers:
      - Lower Layer (Layer 4, `inter_low`):
          2 learnable aspect queries + 8-head MHA -> `head_technical` (idx 0), `head_defects` (idx 3)
      - Higher Layer (Layer 10, `inter_high`):
          2 learnable aspect queries + 8-head MHA -> `head_aesthetics` (idx 1), `head_naturalness` (idx 2)
    Returns `[B, 4, 50]` in canonical order: `[0: Technical(L4), 1: Aesthetics(L10), 2: Naturalness(L10), 3: Defects(L4)]`.
    """
    def __init__(self, in_dim=QFORMER_DIM, out_dim=EVA_CLIP_DIM, num_heads=8):
        super().__init__()
        # Lower layer (Layer 4): Technical Quality + Generated Defects
        self.queries_low = nn.Parameter(torch.randn(1, 2, in_dim))
        self.mha_low = nn.MultiheadAttention(embed_dim=in_dim, num_heads=num_heads, batch_first=True)
        self.head_technical   = nn.Linear(in_dim, out_dim)
        self.head_defects     = nn.Linear(in_dim, out_dim)

        # Higher layer (Layer 10): Aesthetics + Naturalness
        self.queries_high = nn.Parameter(torch.randn(1, 2, in_dim))
        self.mha_high = nn.MultiheadAttention(embed_dim=in_dim, num_heads=num_heads, batch_first=True)
        self.head_aesthetics  = nn.Linear(in_dim, out_dim)
        self.head_naturalness = nn.Linear(in_dim, out_dim)

    def forward(self, inter_low, inter_high):
        B = inter_low.size(0)
        # Layer 4 MHA -> Technical Quality, Generated Defects
        q_low = self.queries_low.expand(B, -1, -1)
        attn_low, _ = self.mha_low(query=q_low, key=inter_low, value=inter_low)
        pred_tech = self.head_technical(attn_low[:, 0, :])
        pred_def  = self.head_defects(attn_low[:, 1, :])

        # Layer 10 MHA -> Aesthetics, Naturalness
        q_high = self.queries_high.expand(B, -1, -1)
        attn_high, _ = self.mha_high(query=q_high, key=inter_high, value=inter_high)
        pred_aes = self.head_aesthetics(attn_high[:, 0, :])
        pred_nat = self.head_naturalness(attn_high[:, 1, :])

        # Stack in canonical order: [0: Technical (L4), 1: Aesthetics (L10), 2: Naturalness (L10), 3: Defects (L4)]
        return torch.stack([pred_tech, pred_aes, pred_nat, pred_def], dim=1)  # [B, 4, 50]


class QformerSplitWrapper(nn.Module):
    def __init__(self, device, is_eval=False, tap_low=TAP_LAYER_LOW, tap_high=TAP_LAYER_HIGH):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor", model_type="pretrain",
            is_eval=is_eval, device=device)
        self.model = model.to(device)
        self.device = device
        self.tap_low = tap_low
        self.tap_high = tap_high
        self._inter_low = None
        self._inter_high = None
        self.vit_cache = {}

        self.model.Qformer.bert.encoder.layer[tap_low - 1].register_forward_hook(self._hook_low)
        self.model.Qformer.bert.encoder.layer[tap_high - 1].register_forward_hook(self._hook_high)

    def _hook_low(self, module, inp, out):
        self._inter_low = out[0]

    def _hook_high(self, module, inp, out):
        self._inter_high = out[0]

    def forward(self, images, prompts, descs, image_names=None, use_cache=False):
        B = images.size(0)

        with torch.no_grad():
            if use_cache and image_names is not None and all(nm in self.vit_cache for nm in image_names):
                img_emb = torch.stack([self.vit_cache[nm] for nm in image_names], dim=0).to(self.device, dtype=torch.float32, non_blocking=True)
            else:
                images = images.to(self.device, non_blocking=True)
                with self.model.maybe_autocast():
                    img_emb = self.model.ln_vision(self.model.visual_encoder(images))
                if use_cache and image_names is not None:
                    img_emb_half = img_emb.half().cpu()
                    for i, nm in enumerate(image_names):
                        self.vit_cache[nm] = img_emb_half[i]
                img_emb = img_emb.float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)

        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        # ── Text-only pass (descriptions) ──
        tok_d = self.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True).to(self.device)
        t_out = self.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
        text_feats = self.model.text_proj(t_out.last_hidden_state[:, 0, :])

        # ── Multimodal pass (prompts + image) ──
        tok_p = self.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        q_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=self.device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)

        mm_out = self.model.Qformer.bert(
            tok_p.input_ids, query_embeds=query_tokens, attention_mask=mm_mask,
            encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True)

        nq = query_tokens.size(1)
        mm_q = mm_out.last_hidden_state[:, :nq, :]     # [B, 32, 768]
        mm_mean = mm_q.mean(dim=1)                     # [B, 768]

        inter_low  = self._inter_low[:, :nq, :]        # [B, 32, 768] at Layer 4
        inter_high = self._inter_high[:, :nq, :]       # [B, 32, 768] at Layer 10
        return text_feats.float(), mm_mean.float(), inter_low.float(), inter_high.float()


# ─────────────────────────────────────────────
# INIT
# ─────────────────────────────────────────────
print(f"\n{'='*74}")
print(f"  Basic Dual-Head Q-Former + INVERSE Split-Layer MHA Routing")
print(f"  Layer {TAP_LAYER_LOW}: Technical + Defects  |  Layer {TAP_LAYER_HIGH}: Aesthetics + Naturalness")
print(f"  Lambda Aux: {LAMBDA_AUX}  |  Batch Size: {BATCH_SIZE}  |  LR: {LR}")
print(f"{'='*74}\n")

qformer = QformerSplitWrapper(device=device, is_eval=False).to(device)
TEXT_DIM = getattr(qformer.model.text_proj, "out_features", 256)

regressor_mm   = Regressor(QFORMER_DIM, 256).to(device)
regressor_text = Regressor(TEXT_DIM, 128).to(device)
desc_heads     = InverseSplitLayerAttentionDescriptionHeads().to(device)

# Freeze vision encoder, unfreeze Q-Former + query tokens + heads
for p in qformer.model.parameters():            p.requires_grad = False
qformer.model.query_tokens.requires_grad = True
for p in qformer.model.Qformer.parameters():    p.requires_grad = True
for p in qformer.model.text_proj.parameters():  p.requires_grad = True

trainable_params = (
    [p for p in qformer.model.parameters() if p.requires_grad]
    + list(regressor_mm.parameters())
    + list(regressor_text.parameters())
    + list(desc_heads.parameters())
)
total_trainable = sum(p.numel() for p in trainable_params)
print(f"Trainable parameters: {total_trainable:,}")

mse_loss = nn.MSELoss()
cos_loss = nn.CosineEmbeddingLoss()

optimizer = torch.optim.AdamW(trainable_params, lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)


# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
def train_one_epoch(loader, epoch):
    qformer.train(); regressor_mm.train(); regressor_text.train(); desc_heads.train()
    qformer.model.visual_encoder.eval()
    tot_loss = tot_mse = tot_aux = 0.0
    steps = 0

    pbar = tqdm(loader, total=len(loader),
                desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train Inverse-Split]",
                bar_format="{l_bar}{bar:30}{r_bar}")
    for batch in pbar:
        imgs      = batch["images"]
        prompts   = batch["prompts"]
        descs     = batch["descs"]
        img_names = batch["image_names"]
        gt        = batch["gt_scores"].to(device)
        tgt_embs  = batch["desc_embeddings"].to(device)   # [B, 4, 50]

        optimizer.zero_grad()
        text_feat, mm_mean, inter_low, inter_high = qformer(
            imgs, prompts, descs, image_names=img_names, use_cache=True
        )

        pred_mm   = regressor_mm(mm_mean).squeeze(-1)
        pred_text = regressor_text(text_feat).squeeze(-1)
        loss_mse  = mse_loss(pred_mm, gt) + mse_loss(pred_text, gt)

        pred_embs = desc_heads(inter_low, inter_high)      # [B, 4, 50]
        pred_flat = pred_embs.reshape(-1, EVA_CLIP_DIM)
        tgt_flat  = tgt_embs.reshape(-1, EVA_CLIP_DIM)
        ones      = torch.ones(pred_flat.size(0), device=device)
        loss_aux  = cos_loss(pred_flat, tgt_flat, ones)

        loss = loss_mse + LAMBDA_AUX * loss_aux
        loss.backward()
        optimizer.step()

        tot_loss += loss.item(); tot_mse += loss_mse.item(); tot_aux += loss_aux.item()
        steps += 1

        pbar.set_postfix({
            "loss": f"{loss.item():.4f}",
            "mse": f"{loss_mse.item():.4f}",
            "aux": f"{loss_aux.item():.4f}",
            "lr": f"{optimizer.param_groups[0]['lr']:.1e}",
        })

    avg = {k: v / max(1, steps) for k, v in
           {"loss": tot_loss, "mse": tot_mse, "aux": tot_aux}.items()}
    return avg["loss"]


# ─────────────────────────────────────────────
# EVAL
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(loader, desc_tag="Val", output_csv_path=None, compute_aux=False, use_cache=True):
    qformer.eval(); regressor_mm.eval(); regressor_text.eval(); desc_heads.eval()
    preds, gts, rows = [], [], []

    tot_aux = [0.0, 0.0, 0.0, 0.0]
    steps = 0
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    for batch in tqdm(loader, total=len(loader), desc=desc_tag,
                      bar_format="{l_bar}{bar:30}{r_bar}"):
        imgs      = batch["images"]
        prompts   = batch["prompts"]
        descs_    = batch["descs"]
        img_names = batch["image_names"]
        gt        = batch["gt_scores"].to(device)

        text_feat, mm_mean, inter_low, inter_high = qformer(
            imgs, prompts, descs_, image_names=img_names, use_cache=use_cache
        )
        pred_mm = regressor_mm(mm_mean).squeeze(-1)
        preds.append(pred_mm.cpu()); gts.append(gt.cpu())

        if compute_aux:
            tgt_embs = batch["desc_embeddings"].to(device)
            pred_embs = desc_heads(inter_low, inter_high)
            ones = torch.ones(pred_embs.size(0), device=device)
            for h in range(4):
                tot_aux[h] += cos_loss_fn(pred_embs[:, h, :], tgt_embs[:, h, :], ones).item()

        for i, nm in enumerate(img_names):
            rows.append({"image_name": nm, "gt": gt[i].item(), "pred": pred_mm[i].item()})

        steps += 1

    preds_np = torch.cat(preds).numpy()
    gts_np   = torch.cat(gts).numpy()
    srcc = spearmanr_numpy(preds_np, gts_np)
    plcc = pearsonr_numpy(preds_np, gts_np)

    if compute_aux and steps > 0:
        avg_aux = [l / steps for l in tot_aux]
        print(
            f"\n  [{desc_tag}] Aux Losses -> Tech(L4): {avg_aux[0]:.4f} | "
            f"Aes(L10): {avg_aux[1]:.4f} | Nat(L10): {avg_aux[2]:.4f} | Def(L4): {avg_aux[3]:.4f}"
        )

    df = pd.DataFrame(rows)
    if output_csv_path is not None:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        df.to_csv(output_csv_path, index=False)
    return srcc, plcc, df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("Loading EVA-CLIP description embeddings...")
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    print(f"  Loaded {len(emb_dict)} image embeddings (shape per image: {next(iter(emb_dict.values())).shape})")

    cross_cache_path = "/home/ovais/QFormer_IQA_TTA/scratch/cross3_vit_cache.pt"
    if os.path.exists(cross_cache_path):
        c_vc = torch.load(cross_cache_path, map_location="cpu")
        qformer.vit_cache.update(c_vc)
        print(f"  Loaded {len(c_vc):,} pre-cached cross-dataset ViT embeddings.")

    train_ds = QFormerQualityDataset(
        csv_path=f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv",
        img_root=EVALMI_IMG_ROOT, embeddings_dict=emb_dict, sample_n=10000)
    val_ds = QFormerQualityDataset(
        csv_path=f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv",
        img_root=EVALMI_IMG_ROOT, embeddings_dict=emb_dict)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=64, shuffle=False,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)

    df_aghi = pd.read_csv(f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv")
    ds_aghi = QFormerQualityDataset(df=df_aghi, img_root=AGHI_IMG_ROOT)
    if all(str(x) in qformer.vit_cache for x in ds_aghi.df["image_name"]):
        ds_aghi.skip_pil = True
    loader_aghi = DataLoader(ds_aghi, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=2)

    df_a20k = pd.read_csv(f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv")
    a20k_root = f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train"
    df_a20k = df_a20k[df_a20k["image_name"].apply(lambda x: os.path.exists(os.path.join(a20k_root, str(x))))].reset_index(drop=True)
    ds_a20k = QFormerQualityDataset(df=df_a20k, img_root=a20k_root)
    if all(str(x) in qformer.vit_cache for x in ds_a20k.df["image_name"]):
        ds_a20k.skip_pil = True
    loader_a20k = DataLoader(ds_a20k, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=2)

    df_qeval = pd.read_csv(f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv")
    qeval_root = f"{DATASET_BASE}/Q-Eval-100K"
    df_qeval = df_qeval[df_qeval["image_name"].apply(lambda x: os.path.exists(os.path.join(qeval_root, str(x))))].reset_index(drop=True)
    df_qeval_sub = df_qeval.sample(n=500, random_state=42).reset_index(drop=True)
    ds_qeval_sub = QFormerQualityDataset(df=df_qeval_sub, img_root=qeval_root)
    if all(str(x) in qformer.vit_cache for x in ds_qeval_sub.df["image_name"]):
        ds_qeval_sub.skip_pil = True
    loader_qeval_sub = DataLoader(ds_qeval_sub, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=2)

    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt_path = os.path.join(OUT_DIR, "best_inverse_split_l4_l10.pth")
    best_srcc = -1.0
    history = []

    def run_cross_zero_shot(val_s, val_p, tag):
        s_aghi, p_aghi, _ = evaluate(loader_aghi, desc_tag="Cross: AGHI-QA (800)",
                                     output_csv_path=os.path.join(OUT_DIR, "AGHIQA_benchmark_results.csv"))
        s_a20k, p_a20k, _ = evaluate(loader_a20k, desc_tag="Cross: A20K (1320)",
                                     output_csv_path=os.path.join(OUT_DIR, "A20K_benchmark_results.csv"))
        s_qeval, p_qeval, _ = evaluate(loader_qeval_sub, desc_tag="Cross: Q-Eval (500)",
                                       output_csv_path=os.path.join(OUT_DIR, "QEval_benchmark_results.csv"))
        comp_df = pd.DataFrame([
            {
                "Dataset": "EvalMI-Val (8,051)",
                "Baseline_No4Desc": 0.8750,
                "Layer4_All4_ZS": 0.8794,
                "Layer10_All4_ZS": 0.8778,
                "Split_L4(Aes,Nat)_L10(Tech,Def)": 0.8741,
                "InvSplit_L4(Tech,Def)_L10(Aes,Nat)_SRCC": round(val_s, 4),
                "InvSplit_PLCC": round(val_p, 4),
            },
            {
                "Dataset": "AGHI-QA (800)",
                "Baseline_No4Desc": 0.5122,
                "Layer4_All4_ZS": 0.5604,
                "Layer10_All4_ZS": 0.4932,
                "Split_L4(Aes,Nat)_L10(Tech,Def)": 0.5206,
                "InvSplit_L4(Tech,Def)_L10(Aes,Nat)_SRCC": round(s_aghi, 4),
                "InvSplit_PLCC": round(p_aghi, 4),
            },
            {
                "Dataset": "AGIQA-20K (1,320)",
                "Baseline_No4Desc": 0.7366,
                "Layer4_All4_ZS": 0.7577,
                "Layer10_All4_ZS": 0.7538,
                "Split_L4(Aes,Nat)_L10(Tech,Def)": 0.7544,
                "InvSplit_L4(Tech,Def)_L10(Aes,Nat)_SRCC": round(s_a20k, 4),
                "InvSplit_PLCC": round(p_a20k, 4),
            },
            {
                "Dataset": "Q-Eval (500)",
                "Baseline_No4Desc": 0.3543,
                "Layer4_All4_ZS": 0.3821,
                "Layer10_All4_ZS": 0.3895,
                "Split_L4(Aes,Nat)_L10(Tech,Def)": 0.3633,
                "InvSplit_L4(Tech,Def)_L10(Aes,Nat)_SRCC": round(s_qeval, 4),
                "InvSplit_PLCC": round(p_qeval, 4),
            },
        ])
        comp_csv = os.path.join(OUT_DIR, "inverse_split_l4_l10_zero_shot_comparison.csv")
        comp_df.to_csv(comp_csv, index=False)
        print(f"\n{'='*105}")
        print(f"  ZERO-SHOT CROSS-DATASET RESULTS ({tag})")
        print(f"{'='*105}")
        print(comp_df.to_string(index=False))
        print(f"{'='*105}\n")
        return {"aghi_srcc": round(s_aghi, 4), "a20k_srcc": round(s_a20k, 4), "qeval_srcc": round(s_qeval, 4)}

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()
        train_loss = train_one_epoch(train_loader, epoch)
        val_srcc, val_plcc, _ = evaluate(val_loader,
                                         desc_tag=f"Epoch {epoch+1}/{NUM_EPOCHS} [Val]",
                                         compute_aux=True)
        if epoch == 0:
            train_ds.skip_pil = True
            val_ds.skip_pil = True
            print(f"  ✓ Cached {len(qformer.vit_cache):,} ViT embeddings in RAM for fast Epochs 2..{NUM_EPOCHS}!")

        scheduler.step(val_srcc)
        elapsed = time.time() - t0
        eta = elapsed * (NUM_EPOCHS - epoch - 1)

        improved = ""
        cross_res = {}
        if val_srcc > best_srcc:
            best_srcc = val_srcc; improved = " ★ BEST"
            torch.save({
                "qformer.Qformer": qformer.model.Qformer.state_dict(),
                "query_tokens":    qformer.model.query_tokens.detach().cpu(),
                "regressor_mm":    regressor_mm.state_dict(),
                "regressor_text":  regressor_text.state_dict(),
                "text_proj":       qformer.model.text_proj.state_dict(),
                "desc_heads":      desc_heads.state_dict(),
                "epoch": epoch + 1, "best_srcc": best_srcc, "val_plcc": val_plcc,
            }, ckpt_path)
            cross_res = run_cross_zero_shot(val_srcc, val_plcc, tag=f"Best @ Epoch {epoch+1}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss, 6),
            "val_srcc": round(val_srcc, 4),
            "val_plcc": round(val_plcc, 4),
            "best_srcc": round(best_srcc, 4),
            "elapsed_min": round(elapsed / 60.0, 2),
            **cross_res,
        })
        with open(os.path.join(OUT_DIR, "training_history.json"), "w") as f:
            json.dump(history, f, indent=2)

        print(f"\n{'='*65}")
        print(f"  Epoch {epoch+1}/{NUM_EPOCHS}  |  Inverse Split L4(Tech,Def) + L10(Aes,Nat){improved}")
        print(f"{'─'*65}")
        print(f"  Train Loss : {train_loss:.6f}")
        print(f"  Val SRCC   : {val_srcc:.4f} | PLCC: {val_plcc:.4f} (best: {best_srcc:.4f})")
        print(f"  Time       : {elapsed/60:.1f}m  |  ETA: {eta/60:.1f}m")
        print(f"{'='*65}\n")

    print("\nLoading best checkpoint for final Zero-Shot & 5-Step TTA evaluation...")
    ckpt = torch.load(ckpt_path, map_location=device)
    qformer.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    qformer.model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
    regressor_mm.load_state_dict(ckpt["regressor_mm"])
    regressor_text.load_state_dict(ckpt["regressor_text"])
    qformer.model.text_proj.load_state_dict(ckpt["text_proj"])
    desc_heads.load_state_dict(ckpt["desc_heads"])
    run_cross_zero_shot(ckpt["best_srcc"], ckpt["val_plcc"], tag=f"Final Best Checkpoint (Epoch {ckpt['epoch']})")

    # Also run 5-Step TTA (MSE + 0.5 ITC and Cosine + 0.5 ITC) automatically
    from eval_split_l4_l10_tta_5step import load_4desc_map, run_5step_tta_dataset
    merged_emb = torch.load(CROSS_EMB_PT, map_location="cpu")
    merged_emb.update(emb_dict)
    vit_cache = torch.load(cross_cache_path, map_location="cpu")

    aghi_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/AGHI-QA_4desc.csv")
    df_aghi["quality_desc"] = df_aghi["image_name"].astype(str).map(lambda x: aghi_4d.get(x, ""))
    a20k_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/A20K_4desc.csv")
    df_a20k["quality_desc"] = df_a20k["image_name"].astype(str).map(lambda x: a20k_4d.get(x, ""))
    qeval_4d = load_4desc_map(f"{CROSS_4DESC_DIR}/Q-Eval_4desc.csv")
    df_qeval_sub["quality_desc"] = df_qeval_sub["image_name"].astype(str).map(lambda x: qeval_4d.get(x, ""))

    tta_rows = []
    for ds_name, df_ds in [("AGHI-QA (800)", df_aghi), ("AGIQA-20K (1,320)", df_a20k), ("Q-Eval (500)", df_qeval_sub)]:
        r_mse = run_5step_tta_dataset(qformer, regressor_mm, desc_heads, df_ds, merged_emb, vit_cache, device, ds_name, steps=5, lr=1e-3, itc_weight=0.5, loss_mode="mse")
        r_cos = run_5step_tta_dataset(qformer, regressor_mm, desc_heads, df_ds, merged_emb, vit_cache, device, ds_name, steps=5, lr=1e-3, itc_weight=0.5, loss_mode="cosine")
        tta_rows.append({
            "Dataset": ds_name,
            "Zero_Shot_SRCC": r_mse["zs_srcc"],
            "Zero_Shot_PLCC": r_mse["zs_plcc"],
            "TTA_5Step_MSE_ITC_SRCC": r_mse["tta_srcc"],
            "TTA_5Step_MSE_ITC_PLCC": r_mse["tta_plcc"],
            "Delta_MSE_ITC_SRCC": r_mse["delta_srcc"],
            "Delta_MSE_ITC_PLCC": r_mse["delta_plcc"],
            "TTA_5Step_Cos_ITC_SRCC": r_cos["tta_srcc"],
            "TTA_5Step_Cos_ITC_PLCC": r_cos["tta_plcc"],
            "Delta_Cos_ITC_SRCC": r_cos["delta_srcc"],
            "Delta_Cos_ITC_PLCC": r_cos["delta_plcc"],
        })
    df_tta = pd.DataFrame(tta_rows)
    tta_csv = os.path.join(OUT_DIR, "inverse_split_l4_l10_tta_5step_results.csv")
    df_tta.to_csv(tta_csv, index=False)
    print("\n" + "=" * 115)
    print("  5-STEP TTA RESULTS ON INVERSE SPLIT MODEL [L4: Technical+Defects | L10: Aesthetics+Naturalness]")
    print("=" * 115)
    print(df_tta.to_string(index=False))
    print("=" * 115)
    print("\n✓ Inverse Split Training, Zero-Shot & 5-Step TTA Evaluation complete.")


if __name__ == "__main__":
    main()
