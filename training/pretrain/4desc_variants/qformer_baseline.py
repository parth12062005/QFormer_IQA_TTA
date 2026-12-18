#### Baseline: Q-Former + Description Regularization (NO auxiliary heads)
#### Adapted from IIScIntern/training/pretrain/qformer+regularization_mllm_single_gpu.py
# ------------------------------------------------------------

import os, sys, time, argparse, numpy as np, pandas as pd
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
# CONFIG
# ─────────────────────────────────────────────
BATCH_SIZE      = 8
NUM_EPOCHS      = 10
LR              = 1e-4

_parser = argparse.ArgumentParser()
_parser.add_argument("--seed", type=int, default=42)
_args = _parser.parse_args()
SEED = _args.seed

EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
EVALMI_IMG_ROOT  = "/home/ovais/EvalMi-50K/AIGI2025"

SPLIT_BASE   = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important_split_files/important split files"
DATASET_BASE = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"

OUT_DIR = f"/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed{SEED}"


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
    x, y = np.asarray(x), np.asarray(y)
    rx, ry = rankdata_numpy(x) , rankdata_numpy(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt(np.sum(rx**2) * np.sum(ry**2))
    return np.sum(rx * ry) / d if d != 0 else np.nan


# ─────────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────────
class QFormerQualityDataset(Dataset):
    def __init__(self, img_root, csv_path=None, df=None, image_tf=None,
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
        image_path = os.path.join(self.img_root, img_name)
        if not os.path.exists(image_path):
            fb = os.path.join(self.img_root, os.path.basename(img_name))
            if os.path.exists(fb): image_path = fb
            else:
                for sub in ['train', 'val', 'test']:
                    sf = os.path.join(self.img_root, sub, os.path.basename(img_name))
                    if os.path.exists(sf): image_path = sf; break

        image = self.image_tf(Image.open(image_path).convert("RGB"))
        gt = torch.tensor(float(row[self.score_col]), dtype=torch.float32)
        return {"image": image, "prompt": str(row[self.prompt_col]),
                "description": str(row[self.desc_col]), "image_name": img_name,
                "gt_score": gt}


def collate_fn(batch):
    return {
        "images":      torch.stack([b["image"] for b in batch]),
        "prompts":     [b["prompt"] for b in batch],
        "descs":       [b["description"] for b in batch],
        "image_names": [b["image_name"] for b in batch],
        "gt_scores":   torch.stack([b["gt_score"] for b in batch]),
    }


# ─────────────────────────────────────────────
# MODELS
# ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class Regressor(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))
    def forward(self, x):
        return self.net(x)


class QformerWrapper(nn.Module):
    def __init__(self, device, is_eval=False):
        super().__init__()
        model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor", model_type="pretrain",
            is_eval=is_eval, device=device)
        self.model = model.to(device)
        self.device = device

    def forward(self, images, prompts, descs):
        B = images.size(0)
        images = images.to(self.device)

        with torch.no_grad():
            with self.model.maybe_autocast():
                img_emb = self.model.ln_vision(self.model.visual_encoder(images))
            img_emb = img_emb.float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)

        query_tokens = self.model.query_tokens.expand(B, -1, -1)

        # Text-only pass (descriptions)
        tok_d = self.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True).to(self.device)
        t_out = self.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
        text_feats = self.model.text_proj(t_out.last_hidden_state[:, 0, :])

        # Multimodal pass (prompts + image)
        tok_p = self.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        q_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=self.device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)

        mm_out = self.model.Qformer.bert(
            tok_p.input_ids, query_embeds=query_tokens, attention_mask=mm_mask,
            encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True)

        mm_q = mm_out.last_hidden_state[:, :query_tokens.size(1), :]
        mm_mean = mm_q.mean(dim=1)

        return text_feats.float(), mm_mean.float()


# ─────────────────────────────────────────────
# INIT
# ─────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  BASELINE: Q-Former + Description Regularization")
print(f"  Seed: {SEED}  |  No Auxiliary Heads")
print(f"{'='*60}\n")

qformer = QformerWrapper(device=device, is_eval=False).to(device)
TEXT_DIM = getattr(qformer.model.text_proj, "out_features", 256)

regressor_mm   = Regressor(768, 256).to(device)
regressor_text = Regressor(TEXT_DIM, 128).to(device)

for p in qformer.model.parameters():            p.requires_grad = False
qformer.model.query_tokens.requires_grad = True
for p in qformer.model.Qformer.parameters():    p.requires_grad = True
for p in qformer.model.text_proj.parameters():   p.requires_grad = True

trainable_params = (
    [p for p in qformer.model.parameters() if p.requires_grad]
    + list(regressor_mm.parameters())
    + list(regressor_text.parameters())
)
total_trainable = sum(p.numel() for p in trainable_params)
print(f"Trainable parameters: {total_trainable:,}")

mse_loss = nn.MSELoss()
optimizer = torch.optim.AdamW(trainable_params, lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)


# ─────────────────────────────────────────────
# TRAIN
# ─────────────────────────────────────────────
def train_one_epoch(loader, epoch):
    qformer.train(); regressor_mm.train(); regressor_text.train()
    tot_loss = 0.0; steps = 0

    pbar = tqdm(loader, total=len(loader),
                desc=f"Epoch {epoch+1}/{NUM_EPOCHS} [Train]",
                bar_format="{l_bar}{bar:30}{r_bar}")
    for batch in pbar:
        imgs    = batch["images"].to(device)
        prompts = batch["prompts"]
        descs   = batch["descs"]
        gt      = batch["gt_scores"].to(device)

        optimizer.zero_grad()
        text_feat, mm_mean = qformer(imgs, prompts, descs)

        pred_mm   = regressor_mm(mm_mean).squeeze(-1)
        pred_text = regressor_text(text_feat).squeeze(-1)
        loss = mse_loss(pred_mm, gt) + mse_loss(pred_text, gt)

        loss.backward()
        optimizer.step()

        tot_loss += loss.item(); steps += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}", "lr": f"{optimizer.param_groups[0]['lr']:.1e}"})
        wandb.log({"train/step_loss": loss.item(), "train/lr": optimizer.param_groups[0]["lr"]})

    avg = tot_loss / max(1, steps)
    wandb.log({"train/epoch_loss": avg, "epoch": epoch + 1})
    return avg


# ─────────────────────────────────────────────
# EVAL
# ─────────────────────────────────────────────
@torch.no_grad()
def evaluate(loader, desc_tag="Val", log_prefix="val", output_csv_path=None):
    qformer.eval(); regressor_mm.eval(); regressor_text.eval()
    preds, gts, rows = [], [], []

    for batch in tqdm(loader, total=len(loader), desc=desc_tag,
                      bar_format="{l_bar}{bar:30}{r_bar}"):
        imgs    = batch["images"].to(device)
        prompts = batch["prompts"]
        descs_  = batch["descs"]
        gt      = batch["gt_scores"].to(device)

        text_feat, mm_mean = qformer(imgs, prompts, descs_)
        pred_mm = regressor_mm(mm_mean).squeeze(-1)
        preds.append(pred_mm.cpu()); gts.append(gt.cpu())

        for i, nm in enumerate(batch["image_names"]):
            rows.append({"image_name": nm, "gt": gt[i].item(), "pred": pred_mm[i].item()})

    preds = torch.cat(preds).numpy(); gts = torch.cat(gts).numpy()
    srcc = spearmanr_numpy(preds, gts)

    wandb.log({f"{log_prefix}/srcc": srcc})

    df = pd.DataFrame(rows)
    if output_csv_path is not None:
        os.makedirs(os.path.dirname(output_csv_path), exist_ok=True)
        df.to_csv(output_csv_path, index=False)
    return srcc, df


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    wandb.init(
        project="qformer-4desc-evaclip",
        name=f"baseline_seed{SEED}",
        config={"batch_size": BATCH_SIZE, "lr": LR, "epochs": NUM_EPOCHS,
                "seed": SEED, "model": "baseline_desc_reg"},
    )

    train_ds = QFormerQualityDataset(
        csv_path=f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv",
        img_root=EVALMI_IMG_ROOT, sample_n=10000)
    val_ds = QFormerQualityDataset(
        csv_path=f"{EVALMI_SPLIT_DIR}/evalmi_val_full_gen_responses_PT1.csv",
        img_root=EVALMI_IMG_ROOT)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                              collate_fn=collate_fn, num_workers=4, pin_memory=True)

    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt_path = os.path.join(OUT_DIR, "best_baseline.pth")
    best_srcc = -1.0

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()
        train_loss = train_one_epoch(train_loader, epoch)
        val_srcc, _ = evaluate(val_loader,
                               desc_tag=f"Epoch {epoch+1}/{NUM_EPOCHS} [Val]",
                               log_prefix="val")
        scheduler.step(val_srcc)
        elapsed = time.time() - t0
        eta = elapsed * (NUM_EPOCHS - epoch - 1)

        improved = ""
        if val_srcc > best_srcc:
            best_srcc = val_srcc; improved = " ★ BEST"
            torch.save({
                "qformer.Qformer": qformer.model.Qformer.state_dict(),
                "query_tokens":    qformer.model.query_tokens.detach().cpu(),
                "regressor_mm":    regressor_mm.state_dict(),
                "regressor_text":  regressor_text.state_dict(),
                "text_proj":       qformer.model.text_proj.state_dict(),
                "epoch": epoch, "best_srcc": best_srcc,
            }, ckpt_path)

        wandb.log({"val/best_srcc": best_srcc, "epoch": epoch + 1})

        print(f"\n{'='*60}")
        print(f"  Epoch {epoch+1}/{NUM_EPOCHS}  |  Baseline{improved}")
        print(f"{'─'*60}")
        print(f"  Train Loss : {train_loss:.6f}")
        print(f"  Val SRCC   : {val_srcc:.4f}  (best: {best_srcc:.4f})")
        print(f"  Time       : {elapsed/60:.1f}m  |  ETA: {eta/60:.1f}m")
        print(f"{'='*60}\n")

    # ── Cross-dataset benchmark ──
    print("\nLoading best checkpoint for cross-dataset benchmark...")
    ckpt = torch.load(ckpt_path, map_location=device)
    qformer.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    qformer.model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
    regressor_mm.load_state_dict(ckpt["regressor_mm"])
    regressor_text.load_state_dict(ckpt["regressor_text"])
    qformer.model.text_proj.load_state_dict(ckpt["text_proj"])

    CROSS = [
        {"name": "Q-Eval",  "csv": f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_clean.csv",
         "img_root": f"{DATASET_BASE}/Q-Eval-100K"},
        {"name": "A20K",    "csv": f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_clean.csv",
         "img_root": f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image"},
        {"name": "AGHIQA",  "csv": f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
         "img_root": f"{DATASET_BASE}/AGHI-QA/images/images"},
    ]
    for ds in CROSS:
        if not os.path.exists(ds["csv"]):
            print(f"  ⚠ {ds['name']}: CSV not found, skipping."); continue
        test_ds = QFormerQualityDataset(csv_path=ds["csv"], img_root=ds["img_root"], head_n=500)
        test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
        out_csv = os.path.join(OUT_DIR, f"{ds['name']}_benchmark_results.csv")
        srcc, _ = evaluate(test_loader, desc_tag=f"Cross: {ds['name']}", log_prefix=f"cross/{ds['name']}", output_csv_path=out_csv)
        wandb.log({f"cross/{ds['name']}_srcc": srcc})
        print(f"  → {ds['name']} SRCC: {srcc:.4f}")

    wandb.finish()
    print("\n✓ Training complete.")


if __name__ == "__main__":
    main()
