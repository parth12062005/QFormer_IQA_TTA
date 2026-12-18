"""
Standalone eval for Baseline (No Aux Heads) checkpoint.
Usage: python eval_baseline_once.py --ckpt /path/to/best_baseline.pth --run_id 1
Prints one JSON line with SRCC for each dataset.
"""
import os, sys, argparse, json, numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from lavis.models import load_model_and_preprocess

# ── Args ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--ckpt",   required=True, help="Path to best_baseline.pth")
parser.add_argument("--run_id", type=int, default=1)
args = parser.parse_args()

# ── Paths ────────────────────────────────────────────────────────────────────
EVALMI_SPLIT_DIR = "/home/ovais/QFormer_IQA_TTA/Evalmi_new"
EVALMI_IMG_ROOT  = "/home/ovais/EvalMi-50K/AIGI2025"
SPLIT_BASE   = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files"
DATASET_BASE = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"

DATASETS = {
    "EvalMI-Test": {
        "csv":      f"{EVALMI_SPLIT_DIR}/evalmi_test_full_gen_responses_PT1.csv",
        "img_root": EVALMI_IMG_ROOT,
        "head_n":   None,
    },
    "Q-Eval": {
        "csv":      f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
        "img_root": f"{DATASET_BASE}/Q-Eval-100K",
        "head_n":   None,
    },
    "A20K": {
        "csv":      f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_normalized.csv",
        "img_root": f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image/train",
        "head_n":   None,
    },
    "AGHI-QA": {
        "csv":      f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv",
        "img_root": "/home/ovais/dataset_extract/AGHI-QA/images/images",
        "head_n":   None,
    },
}

# ── Helpers ──────────────────────────────────────────────────────────────────
def rankdata_numpy(a):
    a = np.asarray(a); sorter = np.argsort(a)
    inv = np.empty_like(sorter); inv[sorter] = np.arange(len(a))
    a_sorted = a[sorter]; obs = np.concatenate(([True], a_sorted[1:] != a_sorted[:-1]))
    dense = np.cumsum(obs); counts = np.bincount(dense); cum = np.cumsum(counts)
    return ((cum[dense] + cum[dense - 1] + 1) / 2.0)[inv]

def spearmanr_numpy(x, y):
    x, y = np.asarray(x), np.asarray(y)
    rx, ry = rankdata_numpy(x), rankdata_numpy(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt(np.sum(rx**2) * np.sum(ry**2))
    return float(np.sum(rx * ry) / d) if d != 0 else float("nan")

def plcc_numpy(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    xm, ym = x - x.mean(), y - y.mean()
    d = np.sqrt(np.sum(xm**2) * np.sum(ym**2))
    return float(np.sum(xm * ym) / d) if d != 0 else float("nan")

IMAGE_TF = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                         std=(0.26862954, 0.26130258, 0.27577711)),
])

# ── Dataset ──────────────────────────────────────────────────────────────────
class SimpleDataset(Dataset):
    def __init__(self, csv_path, img_root, head_n=None):
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        df = df.dropna(subset=["gt_score"]).reset_index(drop=True)
        if head_n and len(df) > head_n:
            df = df.head(head_n).reset_index(drop=True)
        self.img_root = img_root
        for col in ["prompt", "gen_answer"]:
            if col in df.columns:
                df[col] = df[col].fillna("")
        # Pre-filter: skip rows whose images are missing on disk
        total_before = len(df)
        def _resolve(img_name):
            p = os.path.join(img_root, str(img_name))
            if os.path.exists(p): return p
            fb = os.path.join(img_root, os.path.basename(str(img_name)))
            if os.path.exists(fb): return fb
            return None
        df["_resolved_path"] = df["image_name"].apply(_resolve)
        df = df[df["_resolved_path"].notna()].reset_index(drop=True)
        skipped = total_before - len(df)
        if skipped > 0:
            print(f"    [INFO] Skipped {skipped}/{total_before} rows with missing images", flush=True)
        self.df = df

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = row["_resolved_path"]
        image = IMAGE_TF(Image.open(path).convert("RGB"))
        gt    = torch.tensor(float(row["gt_score"]), dtype=torch.float32)
        prompt = str(row.get("prompt", ""))
        desc   = str(row.get("gen_answer", ""))
        return {"image": image, "prompt": prompt, "desc": desc,
                "image_name": str(row["image_name"]), "gt_score": gt}

def collate_fn(batch):
    return {
        "images":      torch.stack([b["image"] for b in batch]),
        "prompts":     [b["prompt"] for b in batch],
        "descs":       [b["desc"] for b in batch],
        "image_names": [b["image_name"] for b in batch],
        "gt_scores":   torch.stack([b["gt_score"] for b in batch]),
    }

# ── Model ─────────────────────────────────────────────────────────────────────
class Regressor(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))
    def forward(self, x): return self.net(x)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[run {args.run_id}] Loading model on {device}", flush=True)

model, _, _ = load_model_and_preprocess(
    name="blip2_feature_extractor", model_type="pretrain", is_eval=True, device=device)
model = model.to(device)

TEXT_DIM = getattr(model.text_proj, "out_features", 256)
regressor_mm   = Regressor(768, 256).to(device)
regressor_text = Regressor(TEXT_DIM, 128).to(device)

# Load checkpoint
ckpt = torch.load(args.ckpt, map_location=device)
model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
regressor_mm.load_state_dict(ckpt["regressor_mm"])
regressor_text.load_state_dict(ckpt["regressor_text"])
model.text_proj.load_state_dict(ckpt["text_proj"])
print(f"[run {args.run_id}] Checkpoint loaded: {args.ckpt}", flush=True)

model.eval(); regressor_mm.eval(); regressor_text.eval()

# ── Eval function ─────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate_dataset(name, csv_path, img_root, head_n):
    if not os.path.exists(csv_path):
        print(f"[run {args.run_id}] SKIP {name}: CSV not found", flush=True)
        return None, None

    ds = SimpleDataset(csv_path, img_root, head_n)
    loader = DataLoader(ds, batch_size=16, shuffle=False,
                        collate_fn=collate_fn, num_workers=4, pin_memory=True)

    preds, gts = [], []
    for batch in tqdm(loader, desc=f"  {name}", leave=False):
        imgs    = batch["images"].to(device)
        prompts = batch["prompts"]
        descs   = batch["descs"]
        gt      = batch["gt_scores"].to(device)

        B = imgs.size(0)
        with model.maybe_autocast():
            img_emb = model.ln_vision(model.visual_encoder(imgs))
        img_emb  = img_emb.float()
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)

        query_tokens = model.query_tokens.expand(B, -1, -1)
        tok_p = model.tokenizer(prompts, return_tensors="pt", padding=True,
                                truncation=True).to(device)
        q_atts  = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)

        mm_out  = model.Qformer.bert(
            tok_p.input_ids, query_embeds=query_tokens, attention_mask=mm_mask,
            encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True)

        mm_q   = mm_out.last_hidden_state[:, :query_tokens.size(1), :]
        mm_mean = mm_q.mean(dim=1)
        pred   = regressor_mm(mm_mean).squeeze(-1)

        preds.append(pred.cpu()); gts.append(gt.cpu())

    if not preds:
        return None, None
    preds = torch.cat(preds).numpy()
    gts   = torch.cat(gts).numpy()
    srcc  = spearmanr_numpy(preds, gts)
    plcc  = plcc_numpy(preds, gts)
    return srcc, plcc

# ── Run all datasets ──────────────────────────────────────────────────────────
results = {"run_id": args.run_id, "ckpt": args.ckpt}
for name, cfg in DATASETS.items():
    print(f"[run {args.run_id}] Evaluating {name} ...", flush=True)
    srcc, plcc = evaluate_dataset(name, cfg["csv"], cfg["img_root"], cfg["head_n"])
    results[f"{name}_SRCC"] = round(srcc, 4) if srcc is not None else None
    results[f"{name}_PLCC"] = round(plcc, 4) if plcc is not None else None
    if srcc is not None:
        print(f"[run {args.run_id}]   {name}: SRCC={srcc:.4f}  PLCC={plcc:.4f}", flush=True)

# Print as JSON line for aggregation
print("RESULT_JSON:" + json.dumps(results), flush=True)
