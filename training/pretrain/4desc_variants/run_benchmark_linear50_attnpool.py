import os, sys, numpy as np, pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from lavis.models import load_model_and_preprocess
import json

QFORMER_DIM = 768
BATCH_SIZE = 32
device = torch.device("cuda")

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

class QFormerQualityDataset(Dataset):
    def __init__(self, csv_path, img_root, orig_csv=None, **kwargs):
        self.df = pd.read_csv(csv_path)
        if orig_csv:
            orig_df = pd.read_csv(orig_csv)
            if "gt_score" not in self.df.columns:
                self.df["gt_score"] = orig_df["gt_score"]
            self.df["prompt"] = orig_df["prompt"].fillna("")
            self.df["gen_answer"] = orig_df["gen_answer"].fillna("")
        self.df = self.df.dropna(subset=["gt_score"]).reset_index(drop=True)
        self.img_root = img_root
        self.image_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711)),
        ])

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["image_name"])
        image_path = os.path.join(self.img_root, img_name)
        if not os.path.exists(image_path):
            fb = os.path.join(self.img_root, os.path.basename(img_name))
            if os.path.exists(fb): image_path = fb
        try:
            image = self.image_tf(Image.open(image_path).convert("RGB"))
        except Exception:
            image = torch.zeros(3, 224, 224)
        gt = torch.tensor(float(row["gt_score"]), dtype=torch.float32)
        return {"image": image, "prompt": str(row.get("prompt", "")), "description": str(row.get("gen_answer", "")), "image_name": img_name, "gt_score": gt}

def collate_fn(batch):
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "prompts": [b["prompt"] for b in batch],
        "descs": [b["description"] for b in batch],
        "gt_scores": torch.stack([b["gt_score"] for b in batch]),
    }

class Regressor(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))
    def forward(self, x): return self.net(x)

class QformerWrapper(nn.Module):
    def __init__(self, device, tap_layer=4):
        super().__init__()
        model, _, _ = load_model_and_preprocess("blip2_feature_extractor", model_type="pretrain", is_eval=True, device=device)
        self.model = model.to(device)
        self.device = device
        self.tap_layer = tap_layer

    def forward(self, images, prompts, descs):
        B = images.size(0)
        images = images.to(self.device)
        with torch.no_grad():
            with self.model.maybe_autocast():
                img_emb = self.model.ln_vision(self.model.visual_encoder(images))
            img_emb = img_emb.float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)
        tok_p = self.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        q_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=self.device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        mm_out = self.model.Qformer.bert(tok_p.input_ids, query_embeds=query_tokens, attention_mask=mm_mask, encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True)
        mm_q = mm_out.last_hidden_state[:, :query_tokens.size(1), :]
        return None, mm_q.mean(dim=1).float(), None

@torch.no_grad()
def evaluate(qformer, regressor_mm, loader):
    preds, gts = [], []
    for batch in loader:
        imgs = batch["images"].to(device)
        _, mm_mean, _ = qformer(imgs, batch["prompts"], batch["descs"])
        preds.append(regressor_mm(mm_mean).squeeze(-1).cpu()); gts.append(batch["gt_scores"].cpu())
    return spearmanr_numpy(torch.cat(preds).numpy(), torch.cat(gts).numpy())

DATASETS = [
    {
        "name": "Q-Eval",
        "csv": "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/Q-Eval_4desc.csv",
        "orig_csv": "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/QEval_new/qeval_test_full_gen_responses_PT1_normalized.csv",
        "img_root": "/home/ovais/dataset_extract/Q-Eval/Q-Eval-100K"
    },
    {
        "name": "A20K",
        "csv": "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A20K_4desc.csv",
        "orig_csv": "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/A20K_new/A20k_test_full_PT1_normalized.csv",
        "img_root": "/home/ovais/dataset_extract/A20K"
    },
    {
        "name": "AGHI-QA",
        "csv": "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/AGHI-QA_4desc.csv",
        "orig_csv": "/home/ovais/dataset_extract/AGHI-QA/train_test_split/aghiqa_test_full_gen_responses_PT1_clean.csv",
        "img_root": "/home/ovais/dataset_extract/AGHI-QA/images/images"
    }
]

SEEDS = [42]
LAYERS = [4]

results = {}

for seed in SEEDS:
    for layer in LAYERS:
        key = f"layer{layer}_seed{seed}"
        ckpt_path = f"/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer{layer}_seed{seed}/best_layer{layer}.pth"
        if not os.path.exists(ckpt_path):
            print(f"  ⚠ {key}: checkpoint not found, skipping.")
            continue

        print(f"\n{'='*60}")
        print(f"  Evaluating: LINEAR50 Layer {layer}, Seed {seed}")
        print(f"  Checkpoint: {ckpt_path}")
        print(f"{'='*60}")

        qformer = QformerWrapper(device=device, tap_layer=layer).to(device)
        regressor_mm = Regressor(QFORMER_DIM, 256).to(device)

        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        qformer.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
        qformer.model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
        regressor_mm.load_state_dict(ckpt["regressor_mm"])
        qformer.eval(); regressor_mm.eval()

        results[key] = {"best_srcc": float(ckpt.get("best_srcc", 0))}

        for ds in DATASETS:
            if not os.path.exists(ds["csv"]):
                print(f"  ⚠ {ds['name']}: CSV not found, skipping.")
                continue
            test_ds = QFormerQualityDataset(csv_path=ds["csv"], img_root=ds["img_root"], orig_csv=ds["orig_csv"])
            test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=4)
            srcc = evaluate(qformer, regressor_mm, test_loader)
            print(f"  → {ds['name']}: SRCC = {srcc:.4f}")
            results[key][ds["name"]] = float(srcc)

        # Free GPU memory
        del qformer, regressor_mm, ckpt
        torch.cuda.empty_cache()

# Save results
out_path = "/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/raw1024_benchmark_results.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=4)
print(f"\n\nResults saved to {out_path}")

# Print summary table
print(f"\n{'='*80}")
print(f"  LINEAR50 Cross-Dataset Benchmark Summary")
print(f"{'='*80}")
print(f"{'Config':<25} {'EvalMI(val)':<12} {'Q-Eval':<12} {'A20K':<12} {'AGHI-QA':<12}")
print(f"{'-'*80}")
for key in sorted(results.keys()):
    r = results[key]
    evalmi = r.get("best_srcc", 0)
    qeval = r.get("Q-Eval", 0)
    a20k = r.get("A20K", 0)
    aghi = r.get("AGHI-QA", 0)
    print(f"{key:<25} {evalmi:<12.4f} {qeval:<12.4f} {a20k:<12.4f} {aghi:<12.4f}")
print(f"{'='*80}")
