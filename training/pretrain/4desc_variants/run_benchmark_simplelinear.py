import os, sys, time, argparse, numpy as np, pandas as pd
from PIL import Image
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from lavis.models import load_model_and_preprocess

EVA_CLIP_DIM    = 50
QFORMER_DIM     = 768
BATCH_SIZE      = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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
    def __init__(self, img_root, csv_path=None, head_n=None):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.df.columns = self.df.columns.str.strip()
        self.df = self.df.dropna(subset=["gt_score"]).reset_index(drop=True)
        if head_n and len(self.df) > head_n: self.df = self.df.head(head_n).reset_index(drop=True)
        self.df["prompt"] = self.df.get("prompt", "").fillna("")
        self.df["gen_answer"] = self.df.get("gen_answer", "").fillna("")
        self.img_root = img_root

        self.image_tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                                 std=(0.26862954, 0.26130258, 0.27577711)),
        ])

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_name = str(row["image_name"])
        image_path = os.path.join(self.img_root, img_name)
        if not os.path.exists(image_path):
            fb = os.path.join(self.img_root, os.path.basename(img_name))
            if os.path.exists(fb): image_path = fb
            else:
                for sub in ['train', 'val', 'test']:
                    sf = os.path.join(self.img_root, sub, os.path.basename(img_name))
                    if os.path.exists(sf): image_path = sf; break

        image = self.image_tf(Image.open(image_path).convert("RGB"))
        gt = torch.tensor(float(row["gt_score"]), dtype=torch.float32)
        return {"image": image, "prompt": str(row["prompt"]), "description": str(row["gen_answer"]), "image_name": img_name, "gt_score": gt}

def collate_fn(batch):
    return {
        "images": torch.stack([b["image"] for b in batch]),
        "prompts": [b["prompt"] for b in batch],
        "descs": [b["description"] for b in batch],
        "image_names": [b["image_name"] for b in batch],
        "gt_scores": torch.stack([b["gt_score"] for b in batch]),
    }

class Regressor(nn.Module):
    def __init__(self, in_dim, hid_dim, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hid_dim), nn.ReLU(), nn.Linear(hid_dim, out_dim))
    def forward(self, x): return self.net(x)

class SimpleLinearDescriptionHeads(nn.Module):
    def __init__(self, in_dim=QFORMER_DIM, out_dim=EVA_CLIP_DIM):
        super().__init__()
        self.head_technical   = nn.Linear(in_dim, out_dim)
        self.head_aesthetics  = nn.Linear(in_dim, out_dim)
        self.head_naturalness = nn.Linear(in_dim, out_dim)
        self.head_defects     = nn.Linear(in_dim, out_dim)

    def forward(self, x):
        pooled = x.mean(dim=1)
        return torch.stack([self.head_technical(pooled), self.head_aesthetics(pooled), self.head_naturalness(pooled), self.head_defects(pooled)], dim=1)

class QformerWrapper(nn.Module):
    def __init__(self, device, is_eval=False, tap_layer=4):
        super().__init__()
        model, _, _ = load_model_and_preprocess("blip2_feature_extractor", model_type="pretrain", is_eval=is_eval, device=device)
        self.model = model.to(device)
        self.device = device
        self.tap_layer = tap_layer
        self._intermediate = None
        self.model.Qformer.bert.encoder.layer[tap_layer - 1].register_forward_hook(self._hook)

    def _hook(self, module, inp, out): self._intermediate = out[0]

    def forward(self, images, prompts, descs):
        B = images.size(0)
        images = images.to(self.device)
        with torch.no_grad():
            with self.model.maybe_autocast():
                img_emb = self.model.ln_vision(self.model.visual_encoder(images))
            img_emb = img_emb.float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=self.device)
        query_tokens = self.model.query_tokens.expand(B, -1, -1)
        tok_d = self.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True).to(self.device)
        t_out = self.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
        text_feats = self.model.text_proj(t_out.last_hidden_state[:, 0, :])
        tok_p = self.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        q_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=self.device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        mm_out = self.model.Qformer.bert(tok_p.input_ids, query_embeds=query_tokens, attention_mask=mm_mask, encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True)
        mm_q = mm_out.last_hidden_state[:, :query_tokens.size(1), :]
        mm_mean = mm_q.mean(dim=1)
        inter_q = self._intermediate[:, :query_tokens.size(1), :]
        return text_feats.float(), mm_mean.float(), inter_q.float()

@torch.no_grad()
def evaluate(qformer, regressor_mm, loader):
    qformer.eval(); regressor_mm.eval()
    preds, gts = [], []
    for batch in tqdm(loader, desc="Eval"):
        imgs = batch["images"].to(device)
        prompts = batch["prompts"]
        descs_ = batch["descs"]
        gt = batch["gt_scores"].to(device)
        _, mm_mean, _ = qformer(imgs, prompts, descs_)
        pred_mm = regressor_mm(mm_mean).squeeze(-1)
        preds.append(pred_mm.cpu()); gts.append(gt.cpu())
    preds = torch.cat(preds).numpy(); gts = torch.cat(gts).numpy()
    return spearmanr_numpy(preds, gts)

SPLIT_BASE   = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important_split_files/important split files"
DATASET_BASE = "/home/ovais/QFormer_IQA_TTA/remote_mirror/media/parth/021f75bf-bae8-49ef-86a5-28ca19171835/parth/dataset"
CROSS = [
    {"name": "EvalMI-Test", "csv": "/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_test_full_gen_responses_PT1.csv", "img_root": "/home/ovais/EvalMi-50K/AIGI2025"},
    {"name": "Q-Eval",  "csv": f"{SPLIT_BASE}/QEval_new/qeval_test_full_gen_responses_PT1_clean.csv", "img_root": f"{DATASET_BASE}/Q-Eval-100K"},
    {"name": "A20K",    "csv": f"{SPLIT_BASE}/A20K_new/A20k_test_full_PT1_clean.csv", "img_root": f"{DATASET_BASE}/agiqa-20k/AIGCQA-30K-Image"},
    {"name": "AGHIQA",  "csv": f"{SPLIT_BASE}/AGHI-QA/aghiqa_test_full_gen_responses_PT1.csv", "img_root": f"{DATASET_BASE}/AGHI-QA/images/images"},
]

results = {}
for layer in [2, 4, 6, 8, 10, 12]:
    print(f"\n==== LAYER {layer} ====")
    ckpt_path = f"/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_simplelinear_layer{layer}_seed42/best_layer{layer}.pth"
    if not os.path.exists(ckpt_path):
        print(f"Skipping {layer}, checkpoint not found.")
        continue
    
    qformer = QformerWrapper(device=device, is_eval=True, tap_layer=layer).to(device)
    regressor_mm = Regressor(QFORMER_DIM, 256).to(device)
    
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    qformer.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    qformer.model.query_tokens.data.copy_(ckpt["query_tokens"].to(device))
    regressor_mm.load_state_dict(ckpt["regressor_mm"])
    
    layer_res = {}
    for ds in CROSS:
        if not os.path.exists(ds["csv"]): continue
        test_ds = QFormerQualityDataset(csv_path=ds["csv"], img_root=ds["img_root"])
        test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, collate_fn=collate_fn, num_workers=4)
        srcc = evaluate(qformer, regressor_mm, test_loader)
        print(f"  {ds['name']} SRCC: {srcc:.4f}")
        layer_res[ds["name"]] = srcc
    results[layer] = layer_res

import json
with open("/home/ovais/QFormer_IQA_TTA/training/pretrain/4desc_variants/simplelinear_benchmark_results.json", "w") as f:
    json.dump(results, f, indent=4)
