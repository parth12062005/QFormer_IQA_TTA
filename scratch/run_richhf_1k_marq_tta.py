#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Step 3 & Step 4 for RichHF-18K (1,000 Random Images, Overall MOS Only):
  1. Encodes the 4-aspect Llama-3.2-11B descriptions (`RichHF_1k_4desc.csv`) via `EVA01-g-14` (1024D)
     and projects through the frozen Supervised Linear Autoencoder (`linear50`) -> `[1000, 4, 50]`.
  2. Extracts frozen `EVA-CLIP ViT-g/14` visual patch tokens (`[1000, 257, 1408]`) for the 1,000 images.
  3. Evaluates our locked `MARQ-TTA` system (`qformer_l10only_meanpool_seq.pth` + `metanet_clean_pureret_with_ycos_384d.pth`)
     against Overall MOS (`gt_score`) on both:
       - `RichHF-18K (1000)` (full 1,000 random sample)
       - `RichHF-18K (800)`  (balanced N=800 subset, seed=42, matching the 4x800 OOD table)
     across Steps `s in {0, 1, 5, 10, 15, 20, 25}` and `beta in [0.00, 1.00]`.
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import open_clip
from lavis.models import load_model_and_preprocess

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    compute_srcc_plcc,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    OUT_DIR,
)
from train_eval_4aspect_metagate import load_per_aspect_desc_df
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import subsample_cached_data_dict
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import run_strict_4loss_episodic_tta_with_ycos

RICHHF_DIR = "/home/ovais/QFormer_IQA_TTA/dataset/richhf_1k"
IMG_DIR = os.path.join(RICHHF_DIR, "images")
PT1_CSV = os.path.join(RICHHF_DIR, "richhf_1k_PT1_normalized.csv")
DESC4_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/RichHF_1k_4desc.csv"
RICHHF_AE50_PT = os.path.join(RICHHF_DIR, "richhf_1k_ae50_embeddings.pt")
RICHHF_VIT_CACHE_PT = os.path.join(RICHHF_DIR, "richhf_1k_vit_cache.pt")
RICHHF_RESULTS_CSV = os.path.join(OUT_DIR, "richhf_1k_marq_tta_results.csv")
LINEAR_DIR = "/home/ovais/xaigd_work/evalmi_10_samples/linear50"

ASPECTS = [
    ("technical", "Technical Quality"),
    ("aesthetics", "Aesthetics"),
    ("naturalness", "Naturalness"),
    ("defects", "Generated Defects"),
]

BETA_GRID = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
ALL_STEPS = (0,) + tuple(EVAL_STEPS)


class SimpleImageDataset(Dataset):
    def __init__(self, img_dir, img_names):
        self.img_dir = img_dir
        self.img_names = list(img_names)
        self.tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])

    def __len__(self):
        return len(self.img_names)

    def __getitem__(self, idx):
        nm = self.img_names[idx]
        p = os.path.join(self.img_dir, nm)
        im = Image.open(p).convert("RGB")
        return nm, self.tf(im)


def extract_richhf_ae50_embeddings(df_merged, device):
    if os.path.exists(RICHHF_AE50_PT):
        emb_dict = torch.load(RICHHF_AE50_PT, map_location="cpu", weights_only=False)
        if all(str(n) in emb_dict for n in df_merged["image_name"].tolist()):
            print(f"Loaded cached AE-50 embeddings ({len(emb_dict)}) from {RICHHF_AE50_PT}", flush=True)
            return emb_dict

    print(f"Extracting EVA01-g-14 (1024D) -> Supervised AE-50 (4x50D) for {len(df_merged)} RichHF-1K images...", flush=True)
    clip_model, _, _ = open_clip.create_model_and_transforms("EVA01-g-14", pretrained="laion400m_s11b_b41k")
    clip_model = clip_model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("EVA01-g-14")

    lin_tf = {}
    for short_name, _ in ASPECTS:
        ckpt = torch.load(os.path.join(LINEAR_DIR, f"{short_name}_encoder_transform.pt"), map_location=device, weights_only=False)
        lin_tf[short_name] = {
            "weight": ckpt["weight"].to(device),
            "bias": ckpt["bias"].to(device),
        }

    emb_dict = {}
    bs = 64
    for i in range(0, len(df_merged), bs):
        sub = df_merged.iloc[i : i + bs]
        names = sub["image_name"].astype(str).tolist()
        b_50 = []
        for short_name, col_name in ASPECTS:
            texts = sub[col_name].fillna("No description available.").astype(str).tolist()
            toks = tokenizer(texts).to(device)
            with torch.no_grad():
                f1024 = F.normalize(clip_model.encode_text(toks).float(), dim=-1)
                w = lin_tf[short_name]["weight"]
                b = lin_tf[short_name]["bias"]
                f50 = f1024 @ w.T + b
            b_50.append(f50.cpu())
        s50 = torch.stack(b_50, dim=1)  # [B, 4, 50]
        for idx, nm in enumerate(names):
            emb_dict[nm] = s50[idx]

    torch.save(emb_dict, RICHHF_AE50_PT)
    del clip_model
    torch.cuda.empty_cache()
    print(f"Saved {len(emb_dict)} RichHF-1K [4, 50] AE-50 embeddings to {RICHHF_AE50_PT}", flush=True)
    return emb_dict


from lavis.models import load_model_and_preprocess


def build_richhf_data_dict(df_merged, richhf_emb, device, batch_size=64):
    img_names = df_merged["image_name"].astype(str).tolist()
    vit_cache = {}
    if os.path.exists(RICHHF_VIT_CACHE_PT):
        vit_cache = torch.load(RICHHF_VIT_CACHE_PT, map_location="cpu", weights_only=False)

    missing_names = [n for n in img_names if n not in vit_cache]
    if missing_names:
        print(f"Extracting EVA-CLIP ViT-g/14 visual tokens for {len(missing_names)} RichHF-1K images...", flush=True)
        vis_model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=True,
            device=device,
        )
        vis_model.eval()
        ds = SimpleImageDataset(IMG_DIR, missing_names)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
        with torch.no_grad():
            for nms, imgs in tqdm(loader, desc="EVA-CLIP ViT-g/14 RichHF-1K"):
                imgs = imgs.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    img_emb_half = vis_model.ln_vision(vis_model.visual_encoder(imgs))
                for idx_i, nm in enumerate(nms):
                    vit_cache[str(nm)] = img_emb_half[idx_i].half().cpu()
        torch.save(vit_cache, RICHHF_VIT_CACHE_PT)
        del vis_model
        torch.cuda.empty_cache()
        print(f"Saved ViT cache ({len(vit_cache)} images) to {RICHHF_VIT_CACHE_PT}", flush=True)

    N = len(df_merged)
    gt_all = torch.tensor(df_merged["gt_score"].values, dtype=torch.float32)
    prompts_all = df_merged["prompt"].fillna("").astype(str).tolist()
    tgt_embs_all = torch.stack([richhf_emb[str(n)].float() for n in img_names], dim=0)  # [N, 4, 50]
    has_emb_all = torch.ones(N, dtype=torch.bool)

    cached_batches = []
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        loc_idxs = torch.arange(start, end, dtype=torch.long)
        b_names = img_names[start:end]
        img_emb_b = torch.stack([vit_cache[n].float() for n in b_names], dim=0)
        cached_batches.append({
            "idxs": loc_idxs,
            "img_emb": img_emb_b,
            "prompts": prompts_all[start:end],
            "gt": gt_all[start:end],
            "tgt_embs": tgt_embs_all[start:end],
            "has_emb": has_emb_all[start:end],
            "pred_zs": torch.zeros(end - start, dtype=torch.float32),
            "text_feat_fixed": torch.zeros((end - start, 256), dtype=torch.float32),
            "d4_vec": torch.zeros((end - start, 4), dtype=torch.float32),
            "d10_vec": torch.zeros((end - start, 4), dtype=torch.float32),
        })

    d_dict = {
        "df": df_merged.reset_index(drop=True),
        "gt": gt_all,
        "t_prompt": torch.zeros((N, 768), dtype=torch.float32),
        "v_qformer": torch.zeros((N, 768), dtype=torch.float32),
        "v_vit_cls": torch.zeros((N, 1408), dtype=torch.float32),
        "y_aspect_ret_bert": torch.zeros((N, 4), dtype=torch.float32),
        "y_aspect_ret_ae50": torch.zeros((N, 4), dtype=torch.float32),
        "y_aspect_txt_reg": torch.zeros((N, 4), dtype=torch.float32),
        "y_aspect_fused": torch.zeros((N, 4), dtype=torch.float32),
        "sim_bert_top": torch.zeros((N, 4), dtype=torch.float32),
        "sim_ae50_top": torch.zeros((N, 4), dtype=torch.float32),
        "disc_l4": torch.zeros((N, 4), dtype=torch.float32),
        "disc_l10": torch.zeros((N, 4), dtype=torch.float32),
        "pred_zs": torch.zeros(N, dtype=torch.float32),
        "S1_pt_gen": torch.zeros(N, dtype=torch.float32),
        "S2_rc_gen": torch.zeros(N, dtype=torch.float32),
        "S3_pt_4d": torch.zeros(N, dtype=torch.float32),
        "cached_batches": cached_batches,
    }
    return d_dict


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    df_base = pd.read_csv(PT1_CSV)
    df_merged = load_per_aspect_desc_df(df_base, DESC4_CSV)
    print(f"Loaded RichHF-1K merged DataFrame: {len(df_merged)} rows", flush=True)

    richhf_emb = extract_richhf_ae50_embeddings(df_merged, device)
    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **richhf_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

    d_richhf_1000 = build_richhf_data_dict(df_merged, richhf_emb, device, batch_size=64)

    # Load Locked Stage-0 Q-Former & Finalized Stage-1 CleanMetaNet
    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()
    rng_800 = np.random.RandomState(SEED)
    idx_800 = np.sort(rng_800.choice(len(df_merged), size=800, replace=False))
    d_richhf_800 = subsample_cached_data_dict(d_richhf_1000, idx_800, batch_size=64)

    eval_splits = [
        ("RichHF-18K (1000)", d_richhf_1000),
        ("RichHF-18K (800)", d_richhf_800),
    ]

    rows = []
    for ds_name, d_sp in eval_splits:
        print(f"\n==================== Running MARQ-TTA on {ds_name} ====================", flush=True)
        tok_sp = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(
            model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=False
        )
        with torch.no_grad():
            w_dev, _, _, _, _, _ = meta_net(d_sp["t_prompt"].to(device), d_sp["v_qformer"].to(device))
            w_asp_np = w_dev.cpu().numpy()
        pure_dict, y_mg4_np, y_pri_np, y_cos_np = run_strict_4loss_episodic_tta_with_ycos(
            model, meta_net, d_sp, tok_sp, device, lr=1e-3
        )
        gt_np = d_sp["gt"].numpy()
        pred_zs_np = d_sp["pred_zs"].numpy()
        s1_np = d_sp["S1_pt_gen"].numpy()

        zs_srcc, zs_plcc = compute_srcc_plcc(pred_zs_np, gt_np)
        s1_srcc, s1_plcc = compute_srcc_plcc(s1_np, gt_np)
        ycos_srcc, ycos_plcc = compute_srcc_plcc(y_cos_np, gt_np)
        mg4_srcc, mg4_plcc = compute_srcc_plcc(y_mg4_np, gt_np)
        pri_srcc, pri_plcc = compute_srcc_plcc(y_pri_np, gt_np)

        print(
            f"  Zero-Shot (Visual): SRCC={zs_srcc:.4f} / PLCC={zs_plcc:.4f}\n"
            f"  Holistic Text (S1): SRCC={s1_srcc:.4f} / PLCC={s1_plcc:.4f}\n"
            f"  128D Cosine (ycos): SRCC={ycos_srcc:.4f} / PLCC={ycos_plcc:.4f}\n"
            f"  Stage 1 MG4:        SRCC={mg4_srcc:.4f} / PLCC={mg4_plcc:.4f}\n"
            f"  Stage 1 Prior:      SRCC={pri_srcc:.4f} / PLCC={pri_plcc:.4f}\n"
            f"  Mean Aspect Gate Weights [Tech, Aes, Nat, Def]: {np.round(w_asp_np.mean(axis=0), 4)}",
            flush=True,
        )

        for b_val in BETA_GRID:
            row = {
                "dataset": ds_name,
                "beta": round(float(b_val), 2),
                "zs_srcc": round(zs_srcc, 4),
                "zs_plcc": round(zs_plcc, 4),
                "s1_holistic_srcc": round(s1_srcc, 4),
                "s1_holistic_plcc": round(s1_plcc, 4),
                "mg4_srcc": round(mg4_srcc, 4),
                "mg4_plcc": round(mg4_plcc, 4),
                "prior_srcc": round(pri_srcc, 4),
                "prior_plcc": round(pri_plcc, 4),
            }
            best_s, best_p, best_st = -1e9, -1e9, 0
            for st in ALL_STEPS:
                p_pure = pred_zs_np if st == 0 else pure_dict[st]
                p_tta = (1.0 - float(b_val)) * p_pure + float(b_val) * y_pri_np
                s_tta, l_tta = compute_srcc_plcc(p_tta, gt_np)
                row[f"step{st:02d}_srcc"] = round(s_tta, 4)
                row[f"step{st:02d}_plcc"] = round(l_tta, 4)
                if s_tta > best_s:
                    best_s, best_p, best_st = s_tta, l_tta, st

            row["best_step"] = int(best_st)
            row["best_srcc"] = round(best_s, 4)
            row["best_plcc"] = round(best_p, 4)
            row["delta_srcc_vs_zs"] = round(best_s - zs_srcc, 4)
            row["delta_s25_srcc_vs_zs"] = round(row["step25_srcc"] - zs_srcc, 4)
            print(
                f"  beta={b_val:0.2f} | S00={row['step00_srcc']:.4f}/{row['step00_plcc']:.4f} | "
                f"S05={row['step05_srcc']:.4f}/{row['step05_plcc']:.4f} | "
                f"S10={row['step10_srcc']:.4f}/{row['step10_plcc']:.4f} | "
                f"S15={row['step15_srcc']:.4f}/{row['step15_plcc']:.4f} | "
                f"S20={row['step20_srcc']:.4f}/{row['step20_plcc']:.4f} | "
                f"S25={row['step25_srcc']:.4f}/{row['step25_plcc']:.4f} (dS25={row['delta_s25_srcc_vs_zs']:+.4f}) | "
                f"Peak={row['best_srcc']:.4f}/{row['best_plcc']:.4f}(@S{int(row['best_step']):02d}, dPeak={row['delta_srcc_vs_zs']:+.4f})",
                flush=True,
            )
            rows.append(row)

    pd.DataFrame(rows).to_csv(RICHHF_RESULTS_CSV, index=False)
    print(f"\n✓ Saved RichHF-18K MARQ-TTA evaluation results to {RICHHF_RESULTS_CSV} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
