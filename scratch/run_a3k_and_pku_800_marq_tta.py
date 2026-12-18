#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Step 3 & Step 4 for AGIQA-3K (800) and PKU-AIGIQA-4K (800):
  1. Encodes the 4-aspect Llama-3.2-11B descriptions via `EVA01-g-14` (1024D) -> Supervised `AE-50` (`[800, 4, 50]`).
  2. Extracts frozen `EVA-CLIP ViT-g/14` visual patch tokens (`[800, 257, 1408]`).
  3. Evaluates our locked `MARQ-TTA` system (`qformer_l10only_meanpool_seq.pth` + `metanet_clean_pureret_with_ycos_384d.pth`)
     against Overall MOS (`gt_score`) across Steps `s in {0, 1, 5, 10, 15, 20, 25}` and `beta in [0.00, 1.00]`.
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
from ablation_clean_384d_unshared_metanet import CleanMetaNet
from run_pipeline_a_sequential_l10only_meanpool import (
    L10OnlyMeanPoolQFormer,
    pretokenize_split_batches,
    EVAL_STEPS,
)
from run_clean_constant_beta_pureret_no_ycos_384d_tta import extract_stage1_features_pureret
from run_clean_constant_beta_pureret_with_ycos_384d_tta import run_strict_4loss_episodic_tta_with_ycos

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


def extract_ae50_embeddings(df_merged, ae50_pt_path, device):
    if os.path.exists(ae50_pt_path):
        emb_dict = torch.load(ae50_pt_path, map_location="cpu", weights_only=False)
        if all(str(n) in emb_dict for n in df_merged["image_name"].tolist()):
            print(f"Loaded cached AE-50 embeddings ({len(emb_dict)}) from {ae50_pt_path}", flush=True)
            return emb_dict

    print(f"Extracting EVA01-g-14 (1024D) -> Supervised AE-50 (4x50D) -> {ae50_pt_path}...", flush=True)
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
        s50 = torch.stack(b_50, dim=1)
        for idx, nm in enumerate(names):
            emb_dict[nm] = s50[idx]

    torch.save(emb_dict, ae50_pt_path)
    del clip_model
    torch.cuda.empty_cache()
    print(f"Saved {len(emb_dict)} [4, 50] AE-50 embeddings to {ae50_pt_path}", flush=True)
    return emb_dict


def build_data_dict(df_merged, img_dir, vit_cache_pt, ae50_emb, device, batch_size=64):
    img_names = df_merged["image_name"].astype(str).tolist()
    vit_cache = {}
    if os.path.exists(vit_cache_pt):
        vit_cache = torch.load(vit_cache_pt, map_location="cpu", weights_only=False)

    missing_names = [n for n in img_names if n not in vit_cache]
    if missing_names:
        print(f"Extracting EVA-CLIP ViT-g/14 visual tokens for {len(missing_names)} images -> {vit_cache_pt}...", flush=True)
        vis_model, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor",
            model_type="pretrain",
            is_eval=True,
            device=device,
        )
        vis_model.eval()
        ds = SimpleImageDataset(img_dir, missing_names)
        loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
        with torch.no_grad():
            for nms, imgs in tqdm(loader, desc="EVA-CLIP ViT-g/14"):
                imgs = imgs.to(device)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    img_emb_half = vis_model.ln_vision(vis_model.visual_encoder(imgs))
                for idx_i, nm in enumerate(nms):
                    vit_cache[str(nm)] = img_emb_half[idx_i].half().cpu()
        torch.save(vit_cache, vit_cache_pt)
        del vis_model
        torch.cuda.empty_cache()
        print(f"Saved ViT cache ({len(vit_cache)} images) to {vit_cache_pt}", flush=True)

    N = len(df_merged)
    gt_all = torch.tensor(df_merged["gt_score"].values, dtype=torch.float32)
    prompts_all = df_merged["prompt"].fillna("").astype(str).tolist()
    tgt_embs_all = torch.stack([ae50_emb[str(n)].float() for n in img_names], dim=0)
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

    return {
        "df": df_merged.reset_index(drop=True),
        "gt": gt_all,
        "t_prompt": torch.zeros((N, 768), dtype=torch.float32),
        "v_qformer": torch.zeros((N, 768), dtype=torch.float32),
        "y_aspect_txt_reg": torch.zeros((N, 4), dtype=torch.float32),
        "pred_zs": torch.zeros(N, dtype=torch.float32),
        "S1_pt_gen": torch.zeros(N, dtype=torch.float32),
        "cached_batches": cached_batches,
    }


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load AGIQA-3K (800)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_pt1_csv = os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv")
    a3k_4desc_csv = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    df_a3k_base = pd.read_csv(a3k_pt1_csv)
    df_a3k_qwen = df_a3k_base.copy()
    df_a3k_qwen["gen_answer"] = df_a3k_qwen["qwen_gen_answer"].fillna(df_a3k_qwen["pt1_gen_answer"])
    df_a3k_qwen = load_per_aspect_desc_df(df_a3k_qwen, a3k_4desc_csv)

    df_a3k_pt1 = df_a3k_base.copy()
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(df_a3k_pt1, a3k_4desc_csv)

    a3k_emb = extract_ae50_embeddings(df_a3k_qwen, os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), device)
    d_a3k_qwen = build_data_dict(df_a3k_qwen, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)
    d_a3k_pt1 = build_data_dict(df_a3k_pt1, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device)

    eval_splits = [
        ("AGIQA-3K (800, Qwen8B+Llama11B)", d_a3k_qwen),
        ("AGIQA-3K (800, PT1+Llama11B)", d_a3k_pt1),
    ]

    # 2. Load PKU-AIGIQA-4K (800) if completed
    pku_dir = "/home/ovais/QFormer_IQA_TTA/dataset/pku_aigiqa4k_800"
    pku_pt1_csv = os.path.join(pku_dir, "pku_800_PT1_normalized.csv")
    pku_4desc_csv = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/PKU_AIGIQA4K_800_4desc.csv"
    pku_emb = {}
    if os.path.exists(pku_pt1_csv) and os.path.exists(pku_4desc_csv):
        df_pku = load_per_aspect_desc_df(pd.read_csv(pku_pt1_csv), pku_4desc_csv)
        pku_emb = extract_ae50_embeddings(df_pku, os.path.join(pku_dir, "pku_800_ae50_embeddings.pt"), device)
        d_pku = build_data_dict(df_pku, os.path.join(pku_dir, "images"), os.path.join(pku_dir, "pku_800_vit_cache.pt"), pku_emb, device)
        eval_splits.append(("PKU-AIGIQA-4K (800)", d_pku))

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb, **pku_emb}
    galleries = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)

    qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
    model.eval()

    meta_ckpt = os.path.join(OUT_DIR, "metanet_clean_pureret_with_ycos_384d.pth")
    meta_net = CleanMetaNet(use_shared=False, use_cos_in_gate=False, hidden_dim=128, dropout=0.15, temp=0.65).to(device)
    meta_net.load_state_dict(torch.load(meta_ckpt, map_location=device, weights_only=False))
    meta_net.eval()

    rows = []
    for ds_name, d_sp in eval_splits:
        print(f"\n==================== Running MARQ-TTA on {ds_name} ====================", flush=True)
        tok_sp = pretokenize_split_batches(model, d_sp)
        extract_stage1_features_pureret(model, d_sp, tok_sp, merged_emb, galleries, device, mask_self=False)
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

    out_csv = os.path.join(OUT_DIR, "a3k_and_pku4k_800_marq_tta_results.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"\n✓ Saved AGIQA-3K & PKU-AIGIQA-4K (800) MARQ-TTA results to {out_csv} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
