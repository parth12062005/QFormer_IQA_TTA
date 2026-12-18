#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Step 1: Zero-Leakage Unified Feature & Dataset Pack Extraction
==============================================================
Extracts compact, aligned embeddings for ALL representations studied in:
  "Classification vs. Retrieval Embeddings for MARQ-TTA"

Representations extracted per dataset split:
  - `v_vit_cls`   : [N, 1408] Normalized ViT-g/14 penultimate [CLS] token (Variant B)
  - `v_vit_pmean` : [N, 1408] Normalized ViT-g/14 spatial patch mean (1:257)
  - `v_vit_pstd`  : [N, 1408] Normalized ViT-g/14 spatial patch std  (1:257, texture/sharpness proxy)
  - `v_eva`       : [N, 1024] Normalized EVA01-g-14 visual projection-head output (Variant A)
  - `t_eva`       : [N, 1024] Normalized EVA01-g-14 prompt text embedding
  - `v_qformer`   : [N, 768]  Normalized Layer-12 Q-Former mean-pooled query vector (MARQ-TTA visual state)
  - `t_prompt`    : [N, 768]  Normalized Q-Former BERT [CLS] prompt embedding

Strict Zero-Leakage Partitioning:
  - `split_evalmi_gal3000.pt`   : Exact 3,000 MARQ-TTA Reference Retrieval Bank (galleries_4aspect_3000.pt)
  - `split_evalmi_cat3000.pt`   : 3,000 Categorized EvalMI images (7 distortion categories; 70/10/20 train/val/test)
  - `split_evalmi_sup_train.pt` : 7,000 EvalMI images (6,000 train / 1,000 val) STRICTLY DISJOINT from
                                  gal3000, cat3000, and all test splits!
  - `split_synartifact.pt`      : 1,310 SynArtifact images (1,045 train / 265 val) w/ MOS + artifact + num_cues severity
  - `eval_splits_packed.pt`     : EvalMI-Val (800), AGHI-QA (800), A20K (1320), A3K (800), Q-Eval-Sub (504), HPDv2 (800)
  - `ttaiqa_dist_pairs_packed.pt`: Content-constant low vs high blur/noise/jpeg distortion pairs
"""

import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["MPLCONFIGDIR"] = "/tmp/mpl_cache"

import gc
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import open_clip
from lavis.models import load_model_and_preprocess

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import EMBEDDINGS_PT, CROSS_EMBEDDINGS_PT, OUT_DIR
from train_eval_4aspect_metagate import load_per_aspect_desc_df
from train_eval_metanet_full3k_ae50_softmax import (
    GALLERY_CACHE_PT,
    EVALMI_METAGATE_BUNDLE_PT,
    HPD_FEATURES_CACHE_PT,
    SEED,
    set_seed,
)
from eval_balanced_800_all_datasets import EVALMI_VAL800_CACHE_PT, prepare_hpd_800_split
from eval_hpd_benchmark import HPD_CSV
from run_finalized_evaclip_3loss_metanet_2loss_tta_best_of_all_v2 import attach_full3000_ae50_softmax_clean
from run_pipeline_a_sequential_l10only_meanpool import L10OnlyMeanPoolQFormer, pretokenize_split_batches
from run_a3k_and_pku_800_marq_tta import build_data_dict

RES_DATA_DIR = "/home/ovais/QFormer_IQA_TTA/research_cls_vs_ret/data"
os.makedirs(RES_DATA_DIR, exist_ok=True)


class PathImageDataset(Dataset):
    def __init__(self, paths):
        self.paths = list(paths)
        self.tf = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        im = Image.open(p).convert("RGB")
        return idx, self.tf(im)


@torch.no_grad()
def encode_raw_vit_from_paths(paths, device, batch_size=64):
    blip_full, _, _ = load_model_and_preprocess(
        name="blip2_feature_extractor", model_type="pretrain", is_eval=True, device=device
    )
    blip_full.eval()
    ds = PathImageDataset(paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    N = len(paths)
    embs = torch.zeros((N, 257, 1408), dtype=torch.float16)
    for idxs, imgs in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=True, dtype=torch.float16):
            feat = blip_full.ln_vision(blip_full.visual_encoder(imgs))
        embs[idxs] = feat.half().cpu()
    del blip_full
    torch.cuda.empty_cache()
    return embs


@torch.no_grad()
def extract_rep_bundle_from_vit_tokens(
    img_tokens_fp16, prompts, qf_model, eva_model, eva_tok, device, batch_size=64, gt=None, meta=None
):
    """Given [N, 257, 1408] ViT tokens + prompts, returns normalized vectors across all backbones."""
    N = len(prompts)
    qf_model.eval()
    eva_model.eval()
    vis_head = eva_model.visual.trunk.head

    v_vit_cls = torch.zeros((N, 1408), dtype=torch.float32)
    v_vit_pmean = torch.zeros((N, 1408), dtype=torch.float32)
    v_vit_pstd = torch.zeros((N, 1408), dtype=torch.float32)
    v_eva = torch.zeros((N, 1024), dtype=torch.float32)
    t_eva = torch.zeros((N, 1024), dtype=torch.float32)
    v_qformer = torch.zeros((N, 768), dtype=torch.float32)
    t_prompt = torch.zeros((N, 768), dtype=torch.float32)
    pred_zs = torch.zeros((N,), dtype=torch.float32)

    # Text features
    for i0 in range(0, N, 128):
        i1 = min(i0 + 128, N)
        b_prompts = [str(x) if x is not None else "" for x in prompts[i0:i1]]
        tok_e = eva_tok(b_prompts).to(device)
        t_eva[i0:i1] = F.normalize(eva_model.encode_text(tok_e).float(), dim=-1).cpu()

        tcls, _, _ = qf_model.encode_text_batch(b_prompts)
        t_prompt[i0:i1] = tcls.cpu()

    # Visual + Q-Former multimodal features
    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        tok_raw = img_tokens_fp16[i0:i1].to(device, dtype=torch.float32, non_blocking=True)
        cls_raw = tok_raw[:, 0, :]
        patch_raw = tok_raw[:, 1:, :]
        v_vit_cls[i0:i1] = F.normalize(cls_raw, dim=-1).cpu()
        v_vit_pmean[i0:i1] = F.normalize(patch_raw.mean(dim=1), dim=-1).cpu()
        v_vit_pstd[i0:i1] = F.normalize(patch_raw.std(dim=1), dim=-1).cpu()
        v_eva[i0:i1] = F.normalize(vis_head(cls_raw).float(), dim=-1).cpu()

        b_prompts = [str(x) if x is not None else "" for x in prompts[i0:i1]]
        tok_p = qf_model.model.tokenizer(
            b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=128
        ).to(device)
        q_atts = torch.ones((i1 - i0, 32), dtype=torch.long, device=device)
        mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
        out = qf_model.forward_cached_batch(tok_raw, tok_p.input_ids, mm_mask, need_l10=False, need_itc=False)
        pred_zs[i0:i1] = out["pred_mm"].cpu()
        v_qformer[i0:i1] = F.normalize(out["mm_mean"], dim=-1).cpu()

    res = {
        "v_vit_cls": v_vit_cls,
        "v_vit_pmean": v_vit_pmean,
        "v_vit_pstd": v_vit_pstd,
        "v_eva": v_eva,
        "t_eva": t_eva,
        "v_qformer": v_qformer,
        "t_prompt": t_prompt,
        "pred_zs": pred_zs,
        "prompt": list(prompts),
    }
    if gt is not None:
        res["gt"] = torch.as_tensor(gt, dtype=torch.float32).clone()
    if meta:
        res.update(meta)
    return res


def parse_synartifact_type(coarse_str, has_art):
    if not has_art:
        return 0  # no_artifact
    s = str(coarse_str).lower()
    has_def = "distorted and deformed" in s
    has_om = "omitted component" in s or "extra component" in s
    if has_def and not has_om:
        return 1  # deformed
    if has_om and not has_def:
        return 2  # omitted_or_extra
    return 3      # multi_or_other


def main():
    t0 = time.time()
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[01_prepare_all_features] device={device}", flush=True)

    # 1. Load Models
    qf_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
    qf_model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
    qf_model.load_state_dict(torch.load(qf_ckpt, map_location=device, weights_only=False))
    qf_model.eval()

    eva_model, _, _ = open_clip.create_model_and_transforms(
        "EVA01-g-14", pretrained="laion400m_s11b_b41k", device=device
    )
    eva_model.eval()
    eva_tok = open_clip.get_tokenizer("EVA01-g-14")
    print("Loaded L10OnlyMeanPoolQFormer & EVA01-g-14 cleanly.", flush=True)

    # 2. Extract SynArtifact (raw images on disk)
    df_syn = pd.read_csv("/home/ovais/QFormer_IQA_TTA/dataset/mllm_sft_descriptions/synartifact_raw_manifest.csv")
    print(f"[SynArtifact] Encoding {len(df_syn)} raw images through ViT-g/14...", flush=True)
    syn_vit = encode_raw_vit_from_paths(df_syn["image_path"].tolist(), device, batch_size=64)
    syn_types = [parse_synartifact_type(r["coarse_annotations"], r["has_artifact"]) for _, r in df_syn.iterrows()]
    syn_pack = extract_rep_bundle_from_vit_tokens(
        syn_vit,
        df_syn["prompt"].fillna("").astype(str).tolist(),
        qf_model, eva_model, eva_tok, device,
        gt=df_syn["gt_score"].values,
        meta={
            "image_name": df_syn["image_id"].astype(str).tolist(),
            "has_artifact": torch.tensor(df_syn["has_artifact"].astype(int).values, dtype=torch.long),
            "num_cues": torch.tensor(df_syn["num_cues"].values, dtype=torch.float32),
            "defect_type": torch.tensor(syn_types, dtype=torch.long),
            "defect_type_names": ["no_artifact", "deformed", "omitted_or_extra", "multi_or_other"],
            "split_role": torch.tensor([0 if s == "train" else 1 for s in df_syn["split"]], dtype=torch.long),
        },
    )
    torch.save(syn_pack, os.path.join(RES_DATA_DIR, "split_synartifact.pt"))
    del syn_vit
    print(f"Saved split_synartifact.pt ({len(df_syn)} samples).", flush=True)

    # 3. Extract EvalMI-Gal3000, EvalMI-Cat3000, EvalMI-SupTrain from cached 32k ViT bundle
    gal_obj = torch.load(GALLERY_CACHE_PT, map_location="cpu", weights_only=False)
    gal_names = [str(x).strip() for x in gal_obj["gal_names"]]
    gal_name_set = set(gal_names)

    df_cat = pd.read_csv("/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_3000_prototypes_clean_categorized.csv")
    df_cat["image_name"] = df_cat["image_name"].astype(str).str.strip()
    cat_names_list = df_cat["image_name"].tolist()
    cat_name_set = set(cat_names_list)
    cat_vocab = sorted(df_cat["error_category"].unique().tolist())
    cat_to_id = {c: i for i, c in enumerate(cat_vocab)}
    cat_name_to_id = {nm: cat_to_id[c] for nm, c in zip(cat_names_list, df_cat["error_category"])}

    df_tr_full = pd.read_csv("/home/ovais/QFormer_IQA_TTA/Evalmi_new/evalmi_train_full_gen_responses_PT1_clean.csv")
    df_tr_full["image_name"] = df_tr_full["image_name"].astype(str).str.strip()
    tr_row_map = {
        str(r["image_name"]): (str(r["prompt"]), float(r["gt_score"]), str(r["gen_answer"]))
        for _, r in df_tr_full.iterrows()
    }

    emb_evalmi = torch.load(EMBEDDINGS_PT, map_location="cpu", weights_only=False)

    print("[EvalMI-32K] Loading evalmi_train_full32k_vit_cache.pt once...", flush=True)
    vit32k = torch.load("/home/ovais/QFormer_IQA_TTA/scratch/evalmi_train_full32k_vit_cache.pt", map_location="cpu", weights_only=False)
    names32k = [str(x).strip() for x in vit32k["image_names"]]
    name32k_to_idx = {nm: i for i, nm in enumerate(names32k)}
    embs32k = vit32k["img_embs_fp16"]

    # 3A: Gal3000
    gal_idx = [name32k_to_idx[nm] for nm in gal_names]
    gal_vit = embs32k[gal_idx]
    gal_prompts = [tr_row_map[nm][0] if nm in tr_row_map else "" for nm in gal_names]
    gal_gen = [tr_row_map[nm][2] if nm in tr_row_map else "" for nm in gal_names]
    gal_pack = extract_rep_bundle_from_vit_tokens(
        gal_vit, gal_prompts, qf_model, eva_model, eva_tok, device,
        gt=gal_obj["G_mos"].numpy(),
        meta={
            "image_name": gal_names,
            "ae50": torch.stack([gal_obj["G_ae50"][k].cpu() for k in range(4)], dim=1),  # [3000, 4, 50]
            "label_cat": torch.tensor([cat_name_to_id.get(nm, -1) for nm in gal_names], dtype=torch.long),
            "cat_names": cat_vocab,
        },
    )
    _, tfeat_gal, pt_gal = qf_model.encode_text_batch(gal_gen)
    gal_pack["S1_pt_gen"] = pt_gal.cpu()
    gal_pack["tfeat_qdesc"] = tfeat_gal.cpu()
    torch.save(gal_pack, os.path.join(RES_DATA_DIR, "split_evalmi_gal3000.pt"))
    del gal_vit
    print("Saved split_evalmi_gal3000.pt (3000 samples).", flush=True)

    # 3B: Cat3000 (stratified 70/10/20 split)
    cat_idx = [name32k_to_idx[nm] for nm in cat_names_list]
    cat_vit = embs32k[cat_idx]
    cat_labels = np.array([cat_to_id[c] for c in df_cat["error_category"]], dtype=np.int64)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SEED)
    tr_idx, tmp_idx = next(sss1.split(np.zeros(len(cat_labels)), cat_labels))
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=2/3, random_state=SEED)
    va_rel, te_rel = next(sss2.split(np.zeros(len(tmp_idx)), cat_labels[tmp_idx]))
    cat_role = np.zeros(len(cat_labels), dtype=np.int64)
    cat_role[tmp_idx[va_rel]] = 1
    cat_role[tmp_idx[te_rel]] = 2

    cat_pack = extract_rep_bundle_from_vit_tokens(
        cat_vit,
        df_cat["prompt"].fillna("").astype(str).tolist(),
        qf_model, eva_model, eva_tok, device,
        gt=df_cat["gt_score"].values,
        meta={
            "image_name": cat_names_list,
            "label_cat": torch.tensor(cat_labels, dtype=torch.long),
            "cat_names": cat_vocab,
            "split_role": torch.tensor(cat_role, dtype=torch.long),  # 0=tr(2100), 1=val(300), 2=test(600)
            "is_disjoint_gal3k": torch.tensor([nm not in gal_name_set for nm in cat_names_list], dtype=torch.bool),
        },
    )
    torch.save(cat_pack, os.path.join(RES_DATA_DIR, "split_evalmi_cat3000.pt"))
    del cat_vit
    print(f"Saved split_evalmi_cat3000.pt (3000 samples, classes={cat_vocab}).", flush=True)

    # 3C: Disjoint Supervised Train/Val (6,000 train / 1,000 val, zero overlap with gal3k, cat3k, evalmi_val)
    val800 = torch.load(EVALMI_VAL800_CACHE_PT, map_location="cpu", weights_only=False)
    val800_names = set(val800["df"]["image_name"].astype(str).str.strip().tolist())
    excluded = gal_name_set | cat_name_set | val800_names
    disjoint_pool = [nm for nm in names32k if (nm not in excluded) and (nm in tr_row_map)]
    rng = np.random.RandomState(SEED)
    chosen_sup = rng.choice(len(disjoint_pool), size=min(7000, len(disjoint_pool)), replace=False)
    sup_names = [disjoint_pool[i] for i in chosen_sup]
    sup_idx = [name32k_to_idx[nm] for nm in sup_names]
    sup_vit = embs32k[sup_idx]
    sup_prompts = [tr_row_map[nm][0] for nm in sup_names]
    sup_gts = np.array([tr_row_map[nm][1] for nm in sup_names], dtype=np.float32)
    sup_role = np.zeros(len(sup_names), dtype=np.int64)
    sup_role[6000:] = 1  # 6000 train / 1000 val

    sup_pack = extract_rep_bundle_from_vit_tokens(
        sup_vit, sup_prompts, qf_model, eva_model, eva_tok, device,
        gt=sup_gts,
        meta={
            "image_name": sup_names,
            "split_role": torch.tensor(sup_role, dtype=torch.long),
        },
    )
    torch.save(sup_pack, os.path.join(RES_DATA_DIR, "split_evalmi_sup_train.pt"))
    del sup_vit, vit32k, embs32k
    gc.collect()
    print(f"Saved split_evalmi_sup_train.pt ({len(sup_names)} disjoint samples).", flush=True)

    # 4. Extract ALL 6 Evaluation Splits (matching locked trajectory table + EvalMI-Val 800)
    bundle = torch.load(EVALMI_METAGATE_BUNDLE_PT, map_location="cpu", weights_only=False)
    emb_cross = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu", weights_only=False)
    a3k_dir = "/home/ovais/QFormer_IQA_TTA/dataset/a3k_800"
    a3k_emb = torch.load(os.path.join(a3k_dir, "a3k_800_ae50_embeddings.pt"), map_location="cpu", weights_only=False)
    merged_emb = {**emb_evalmi, **emb_cross, **a3k_emb}

    df_a3k_pt1 = pd.read_csv(os.path.join(a3k_dir, "a3k_800_PT1_normalized.csv"))
    df_a3k_pt1["gen_answer"] = df_a3k_pt1["pt1_gen_answer"]
    df_a3k_pt1 = load_per_aspect_desc_df(
        df_a3k_pt1, "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/A3K_800_4desc.csv"
    )
    a3k_800 = build_data_dict(
        df_a3k_pt1, os.path.join(a3k_dir, "images"), os.path.join(a3k_dir, "a3k_800_vit_cache.pt"), a3k_emb, device
    )

    hpd_full = torch.load(HPD_FEATURES_CACHE_PT, map_location="cpu", weights_only=False)
    df_pairs_full = pd.read_csv(HPD_CSV)
    df_pairs_full.columns = df_pairs_full.columns.str.strip()
    hpd_800, df_pairs_hpd800 = prepare_hpd_800_split(hpd_full, df_pairs_full, seed=SEED)

    # Model generator lookup for A20K
    df_a20k_meta = pd.read_csv("/home/ovais/QFormer_IQA_TTA/dataset/agiqa-20k/data.csv")
    a20k_model_map = dict(zip(df_a20k_meta["name"].astype(str).str.strip(), df_a20k_meta["model"].astype(str)))

    raw_eval_splits = {
        "evalmi_val_800": val800,
        "aghi_800": bundle["aghi_data"],
        "a20k_1320": bundle["a20k_data"],
        "a3k_800": a3k_800,
        "qeval_500": bundle["qeval_data"],
        "hpd_800": hpd_800,
    }

    eval_packed = {"hpd_pairs_df": df_pairs_hpd800}
    gal_dev = {
        "G_mos": gal_obj["G_mos"].to(device),
        "G_ae50": {k: gal_obj["G_ae50"][k].to(device) for k in range(4)},
        "gal_name_to_idx": gal_obj["gal_name_to_idx"],
    }

    for sp_name, d_sp in raw_eval_splits.items():
        df_sp = d_sp["df"]
        N_sp = len(df_sp)
        vit_sp = torch.zeros((N_sp, 257, 1408), dtype=torch.float16)
        for b in d_sp["cached_batches"]:
            vit_sp[b["idxs"]] = b["img_emb"].half().cpu()

        # Retrieve AE50 embeddings & baseline AE50 retrieval scores
        attach_full3000_ae50_softmax_clean(d_sp, merged_emb, gal_dev, device, tau_g=0.03, mask_self=False)
        ae50_sp = torch.zeros((N_sp, 4, 50), dtype=torch.float32)
        img_names_sp = df_sp["image_name"].astype(str).str.strip().tolist()
        for idx_i, nm in enumerate(img_names_sp):
            if nm in merged_emb:
                ae50_sp[idx_i] = merged_emb[nm].float()

        pack = extract_rep_bundle_from_vit_tokens(
            vit_sp,
            df_sp["prompt"].fillna("").astype(str).tolist(),
            qf_model, eva_model, eva_tok, device,
            gt=d_sp["gt"].numpy(),
            meta={
                "image_name": img_names_sp,
                "ae50": ae50_sp,
                "y_ret_ae50_full": d_sp["y_ret_ae50_full"].cpu(),
            },
        )
        gen_col = "gen_answer" if "gen_answer" in df_sp.columns else "pt1_gen_answer"
        if gen_col in df_sp.columns:
            _, tfeat_g, pt_g = qf_model.encode_text_batch(df_sp[gen_col].fillna("").astype(str).tolist())
            pack["S1_pt_gen"] = pt_g.cpu()
            pack["tfeat_qdesc"] = tfeat_g.cpu()
        if sp_name == "a20k_1320":
            pack["model_name"] = [a20k_model_map.get(nm, "unknown") for nm in img_names_sp]

        eval_packed[sp_name] = pack
        print(f"Packed eval split `{sp_name}`: N={N_sp}", flush=True)

    torch.save(eval_packed, os.path.join(RES_DATA_DIR, "eval_splits_packed.pt"))
    print("Saved eval_splits_packed.pt cleanly.", flush=True)

    # 5. Extract Controlled Synthetic Distortion Pairs (`ttaiqa_distortion_cache`)
    dist_packed = {}
    dist_map = {
        "evalmi_val_800": "/home/ovais/QFormer_IQA_TTA/dataset/ttaiqa_distortion_cache/EvalMI-Val_800.pt",
        "aghi_800": "/home/ovais/QFormer_IQA_TTA/dataset/ttaiqa_distortion_cache/AGHI-QA_800.pt",
        "a20k_1320": "/home/ovais/QFormer_IQA_TTA/dataset/ttaiqa_distortion_cache/AGIQA-20K_1320.pt",
        "qeval_500": "/home/ovais/QFormer_IQA_TTA/dataset/ttaiqa_distortion_cache/Q-Eval_8566.pt",
    }
    for sp_name, d_path in dist_map.items():
        d_cache = torch.load(d_path, map_location="cpu", weights_only=False)
        sp_info = eval_packed[sp_name]
        names_sp = sp_info["image_name"]
        prompts_sp = sp_info["prompt"]
        valid_idx = [i for i, nm in enumerate(names_sp) if nm in d_cache]
        low_vit = torch.stack([d_cache[names_sp[i]]["low"] for i in valid_idx], dim=0)
        high_vit = torch.stack([d_cache[names_sp[i]]["high"] for i in valid_idx], dim=0)
        dtypes = torch.tensor([int(d_cache[names_sp[i]]["type"]) for i in valid_idx], dtype=torch.long)
        sub_prompts = [prompts_sp[i] for i in valid_idx]

        low_pack = extract_rep_bundle_from_vit_tokens(low_vit, sub_prompts, qf_model, eva_model, eva_tok, device)
        high_pack = extract_rep_bundle_from_vit_tokens(high_vit, sub_prompts, qf_model, eva_model, eva_tok, device)

        dist_packed[sp_name] = {
            "valid_idx": torch.tensor(valid_idx, dtype=torch.long),
            "dist_type": dtypes,  # 0=blur, 1=noise, 2=jpeg
            "low": {k: low_pack[k] for k in ("v_vit_cls", "v_vit_pmean", "v_vit_pstd", "v_eva", "v_qformer", "pred_zs")},
            "high": {k: high_pack[k] for k in ("v_vit_cls", "v_vit_pmean", "v_vit_pstd", "v_eva", "v_qformer", "pred_zs")},
        }
        del d_cache, low_vit, high_vit
        gc.collect()
        print(f"Packed synthetic distortion pairs `{sp_name}`: {len(valid_idx)}/{len(names_sp)}", flush=True)

    torch.save(dist_packed, os.path.join(RES_DATA_DIR, "ttaiqa_dist_pairs_packed.pt"))
    print(f"ALL DATA PREPARATION COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
