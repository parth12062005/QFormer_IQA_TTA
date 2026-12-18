import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    compute_srcc_plcc,
    compute_aux_cosine_loss,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    EMBEDDINGS_PT,
    EVALMI_SPLIT_DIR,
    CKPT_PATH,
)

HPD_CSV = "/home/ovais/QFormer_IQA_TTA/evaluation/cross_database/important split files/Hpd_new/Hpd_test_full_gen_responses_PT1_full.csv"
HPD_IMG_ROOT = "/home/ovais/QFormer_IQA_TTA/dataset/HPDv2/images"
BASELINE_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/baseline_seed42/best_baseline.pth"
LAYER10_CKPT = "/home/ovais/QFormer_IQA_TTA/checkpoints/linear50_attnpool_layer10_seed42/best_layer10.pth"
VIT_CACHE_PT = "/home/ovais/QFormer_IQA_TTA/scratch/hpd_vit_cache.pt"
OUT_DIR = "/home/ovais/QFormer_IQA_TTA/checkpoints/best_of_all_v2_seed42"


class UniqueImageDataset(Dataset):
    def __init__(self, img_root, img_names):
        self.img_root = img_root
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
        name = self.img_names[idx]
        p = os.path.join(self.img_root, name)
        img = Image.open(p).convert("RGB")
        return name, self.tf(img)


class HPDUniqueEvalDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        return self.records[idx]


def collate_hpd_unique(batch):
    return {
        "keys": [b["key"] for b in batch],
        "img_names": [b["img_name"] for b in batch],
        "prompts": [b["prompt"] for b in batch],
        "descs": [b["desc"] for b in batch],
        "labels": torch.tensor([b["label"] for b in batch], dtype=torch.float32),
    }


def evaluate_pairs(df_pairs, score_map):
    """
    Computes HPDv2 metrics across all 7,725 pairs:
      - Note: In HPDv2, Label is rank (0 = best/most preferred, 8/9 = worst/least preferred).
      - Ground-truth human preference: Image1 is better than Image2 when Label1 < Label2.
      - Model predicts Image1 is better when score1 > score2.
    """
    s1 = np.array([score_map[(str(r["Image1"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    s2 = np.array([score_map[(str(r["Image2"]), str(r["Prompt"]))] for _, r in df_pairs.iterrows()], dtype=np.float64)
    l1 = df_pairs["Label1"].values.astype(np.float64)
    l2 = df_pairs["Label2"].values.astype(np.float64)

    gt_1_better = (l1 < l2)
    pred_1_better = (s1 > s2)
    correct = (pred_1_better == gt_1_better)
    overall_acc = float(correct.mean() * 100.0)

    gap = np.abs(l2 - l1)
    hard_mask = gap <= 2
    med_mask = (gap >= 3) & (gap <= 5)
    easy_mask = gap >= 6

    hard_acc = float(correct[hard_mask].mean() * 100.0) if hard_mask.any() else 0.0
    med_acc = float(correct[med_mask].mean() * 100.0) if med_mask.any() else 0.0
    easy_acc = float(correct[easy_mask].mean() * 100.0) if easy_mask.any() else 0.0

    # Global SRCC / PLCC across unique (Image, Prompt) items against human quality score = (9 - Label)/9
    all_scores, all_gt_qual = [], []
    by_prompt = {}
    for _, r in df_pairs.iterrows():
        for im_col, lb_col in [("Image1", "Label1"), ("Image2", "Label2")]:
            k = (str(r[im_col]), str(r["Prompt"]))
            if k not in by_prompt:
                by_prompt[k] = (score_map[k], (9.0 - float(r[lb_col])) / 9.0, str(r["Prompt"]))

    prompt_groups = {}
    for k, (sc, gq, pr) in by_prompt.items():
        all_scores.append(sc)
        all_gt_qual.append(gq)
        prompt_groups.setdefault(pr, []).append((sc, gq))

    global_srcc, global_plcc = compute_srcc_plcc(np.array(all_scores), np.array(all_gt_qual))

    prompt_srccs = []
    for pr, items in prompt_groups.items():
        if len(items) >= 4:
            ps = [x[0] for x in items]
            gs = [x[1] for x in items]
            if np.std(ps) > 1e-8 and np.std(gs) > 1e-8:
                r_s, _ = spearmanr(ps, gs)
                if not np.isnan(r_s):
                    prompt_srccs.append(float(r_s))
    mean_prompt_srcc = float(np.mean(prompt_srccs)) if prompt_srccs else 0.0

    return {
        "pair_acc": overall_acc,
        "hard_acc": hard_acc,
        "med_acc": med_acc,
        "easy_acc": easy_acc,
        "global_srcc": global_srcc,
        "global_plcc": global_plcc,
        "prompt_srcc": mean_prompt_srcc,
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()
    print(f"Loaded HPDv2 Test CSV: {len(df_pairs):,} pairs")

    # Collect unique (Image, Prompt) pairs and their descriptions
    unique_map = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        k1 = (str(r["Image1"]), p)
        if k1 not in unique_map:
            unique_map[k1] = {
                "key": k1,
                "img_name": str(r["Image1"]),
                "prompt": p,
                "desc": str(r["gen_response1"]),
                "label": float(r["Label1"]),
            }
        k2 = (str(r["Image2"]), p)
        if k2 not in unique_map:
            unique_map[k2] = {
                "key": k2,
                "img_name": str(r["Image2"]),
                "prompt": p,
                "desc": str(r["gen_response2"]),
                "label": float(r["Label2"]),
            }

    unique_records = list(unique_map.values())
    unique_img_names = sorted(list({r["img_name"] for r in unique_records}))
    print(f"Unique (Image, Prompt) items: {len(unique_records):,} | Unique image files: {len(unique_img_names):,}")

    # Load model once and extract visual embeddings for all 3,539 unique images in FP16
    model = UnifiedMARQFormer(device=device).to(device)
    model.eval()

    if os.path.exists(VIT_CACHE_PT):
        print(f"Loading cached HPDv2 ViT embeddings from {VIT_CACHE_PT}...")
        img_emb_cache = torch.load(VIT_CACHE_PT, map_location="cpu")
    else:
        img_ds = UniqueImageDataset(HPD_IMG_ROOT, unique_img_names)
        img_loader = DataLoader(img_ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True)

        img_emb_cache = {}
        print("Extracting EVA-CLIP ViT-g/14 embeddings for 3,539 unique HPDv2 images...")
        with torch.no_grad():
            for names, imgs in tqdm(img_loader, desc="ViT Feature Extraction"):
                imgs = imgs.to(device, non_blocking=True)
                with model.model.maybe_autocast():
                    embs = model.model.ln_vision(model.model.visual_encoder(imgs)).half().cpu()
                for i, n in enumerate(names):
                    img_emb_cache[n] = embs[i]
        torch.save(img_emb_cache, VIT_CACHE_PT)
        print(f"Saved HPDv2 ViT cache to {VIT_CACHE_PT}")

    eval_ds = HPDUniqueEvalDataset(unique_records)
    eval_loader = DataLoader(eval_ds, batch_size=64, shuffle=False, collate_fn=collate_hpd_unique)

    # =========================================================================
    # 1. Evaluate Plain Baseline Q-Former (Zero-Shot)
    # =========================================================================
    print("\n[1/3] Evaluating Plain Baseline Q-Former (baseline_seed42/best_baseline.pth)...")
    ckpt_base = torch.load(BASELINE_CKPT, map_location=device)
    model.model.Qformer.load_state_dict(ckpt_base["qformer.Qformer"], strict=False)
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt_base["query_tokens"].to(device))
    base_reg = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
    base_reg.load_state_dict({k.replace("net.", "").replace("layer.", ""): v for k, v in ckpt_base["regressor_mm"].items()})
    base_reg.eval()

    base_zs_map = {}
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Baseline Zero-Shot"):
            B = len(batch["img_names"])
            img_emb = torch.stack([img_emb_cache[n] for n in batch["img_names"]], dim=0).to(device).float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
            q_tok = model.model.query_tokens.expand(B, -1, -1)
            tok_p = model.model.tokenizer(batch["prompts"], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            q_atts = torch.ones(q_tok.size()[:-1], dtype=torch.long, device=device)
            mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
            mm_out = model.model.Qformer.bert(
                tok_p.input_ids, query_embeds=q_tok, attention_mask=mm_mask,
                encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True
            )
            mm_mean = mm_out.last_hidden_state[:, :q_tok.size(1), :].mean(dim=1)
            preds = base_reg(mm_mean).squeeze(-1).cpu().numpy()
            for i, k in enumerate(batch["keys"]):
                base_zs_map[k] = float(preds[i])

    res_baseline = evaluate_pairs(df_pairs, base_zs_map)
    print(f"  -> Plain Baseline Zero-Shot: Pairwise Acc = {res_baseline['pair_acc']:.2f}% | Global SRCC = {res_baseline['global_srcc']:.4f} | Prompt SRCC = {res_baseline['prompt_srcc']:.4f}")

    # =========================================================================
    # 2. Evaluate Layer-10 4-Desc Q-Former (Zero-Shot & Combined TTA)
    # =========================================================================
    print("\n[2/3] Evaluating Layer-10 4-Desc Q-Former (best_layer10.pth — Zero-Shot & Combined TTA)...")
    ckpt_cos = torch.load(LAYER10_CKPT, map_location=device)
    model.model.Qformer.load_state_dict(ckpt_cos["qformer.Qformer"], strict=False)
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt_cos["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt_cos["text_proj"])
    cos_reg = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1)).to(device)
    cos_reg.load_state_dict({k.replace("net.", "").replace("layer.", ""): v for k, v in ckpt_cos["regressor_mm"].items()})
    cos_reg.eval()

    # Build Cosine 3000-prototype gallery
    df_proto = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv")
    cos_ref_list = []
    with torch.no_grad():
        for i in range(0, len(df_proto), 64):
            b_d = [str(x) for x in df_proto["gen_answer"].iloc[i:i+64].tolist()]
            tok = model.model.tokenizer(b_d, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            out_b = model.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
            tf = F.normalize(model.model.text_proj(out_b.last_hidden_state[:, 0, :].float()), dim=-1)
            cos_ref_list.append(tf)
    cos_ref_feat = torch.cat(cos_ref_list, dim=0)
    cos_ref_mos = torch.tensor(df_proto["gt_score"].values, dtype=torch.float32, device=device)

    cos_zs_map, cos_tta_map = {}, {}
    # Configure TTA params for Cosine model
    for p in model.parameters():
        p.requires_grad = False
    model.model.query_tokens.requires_grad = True
    cos_tta_params = [model.model.query_tokens]
    for name, m in model.model.Qformer.named_modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters():
                p.requires_grad = True
                cos_tta_params.append(p)
    q_snap_c, ln_snap_c = snapshot_tta_state(model)

    for batch in tqdm(eval_loader, desc="Cosine ZS & Combined TTA"):
        B = len(batch["img_names"])
        img_emb = torch.stack([img_emb_cache[n] for n in batch["img_names"]], dim=0).to(device).float()
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        tok_p = model.model.tokenizer(batch["prompts"], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
        tok_d = model.model.tokenizer(batch["descs"], return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)

        with torch.no_grad():
            q_tok = model.model.query_tokens.expand(B, -1, -1)
            q_atts = torch.ones(q_tok.size()[:-1], dtype=torch.long, device=device)
            mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
            mm_out = model.model.Qformer.bert(
                tok_p.input_ids, query_embeds=q_tok, attention_mask=mm_mask,
                encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True
            )
            mm_mean = mm_out.last_hidden_state[:, :q_tok.size(1), :].mean(dim=1)
            p_zs = cos_reg(mm_mean).squeeze(-1)

            t_out = model.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
            t_feat = F.normalize(model.model.text_proj(t_out.last_hidden_state[:, 0, :].float()), dim=-1)
            sim = torch.matmul(t_feat, cos_ref_feat.T)
            tv, ti = torch.topk(sim, k=5, dim=-1)
            w = F.softmax(tv / 0.1, dim=-1)
            y_pseudo = torch.sum(w * cos_ref_mos[ti], dim=-1)

        opt_c = torch.optim.AdamW(cos_tta_params, lr=1e-3)
        for _ in range(5):
            opt_c.zero_grad()
            q_tok = model.model.query_tokens.expand(B, -1, -1)
            mm_out = model.model.Qformer.bert(
                tok_p.input_ids, query_embeds=q_tok, attention_mask=mm_mask,
                encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True
            )
            mm_m = mm_out.last_hidden_state[:, :q_tok.size(1), :].mean(dim=1)
            pred_s = cos_reg(mm_m).squeeze(-1)
            mm_f = F.normalize(model.model.text_proj(mm_m), dim=-1)
            l_itc = (1.0 - (mm_f * t_feat).sum(dim=-1)).mean()
            l_ret = F.mse_loss(pred_s, y_pseudo.detach())
            loss_c = l_ret + 1.0 * l_itc
            loss_c.backward()
            opt_c.step()

        with torch.no_grad():
            q_tok = model.model.query_tokens.expand(B, -1, -1)
            mm_out = model.model.Qformer.bert(
                tok_p.input_ids, query_embeds=q_tok, attention_mask=mm_mask,
                encoder_hidden_states=img_emb, encoder_attention_mask=img_atts, return_dict=True
            )
            mm_m = mm_out.last_hidden_state[:, :q_tok.size(1), :].mean(dim=1)
            p_tta = cos_reg(mm_m).squeeze(-1).cpu().numpy()
            p_zs_np = p_zs.cpu().numpy()

        restore_tta_state(model, q_snap_c, ln_snap_c)
        for i, k in enumerate(batch["keys"]):
            cos_zs_map[k] = float(p_zs_np[i])
            cos_tta_map[k] = float(p_tta[i])

    res_cos_zs = evaluate_pairs(df_pairs, cos_zs_map)
    res_cos_tta = evaluate_pairs(df_pairs, cos_tta_map)
    print(f"  -> Cosine Zero-Shot   : Pairwise Acc = {res_cos_zs['pair_acc']:.2f}% | Global SRCC = {res_cos_zs['global_srcc']:.4f} | Prompt SRCC = {res_cos_zs['prompt_srcc']:.4f}")
    print(f"  -> Cosine Combined TTA: Pairwise Acc = {res_cos_tta['pair_acc']:.2f}% | Global SRCC = {res_cos_tta['global_srcc']:.4f} | Prompt SRCC = {res_cos_tta['prompt_srcc']:.4f}")

    # =========================================================================
    # 3. Evaluate Best-of-All V2 (Zero-Shot & Step T=1..10 TTA)
    # =========================================================================
    print("\n[3/3] Evaluating ★ Best-of-All V2 (best_of_all_v2.pth) across T=0..10 steps...")
    ckpt_v2 = torch.load(CKPT_PATH, map_location=device)
    model.model.Qformer.load_state_dict(ckpt_v2["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt_v2["query_tokens"].to(device))
    model.model.text_proj.load_state_dict(ckpt_v2["text_proj"])
    model.pooler.load_state_dict(ckpt_v2["pooler"])
    model.regressor_mm.load_state_dict(ckpt_v2["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt_v2["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt_v2["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt_v2["desc_heads_l10"])
    model.eval()

    # Build V2 Dual-Gallery (with AE-50 embeddings + V2 text_cls) from EvalMI training set
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    df_tr = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_tr.columns = df_tr.columns.str.strip()
    df_tr = df_tr[df_tr["image_name"].astype(str).isin(emb_dict)].reset_index(drop=True)
    # Use 3,000 prototypes that have AE-50 embeddings
    df_gal = df_tr.sample(n=min(3500, len(df_tr)), random_state=42).reset_index(drop=True)

    gal_tcls_list, gal_ae50_list, gal_mos_list = [], [], []
    with torch.no_grad():
        for i in range(0, len(df_gal), 64):
            sub = df_gal.iloc[i:i+64]
            b_d = [str(x) for x in sub["gen_answer"].tolist()]
            tok = model.model.tokenizer(b_d, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            out_b = model.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
            cls_h = F.normalize(out_b.last_hidden_state[:, 0, :].float(), dim=-1)
            gal_tcls_list.append(cls_h)
            for _, r in sub.iterrows():
                gal_ae50_list.append(emb_dict[str(r["image_name"])].float())
                gal_mos_list.append(float(r["gt_score"]))

    ref_v2_tcls = torch.cat(gal_tcls_list, dim=0)                        # [N_gal, 768]
    ref_v2_ae50 = torch.stack(gal_ae50_list, dim=0).to(device)          # [N_gal, 4, 50]
    ref_v2_mos = torch.tensor(gal_mos_list, dtype=torch.float32, device=device)

    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    max_steps = 10
    v2_pure_maps = {s: {} for s in range(max_steps + 1)}
    v2_best_maps = {s: {} for s in range(max_steps + 1)}
    v2_txt_map = {}

    for batch in tqdm(eval_loader, desc="Best-of-All V2 T=0..10"):
        B = len(batch["img_names"])
        img_emb = torch.stack([img_emb_cache[n] for n in batch["img_names"]], dim=0).to(device).float()
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = batch["prompts"]
        descs = batch["descs"]

        with torch.no_grad():
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            pred_txt = out_zs["pred_text"]

            tok_d = model.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            t_out = model.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
            tcls_n = F.normalize(t_out.last_hidden_state[:, 0, :].float(), dim=-1)

            # Retrieve top-15 prototypes in V2's own BERT text_cls space -> get both MOS and [4, 50] AE-50 aspect targets!
            sim_c = torch.matmul(tcls_n, ref_v2_tcls.T)
            tv_c, ti_c = torch.topk(sim_c, k=15, dim=-1)
            w_c = F.softmax(tv_c / 0.08, dim=-1)
            ret_mos = torch.sum(w_c * ref_v2_mos[ti_c], dim=-1)
            # Synthesize [B, 4, 50] AE-50 target embeddings from retrieved gallery neighbors
            tgt_ae50 = torch.sum(w_c.unsqueeze(-1).unsqueeze(-1) * ref_v2_ae50[ti_c], dim=1)
            has_emb = torch.ones(B, dtype=torch.bool, device=device)

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_ae50, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)

            txt_anchor = 0.55 * pred_txt + 0.45 * ret_mos
            alpha_g = torch.clamp((disc_0 - 0.08) / 0.15, min=0.0, max=1.0)
            y_inloop_target = (1.0 - 0.25 * alpha_g) * pred_zs + (0.25 * alpha_g) * txt_anchor

            for i, k in enumerate(batch["keys"]):
                v2_pure_maps[0][k] = float(pred_zs[i].item())
                v2_best_maps[0][k] = float(pred_zs[i].item())
                v2_txt_map[k] = float(txt_anchor[i].item())

        optimizer = torch.optim.AdamW(tta_params, lr=1.5e-3)
        for s in range(1, max_steps + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_ae50, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_ae50, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            l_reg = F.mse_loss(out_s["pred_mm"], y_inloop_target.detach())
            loss = l_desc + 0.4 * l_reg
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                p_pure = out_eval["pred_mm"]
                # Gated Best-of-All score combining adapted multimodal prediction + text/gallery anchor
                beta = 0.22 * alpha_g
                p_best = (1.0 - beta) * p_pure + beta * txt_anchor
                for i, k in enumerate(batch["keys"]):
                    v2_pure_maps[s][k] = float(p_pure[i].item())
                    v2_best_maps[s][k] = float(p_best[i].item())

        restore_tta_state(model, q_snap, ln_snap)

    res_v2_txt = evaluate_pairs(df_pairs, v2_txt_map)
    print(f"  -> V2 Unimodal Text/Gallery Anchor: Pairwise Acc = {res_v2_txt['pair_acc']:.2f}% | Global SRCC = {res_v2_txt['global_srcc']:.4f}")

    step_rows = []
    zs_acc = None
    zs_srcc = None
    for s in range(max_steps + 1):
        r_pure = evaluate_pairs(df_pairs, v2_pure_maps[s])
        r_best = evaluate_pairs(df_pairs, v2_best_maps[s])
        if s == 0:
            zs_acc = r_pure["pair_acc"]
            zs_srcc = r_pure["global_srcc"]
        row = {
            "step": s,
            "pure_acc": r_pure["pair_acc"],
            "delta_pure_acc": r_pure["pair_acc"] - zs_acc,
            "pure_srcc": r_pure["global_srcc"],
            "pure_plcc": r_pure["global_plcc"],
            "pure_prompt_srcc": r_pure["prompt_srcc"],
            "best_acc": r_best["pair_acc"],
            "delta_best_acc": r_best["pair_acc"] - zs_acc,
            "best_hard_acc": r_best["hard_acc"],
            "best_med_acc": r_best["med_acc"],
            "best_easy_acc": r_best["easy_acc"],
            "best_srcc": r_best["global_srcc"],
            "delta_best_srcc": r_best["global_srcc"] - zs_srcc,
            "best_plcc": r_best["global_plcc"],
            "best_prompt_srcc": r_best["prompt_srcc"],
        }
        step_rows.append(row)
        print(
            f"  Step {s:2d} | Pure TTA Acc: {row['pure_acc']:.2f}% ({row['delta_pure_acc']:+.2f}%) SRCC: {row['pure_srcc']:.4f} | "
            f"Best-of-All V2 Acc: {row['best_acc']:.2f}% ({row['delta_best_acc']:+.2f}%) SRCC: {row['best_srcc']:.4f} ({row['delta_best_srcc']:+.4f}) "
            f"[Hard/Med/Easy: {row['best_hard_acc']:.1f}% / {row['best_med_acc']:.1f}% / {row['best_easy_acc']:.1f}%]"
        )

    df_steps = pd.DataFrame(step_rows)
    df_steps.to_csv(os.path.join(OUT_DIR, "hpd_tta_steps_ablation.csv"), index=False)

    summary_out = {
        "num_pairs": len(df_pairs),
        "num_unique_image_prompts": len(unique_records),
        "num_unique_images": len(unique_img_names),
        "Plain_Baseline_ZS": res_baseline,
        "Cosine_DualBranch_ZS": res_cos_zs,
        "Cosine_Combined_TTA": res_cos_tta,
        "BestOfAll_V2_TextAnchor": res_v2_txt,
        "BestOfAll_V2_Steps": step_rows,
    }
    with open(os.path.join(OUT_DIR, "hpd_benchmark_results.json"), "w") as f:
        json.dump(summary_out, f, indent=2)

    # Plot HPDv2 Step vs Pairwise Accuracy and Global SRCC
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    steps_x = df_steps["step"].values

    ax = axes[0]
    ax.axhline(res_baseline["pair_acc"], color="#9ca3af", linestyle=":", linewidth=1.8, label=f"Plain Baseline ZS ({res_baseline['pair_acc']:.2f}%)")
    ax.axhline(res_cos_tta["pair_acc"], color="#f59e0b", linestyle="-.", linewidth=1.8, label=f"Cosine + Combined TTA ({res_cos_tta['pair_acc']:.2f}%)")
    ax.axhline(zs_acc, color="#6b7280", linestyle="--", linewidth=1.5, label=f"Best-of-All V2 Zero-Shot ({zs_acc:.2f}%)")
    ax.plot(steps_x, df_steps["pure_acc"], marker="o", color="#2563eb", linewidth=2.2, label="Best-of-All V2 — Pure Gradient TTA")
    ax.plot(steps_x, df_steps["best_acc"], marker="s", color="#16a34a", linewidth=2.5, label="★ Best-of-All V2 — Full Gated TTA")
    ax.set_title("HPDv2 (7,725 Pairs) — TTA Step vs. Pairwise Accuracy (%)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("TTA Gradient Steps (T)")
    ax.set_ylabel("Pairwise Preference Accuracy (%)")
    ax.set_xticks(steps_x)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)

    ax2 = axes[1]
    ax2.axhline(res_baseline["global_srcc"], color="#9ca3af", linestyle=":", linewidth=1.8, label=f"Plain Baseline ZS ({res_baseline['global_srcc']:.4f})")
    ax2.axhline(res_cos_tta["global_srcc"], color="#f59e0b", linestyle="-.", linewidth=1.8, label=f"Cosine + Combined TTA ({res_cos_tta['global_srcc']:.4f})")
    ax2.axhline(zs_srcc, color="#6b7280", linestyle="--", linewidth=1.5, label=f"Best-of-All V2 Zero-Shot ({zs_srcc:.4f})")
    ax2.plot(steps_x, df_steps["pure_srcc"], marker="o", color="#2563eb", linewidth=2.2, label="Best-of-All V2 — Pure Gradient TTA")
    ax2.plot(steps_x, df_steps["best_srcc"], marker="s", color="#16a34a", linewidth=2.5, label="★ Best-of-All V2 — Full Gated TTA")
    ax2.set_title("HPDv2 (3,539 Unique Images) — TTA Step vs. Global SRCC", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("TTA Gradient Steps (T)")
    ax2.set_ylabel("Spearman Rank Correlation (SRCC)")
    ax2.set_xticks(steps_x)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, "hpd_tta_steps_curve.png")
    plt.savefig(plot_path, bbox_inches="tight")
    print(f"\n✓ Saved HPDv2 benchmark results and plot to {plot_path}")


if __name__ == "__main__":
    main()
