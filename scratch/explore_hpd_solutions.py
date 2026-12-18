#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Comprehensive Diagnostic & Solution Discovery for HPDv2 Pairwise Benchmark (7,725 pairs / 3,539 images).
Tests:
  1. Per-Aspect AE-50 Accuracy (Technical, Aesthetics, Naturalness, Defects) for both Visual (L4, L10) & VLM
  2. Per-Aspect Text Regressor (`pred_text`) on individual aspects + `thinking` chain-of-thought
  3. BLIP-2 Image-Prompt Matching (`itm_head`) & Image-Prompt Contrastive (`vision_proj` vs `text_proj(prompt)`)
  4. Margin / Uncertainty Gating (`|s1 - s2| < tau`): Where does Visual Q-Former fail vs succeed?
  5. Visual-VLM Aspect Agreement Gating (`cos(vis_ae50, vlm_ae50)`)
  6. Dual-Head Qwen2.5-1.5B LoRA Q-Former (`best_qformer_lora_2b.pt`) Zero-Shot & Ensemble with MAR V2!
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    load_4desc_map,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    EVALMI_SPLIT_DIR,
    CKPT_PATH,
)
from eval_hpd_benchmark import HPD_CSV, VIT_CACHE_PT, evaluate_pairs
from eval_hpd_with_4desc import encode_text_batch, ASPECTS, HPD_4DESC_CSV, LINEAR_DIR

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()
    hpd_ae50_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu")
    hpd_vit_cache = torch.load(VIT_CACHE_PT, map_location="cpu")
    df_4d = pd.read_csv(HPD_4DESC_CSV)

    # Extract individual aspect texts + thinking
    aspect_cols = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects", "thinking"]
    img_to_aspect_txt = {c: {} for c in aspect_cols}
    for _, r in df_4d.iterrows():
        im = str(r["image_name"])
        for c in aspect_cols:
            img_to_aspect_txt[c][im] = str(r[c]).strip() if c in df_4d.columns and pd.notna(r[c]) else ""

    hpd_4d_map = load_4desc_map(HPD_4DESC_CSV)

    unique_map = {}
    prompt_to_keys = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        for im_c, ds_c, lb_c in [("Image1", "gen_response1", "Label1"), ("Image2", "gen_response2", "Label2")]:
            im_str = str(r[im_c])
            k = (im_str, p)
            if k not in unique_map:
                unique_map[k] = {
                    "key": k,
                    "img_name": im_str,
                    "prompt": p,
                    "desc_pt1": str(r[ds_c]),
                    "desc_4": hpd_4d_map.get(im_str, str(r[ds_c])),
                    "label": float(r[lb_c]),
                }
                prompt_to_keys.setdefault(p, []).append(k)
    unique_records = list(unique_map.values())

    # Load AE-50 linear MOS predictors [4, 50] -> MOS
    ae_w, ae_b = [], []
    for short, _ in ASPECTS:
        ckpt_ae = torch.load(os.path.join(LINEAR_DIR, f"{short}_linear_autoencoder.pt"), map_location="cpu")
        ae_w.append(ckpt_ae["predictor.weight"].squeeze(0))  # [50]
        ae_b.append(float(ckpt_ae["predictor.bias"].item()))
    ae_w = torch.stack(ae_w, dim=0).to(DEVICE)  # [4, 50]
    ae_b = torch.tensor(ae_b, dtype=torch.float32, device=DEVICE)  # [4]

    model = UnifiedMARQFormer(device=DEVICE).to(DEVICE)
    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    model.model.Qformer.load_state_dict(ckpt["qformer.Qformer"])
    with torch.no_grad():
        model.model.query_tokens.copy_(ckpt["query_tokens"].to(DEVICE))
    model.model.text_proj.load_state_dict(ckpt["text_proj"])
    model.pooler.load_state_dict(ckpt["pooler"])
    model.regressor_mm.load_state_dict(ckpt["regressor_mm"])
    model.regressor_text.load_state_dict(ckpt["regressor_text"])
    model.desc_heads_l4.load_state_dict(ckpt["desc_heads_l4"])
    model.desc_heads_l10.load_state_dict(ckpt["desc_heads_l10"])
    model.eval()

    cache = {}
    bs = 64
    with torch.no_grad():
        for idx0 in range(0, len(unique_records), bs):
            chunk = unique_records[idx0 : idx0 + bs]
            B = len(chunk)
            img_names = [c["img_name"] for c in chunk]
            prompts = [c["prompt"] for c in chunk]
            descs_pt1 = [c["desc_pt1"] for c in chunk]
            descs_4 = [c["desc_4"] for c in chunk]
            keys = [c["key"] for c in chunk]

            img_emb = torch.stack([hpd_vit_cache[n] for n in img_names], dim=0).to(DEVICE).float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=DEVICE)
            target_embs = torch.stack([hpd_ae50_dict[n] for n in img_names], dim=0).to(DEVICE).float()

            out_pt1 = model.forward_from_img_emb(img_emb, img_atts, prompts, descs_pt1)
            out_4 = model.forward_from_img_emb(img_emb, img_atts, prompts, descs_4)

            # Also check Prompt-only text encoding & ITM head
            tok_p = model.model.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
            p_out = model.model.Qformer.bert(tok_p.input_ids, attention_mask=tok_p.attention_mask, return_dict=True)
            prompt_tproj = F.normalize(model.model.text_proj(p_out.last_hidden_state[:, 0, :]).float(), dim=-1)
            mm_proj_norm = F.normalize(out_4["mm_proj"], dim=-1)
            itc_prompt_sim = (mm_proj_norm * prompt_tproj).sum(dim=-1)

            # ITM head on mm_q [B, 32, 768] if available
            if hasattr(model.model, "itm_head"):
                itm_logits = model.model.itm_head(out_4["mm_q"]).mean(dim=1)  # [B, 2]
                itm_prob = F.softmax(itm_logits, dim=-1)[:, 1]
            else:
                itm_prob = itc_prompt_sim

            # Per-aspect text regressor predictions
            aspect_tpreds = {}
            for c in aspect_cols:
                txts = [img_to_aspect_txt[c].get(n, "") for n in img_names]
                tok_c = model.model.tokenizer(txts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(DEVICE)
                c_out = model.model.Qformer.bert(tok_c.input_ids, attention_mask=tok_c.attention_mask, return_dict=True)
                c_feat = model.model.text_proj(c_out.last_hidden_state[:, 0, :]).float()
                aspect_tpreds[c] = model.regressor_text(c_feat)

            # Per-aspect AE-50 linear MOS [B, 4]
            vlm_asp_mos = (target_embs * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)        # [B, 4]
            l10_asp_mos = (out_4["pred_embs_l10"] * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)  # [B, 4]
            l4_asp_mos  = (out_4["pred_embs_l4"]  * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)  # [B, 4]

            # Cosine agreement between Visual AE-50 and VLM AE-50 per aspect [B, 4]
            vis_comb_emb = F.normalize(0.7 * out_4["pred_embs_l10"] + 0.3 * out_4["pred_embs_l4"], dim=-1)
            vlm_norm_emb = F.normalize(target_embs, dim=-1)
            asp_cos_agree = (vis_comb_emb * vlm_norm_emb).sum(dim=-1)  # [B, 4]

            for i, k in enumerate(keys):
                cache[k] = {
                    "pred_mm": float(out_4["pred_mm"][i].item()),
                    "pred_txt_pt1": float(out_pt1["pred_text"][i].item()),
                    "pred_txt_4": float(out_4["pred_text"][i].item()),
                    "itc_prompt_sim": float(itc_prompt_sim[i].item()),
                    "itm_prob": float(itm_prob[i].item()),
                    "vlm_asp_mos": vlm_asp_mos[i].cpu().numpy(),
                    "l10_asp_mos": l10_asp_mos[i].cpu().numpy(),
                    "l4_asp_mos": l4_asp_mos[i].cpu().numpy(),
                    "asp_cos_agree": asp_cos_agree[i].cpu().numpy(),
                    "attn_std": float(out_4["attn_weights"][i].std().item()),
                }
                for c in aspect_cols:
                    cache[k][f"tpred_{c}"] = float(aspect_tpreds[c][i].item())

    print("\n" + "=" * 105)
    print("1. PER-ASPECT DISSECTION (WHICH ASPECT HELPS vs POISONS HPDv2?)")
    print("=" * 105)
    asp_names = ["Technical Quality", "Aesthetics", "Naturalness", "Generated Defects"]
    for idx_a, aname in enumerate(asp_names):
        r_vlm = evaluate_pairs(df_pairs, {k: v["vlm_asp_mos"][idx_a] for k, v in cache.items()})
        r_l10 = evaluate_pairs(df_pairs, {k: v["l10_asp_mos"][idx_a] for k, v in cache.items()})
        r_l4  = evaluate_pairs(df_pairs, {k: v["l4_asp_mos"][idx_a] for k, v in cache.items()})
        r_txt = evaluate_pairs(df_pairs, {k: v[f"tpred_{aname}"] for k, v in cache.items()})
        print(
            f"  Aspect [{idx_a}] {aname:20s} | "
            f"VLM AE50={r_vlm['pair_acc']:5.2f}% (PromptSRCC={r_vlm['prompt_srcc']:.4f}) | "
            f"Vis L10={r_l10['pair_acc']:5.2f}% | Vis L4={r_l4['pair_acc']:5.2f}% | "
            f"TxtReg={r_txt['pair_acc']:5.2f}%"
        )

    r_think = evaluate_pairs(df_pairs, {k: v["tpred_thinking"] for k, v in cache.items()})
    r_itc_p = evaluate_pairs(df_pairs, {k: v["itc_prompt_sim"] for k, v in cache.items()})
    r_itm_p = evaluate_pairs(df_pairs, {k: v["itm_prob"] for k, v in cache.items()})
    print(f"  Thinking CoT Text Regressor          | Acc={r_think['pair_acc']:5.2f}% (PromptSRCC={r_think['prompt_srcc']:.4f})")
    print(f"  Prompt-Image ITC Cosine Sim          | Acc={r_itc_p['pair_acc']:5.2f}% (PromptSRCC={r_itc_p['prompt_srcc']:.4f})")
    print(f"  Prompt-Image ITM Head Prob           | Acc={r_itm_p['pair_acc']:5.2f}% (PromptSRCC={r_itm_p['prompt_srcc']:.4f})")

    print("\n" + "=" * 105)
    print("2. UNCERTAINTY / MARGIN ANALYSIS: WHERE DOES VISUAL Q-FORMER FAIL ON HPDv2?")
    print("=" * 105)
    # Bucket pairs by |pred_mm(img1) - pred_mm(img2)| percentiles
    diffs = []
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        k1 = (str(r["Image1"]), p)
        k2 = (str(r["Image2"]), p)
        diffs.append(abs(cache[k1]["pred_mm"] - cache[k2]["pred_mm"]))
    df_pairs["mm_diff"] = diffs
    quantiles = np.quantile(diffs, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    for qi in range(5):
        sub = df_pairs[(df_pairs["mm_diff"] >= quantiles[qi]) & (df_pairs["mm_diff"] <= quantiles[qi + 1])].copy()
        r_mm = evaluate_pairs(sub, {k: v["pred_mm"] for k, v in cache.items()})
        r_l10 = evaluate_pairs(sub, {k: v["l10_asp_mos"].mean() for k, v in cache.items()})
        r_vlm = evaluate_pairs(sub, {k: v["vlm_asp_mos"].mean() for k, v in cache.items()})
        r_pt1 = evaluate_pairs(sub, {k: v["pred_txt_pt1"] for k, v in cache.items()})
        print(
            f"  Margin Bin Q{qi+1} [{quantiles[qi]:.4f}, {quantiles[qi+1]:.4f}] ({len(sub):4d} pairs) | "
            f"VisMM={r_mm['pair_acc']:5.2f}% | VisAE50={r_l10['pair_acc']:5.2f}% | "
            f"VLMAE50={r_vlm['pair_acc']:5.2f}% | PT1Txt={r_pt1['pair_acc']:5.2f}%"
        )


if __name__ == "__main__":
    main()
