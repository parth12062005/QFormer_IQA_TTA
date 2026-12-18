#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Test Breakthrough Signals on HPDv2 (7,725 pairs / 3,539 images):
  1. Pretrained BLIP-2 Q-Former ITM(Image, Prompt) & ITC(Image, Prompt) (Prompt Adherence!)
  2. Fine-tuned MAR V2 ITM(Image, Prompt), -ITC(Image, Prompt), Vis-L10/L4 AE-50 per aspect
  3. Aspect-Selective VLM AE-50 (Downweighting Aesthetics adjective bias, keeping Technical + Naturalness + Defects)
  4. Uncertainty / Margin-Gated Adaptation & Pairwise / Prompt-Group TTA
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from lavis.models import load_model_and_preprocess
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

    # 1. Extract Pretrained BLIP-2 (unmodified 129M image-text alignment) ITM & ITC on (Image, Prompt) AND (Image, Desc)
    print("Loading original pretrained BLIP-2 feature extractor for pure Prompt-Image ITM/ITC...")
    orig_blip2, _, _ = load_model_and_preprocess(
        name="blip2_feature_extractor", model_type="pretrain", is_eval=True, device=DEVICE
    )
    orig_blip2.eval()

    cache = {r["key"]: {} for r in unique_records}
    bs = 64
    with torch.no_grad():
        for idx0 in range(0, len(unique_records), bs):
            chunk = unique_records[idx0 : idx0 + bs]
            B = len(chunk)
            img_names = [c["img_name"] for c in chunk]
            prompts = [c["prompt"] for c in chunk]
            keys = [c["key"] for c in chunk]

            img_emb = torch.stack([hpd_vit_cache[n] for n in img_names], dim=0).to(DEVICE).float()
            img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=DEVICE)

            query_tokens = orig_blip2.query_tokens.expand(B, -1, -1)
            q_atts = torch.ones(query_tokens.size()[:-1], dtype=torch.long, device=DEVICE)

            # Pure visual query output for ITC
            v_out = orig_blip2.Qformer.bert(
                query_embeds=query_tokens,
                encoder_hidden_states=img_emb,
                encoder_attention_mask=img_atts,
                return_dict=True,
            )
            v_proj = F.normalize(orig_blip2.vision_proj(v_out.last_hidden_state), dim=-1)  # [B, 32, 256]

            # Pure prompt text output for ITC
            tok_p = orig_blip2.tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(DEVICE)
            t_out = orig_blip2.Qformer.bert(tok_p.input_ids, attention_mask=tok_p.attention_mask, return_dict=True)
            t_proj = F.normalize(orig_blip2.text_proj(t_out.last_hidden_state[:, 0, :]), dim=-1)  # [B, 256]

            # BLIP-2 native ITC: max similarity over the 32 visual queries
            sim_q2t = torch.matmul(v_proj, t_proj.unsqueeze(-1)).squeeze(-1)  # [B, 32]
            itc_max = sim_q2t.max(dim=-1)[0]
            itc_mean = sim_q2t.mean(dim=-1)

            # BLIP-2 native ITM: joint (query + prompt) cross-attending to image
            mm_mask = torch.cat([q_atts, tok_p.attention_mask], dim=1)
            mm_out = orig_blip2.Qformer.bert(
                tok_p.input_ids,
                query_embeds=query_tokens,
                attention_mask=mm_mask,
                encoder_hidden_states=img_emb,
                encoder_attention_mask=img_atts,
                return_dict=True,
            )
            itm_logits = orig_blip2.itm_head(mm_out.last_hidden_state[:, : query_tokens.size(1), :]).mean(dim=1)
            itm_prob = F.softmax(itm_logits, dim=-1)[:, 1]
            itm_logit_diff = itm_logits[:, 1] - itm_logits[:, 0]

            for i, k in enumerate(keys):
                cache[k]["orig_itc_max"] = float(itc_max[i].item())
                cache[k]["orig_itc_mean"] = float(itc_mean[i].item())
                cache[k]["orig_itm_prob"] = float(itm_prob[i].item())
                cache[k]["orig_itm_logit"] = float(itm_logit_diff[i].item())

    del orig_blip2
    torch.cuda.empty_cache()

    # 2. Load Fine-Tuned UnifiedMARQFormer (Best-of-All V2)
    ae_w, ae_b = [], []
    for short, _ in ASPECTS:
        ckpt_ae = torch.load(os.path.join(LINEAR_DIR, f"{short}_linear_autoencoder.pt"), map_location="cpu")
        ae_w.append(ckpt_ae["predictor.weight"].squeeze(0))
        ae_b.append(float(ckpt_ae["predictor.bias"].item()))
    ae_w = torch.stack(ae_w, dim=0).to(DEVICE)
    ae_b = torch.tensor(ae_b, dtype=torch.float32, device=DEVICE)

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

            ft_itm_logits = model.model.itm_head(out_4["mm_q"]).mean(dim=1)
            ft_itm_logit = ft_itm_logits[:, 1] - ft_itm_logits[:, 0]

            vlm_asp_mos = (target_embs * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)
            l10_asp_mos = (out_4["pred_embs_l10"] * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)
            l4_asp_mos  = (out_4["pred_embs_l4"]  * ae_w.unsqueeze(0)).sum(dim=-1) + ae_b.unsqueeze(0)

            for i, k in enumerate(keys):
                cache[k]["pred_mm"] = float(out_4["pred_mm"][i].item())
                cache[k]["pred_txt_pt1"] = float(out_pt1["pred_text"][i].item())
                cache[k]["pred_txt_4"] = float(out_4["pred_text"][i].item())
                cache[k]["ft_itm_logit"] = float(ft_itm_logit[i].item())
                cache[k]["vlm_asp_mos"] = vlm_asp_mos[i].cpu().numpy()
                cache[k]["l10_asp_mos"] = l10_asp_mos[i].cpu().numpy()
                cache[k]["l4_asp_mos"] = l4_asp_mos[i].cpu().numpy()

    del model
    torch.cuda.empty_cache()

    # 3. Also check Dual-Head Qwen-1.5B LoRA Q-Former (`best_qformer_lora_2b.pt`) if available!
    lora_ckpt_path = "/home/ovais/QFormer_IQA_TTA/checkpoints/qformer_lora_2b/best_qformer_lora_2b.pt"
    if os.path.exists(lora_ckpt_path):
        print("Evaluating Dual-Head Qwen-1.5B LoRA Q-Former IQA branch on HPDv2...")
        from eval_qformer_lora_2b_cross_dataset import MultiHeadAttentivePooling as LoRAPool, IQARegressor as LoRAReg
        lora_ckpt = torch.load(lora_ckpt_path, map_location=DEVICE)
        blip_l, _, _ = load_model_and_preprocess(
            name="blip2_feature_extractor", model_type="pretrain", is_eval=True, device=DEVICE
        )
        blip_l.Qformer.load_state_dict(lora_ckpt["qformer"])
        if "query_tokens" in lora_ckpt:
            with torch.no_grad():
                blip_l.query_tokens.copy_(lora_ckpt["query_tokens"].to(DEVICE))
        l_pool = LoRAPool(768, 256).to(DEVICE)
        l_reg = LoRAReg(768 * 3, 512, 0.1).to(DEVICE)
        l_pool.load_state_dict(lora_ckpt["pooler"])
        l_reg.load_state_dict(lora_ckpt["regressor"])
        blip_l.eval(); l_pool.eval(); l_reg.eval()

        with torch.no_grad():
            for idx0 in range(0, len(unique_records), bs):
                chunk = unique_records[idx0 : idx0 + bs]
                B = len(chunk)
                img_names = [c["img_name"] for c in chunk]
                prompts = [c["prompt"] for c in chunk]
                keys = [c["key"] for c in chunk]

                img_emb = torch.stack([hpd_vit_cache[n] for n in img_names], dim=0).to(DEVICE).float()
                img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=DEVICE)
                q_tok = blip_l.query_tokens.expand(B, -1, -1)
                mm_out = blip_l.Qformer.bert(
                    query_embeds=q_tok,
                    encoder_hidden_states=img_emb,
                    encoder_attention_mask=img_atts,
                    return_dict=True,
                )
                q_feat = mm_out.last_hidden_state[:, : q_tok.size(1), :].float()
                pooled, _ = l_pool(q_feat)
                preds_lora = l_reg(pooled)
                for i, k in enumerate(keys):
                    cache[k]["pred_lora_2b"] = float(preds_lora[i].item())
        del blip_l, l_pool, l_reg
        torch.cuda.empty_cache()

    print("\n" + "=" * 105)
    print("STANDALONE SIGNAL PERFORMANCE ON HPDv2 (7,725 PAIRS)")
    print("=" * 105)
    standalone = [
        ("MAR-V2 Visual Q-Former (pred_mm)", {k: v["pred_mm"] for k, v in cache.items()}),
        ("Dual-Head LoRA-2B Visual Q-Former (pred_lora_2b)", {k: v.get("pred_lora_2b", 0.0) for k, v in cache.items()}),
        ("Pretrained BLIP-2 Prompt-Image ITC (max over 32q)", {k: v["orig_itc_max"] for k, v in cache.items()}),
        ("Pretrained BLIP-2 Prompt-Image ITC (mean over 32q)", {k: v["orig_itc_mean"] for k, v in cache.items()}),
        ("Pretrained BLIP-2 Prompt-Image ITM Logit", {k: v["orig_itm_logit"] for k, v in cache.items()}),
        ("Pretrained BLIP-2 Prompt-Image ITM Prob", {k: v["orig_itm_prob"] for k, v in cache.items()}),
        ("Fine-Tuned MAR-V2 ITM Logit", {k: v["ft_itm_logit"] for k, v in cache.items()}),
        ("VLM AE-50 Technical + Naturalness (No Aesthetics)", {k: 0.5 * (v["vlm_asp_mos"][0] + v["vlm_asp_mos"][2]) for k, v in cache.items()}),
        ("VLM AE-50 All 4 Aspects", {k: v["vlm_asp_mos"].mean() for k, v in cache.items()}),
        ("Vis L10+L4 AE-50 All 4 Aspects", {k: (0.7 * v["l10_asp_mos"] + 0.3 * v["l4_asp_mos"]).mean() for k, v in cache.items()}),
    ]
    for name, smap in standalone:
        r = evaluate_pairs(df_pairs, smap)
        print(
            f"  {name:52s} | Acc={r['pair_acc']:6.2f}% (Hard={r['hard_acc']:5.2f}%, Med={r['med_acc']:5.2f}%, Easy={r['easy_acc']:5.2f}%) | "
            f"Global SRCC={r['global_srcc']:.4f} | Prompt SRCC={r['prompt_srcc']:.4f}"
        )

    # Save cache for fast optimization/TTA experiments
    torch.save(cache, "/home/ovais/QFormer_IQA_TTA/scratch/hpd_all_signals_cache.pt")
    print("\nSaved all extracted signals to /home/ovais/QFormer_IQA_TTA/scratch/hpd_all_signals_cache.pt")


if __name__ == "__main__":
    main()
