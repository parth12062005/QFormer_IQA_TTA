#!/home/ovais/miniconda/envs/qwen_vl/bin/python
"""
Complete Full-Dataset HPDv2 (3,539 Unique Images / 7,725 Pairs / 400 Prompts)
4-Aspect AE-50 Extraction, Diagnostic Study & 25-Step TTA Benchmark.
"""

import os, sys, json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip

sys.path.insert(0, "/home/ovais/QFormer_IQA_TTA/scratch")
from train_qformer_best_of_all_v2 import (
    UnifiedMARQFormer,
    compute_aux_cosine_loss,
    configure_tta_params,
    snapshot_tta_state,
    restore_tta_state,
    build_ae50_prototype_gallery,
    retrieve_prototype_mos,
    load_4desc_map,
    EMBEDDINGS_PT,
    CROSS_EMBEDDINGS_PT,
    EVALMI_SPLIT_DIR,
    CKPT_PATH,
    OUT_DIR,
)
from eval_hpd_benchmark import HPD_CSV, VIT_CACHE_PT, evaluate_pairs

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
HPD_4DESC_CSV = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/HPDv2_4desc.csv"
EVACLIP1024_PT = "/home/ovais/QFormer_IQA_TTA/checkpoints/cross_dataset_4desc/cross_datasets_4desc_evaclip1024.pt"
LINEAR_DIR = "/home/ovais/xaigd_work/evalmi_10_samples/linear50"

ASPECTS = [
    ("technical", "Technical Quality"),
    ("aesthetics", "Aesthetics"),
    ("naturalness", "Naturalness"),
    ("defects", "Generated Defects"),
]


def encode_text_batch(model, descs, device):
    tcls_l, tfeat_l, pred_l = [], [], []
    with torch.no_grad():
        for i in range(0, len(descs), 64):
            chunk = [str(x) for x in descs[i : i + 64]]
            tok = model.model.tokenizer(
                chunk, return_tensors="pt", padding=True, truncation=True, max_length=512
            ).to(device)
            out = model.model.Qformer.bert(tok.input_ids, attention_mask=tok.attention_mask, return_dict=True)
            tcls = F.normalize(out.last_hidden_state[:, 0, :].float(), dim=-1)
            tproj_raw = model.model.text_proj(out.last_hidden_state[:, 0, :]).float()
            tfeat = F.normalize(tproj_raw, dim=-1)
            pred = model.regressor_text(tproj_raw).squeeze(-1)
            tcls_l.append(tcls)
            tfeat_l.append(tfeat)
            pred_l.append(pred)
    return torch.cat(tcls_l, 0), torch.cat(tfeat_l, 0), torch.cat(pred_l, 0)


def extract_and_merge_hpd_embeddings(df_4desc):
    emb_50_dict = torch.load(CROSS_EMBEDDINGS_PT, map_location="cpu") if os.path.exists(CROSS_EMBEDDINGS_PT) else {}
    emb_1024_dict = torch.load(EVACLIP1024_PT, map_location="cpu") if os.path.exists(EVACLIP1024_PT) else {}

    missing_df = df_4desc[~df_4desc["image_name"].astype(str).isin(emb_50_dict)].reset_index(drop=True)
    if len(missing_df) == 0:
        print(f"All {len(df_4desc)} HPDv2 [4, 50] AE-50 embeddings already in {CROSS_EMBEDDINGS_PT}!")
        return emb_50_dict

    print(f"Extracting EVA01-g-14 1024D -> Supervised AE-50 embeddings for {len(missing_df)} new HPDv2 images...")
    clip_model, _, _ = open_clip.create_model_and_transforms("EVA01-g-14", pretrained="laion400m_s11b_b41k")
    clip_model = clip_model.to(DEVICE).eval()
    tokenizer = open_clip.get_tokenizer("EVA01-g-14")

    transforms = {}
    for short_name, _ in ASPECTS:
        ckpt = torch.load(os.path.join(LINEAR_DIR, f"{short_name}_encoder_transform.pt"), map_location=DEVICE)
        transforms[short_name] = {
            "weight": ckpt["weight"].to(DEVICE),
            "bias": ckpt["bias"].to(DEVICE),
        }

    bs = 64
    for i in range(0, len(missing_df), bs):
        sub = missing_df.iloc[i : i + bs]
        names = sub["image_name"].astype(str).tolist()
        b_1024, b_50 = [], []
        for short_name, col_name in ASPECTS:
            texts = sub[col_name].fillna("No description available.").astype(str).tolist()
            toks = tokenizer(texts).to(DEVICE)
            with torch.no_grad():
                f1024 = F.normalize(clip_model.encode_text(toks).float(), dim=-1)
                w = transforms[short_name]["weight"]
                b = transforms[short_name]["bias"]
                f50 = f1024 @ w.T + b
            b_1024.append(f1024.cpu())
            b_50.append(f50.cpu())

        s1024 = torch.stack(b_1024, dim=1)  # [B, 4, 1024]
        s50 = torch.stack(b_50, dim=1)      # [B, 4, 50]
        for idx, nm in enumerate(names):
            emb_1024_dict[nm] = s1024[idx]
            emb_50_dict[nm] = s50[idx]

    torch.save(emb_50_dict, CROSS_EMBEDDINGS_PT)
    torch.save(emb_1024_dict, EVACLIP1024_PT)
    del clip_model
    torch.cuda.empty_cache()
    print(f"Updated {CROSS_EMBEDDINGS_PT} -> total keys: {len(emb_50_dict)}")
    return emb_50_dict


def main():
    df_4desc = pd.read_csv(HPD_4DESC_CSV).drop_duplicates(subset=["image_name"]).reset_index(drop=True)
    for _, col in ASPECTS:
        df_4desc[col] = df_4desc[col].fillna(df_4desc["raw"].fillna("No description available."))
    print(f"Loaded {len(df_4desc)} unique HPDv2 4-aspect rows from {HPD_4DESC_CSV}")

    hpd_ae50_dict = extract_and_merge_hpd_embeddings(df_4desc)
    hpd_4d_map = load_4desc_map(HPD_4DESC_CSV)

    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()

    unique_map = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        for im_c, ds_c, lb_c in [("Image1", "gen_response1", "Label1"), ("Image2", "gen_response2", "Label2")]:
            im_str = str(r[im_c])
            k = (im_str, p)
            if k not in unique_map:
                d4_txt = hpd_4d_map.get(im_str, "")
                if len(d4_txt) < 5:
                    d4_txt = str(r[ds_c])
                unique_map[k] = {
                    "key": k,
                    "img_name": im_str,
                    "prompt": p,
                    "desc_pt1": str(r[ds_c]),
                    "desc_4": d4_txt,
                    "label": float(r[lb_c]),
                }
    unique_records = list(unique_map.values())
    print(
        f"Evaluating FULL HPDv2: {len(df_pairs)} pairs across {df_pairs['Prompt'].nunique()} prompts "
        f"({len(unique_records)} unique images)"
    )

    # ─────────────────────────────────────────────────────────────
    # DIAGNOSTIC 1: PER-ASPECT AE-50 (50 -> MOS) PAIRWISE ACCURACY
    # ─────────────────────────────────────────────────────────────
    ae_predictors = {}
    for idx_a, (short, col_name) in enumerate(ASPECTS):
        ckpt_ae = torch.load(os.path.join(LINEAR_DIR, f"{short}_linear_autoencoder.pt"), map_location="cpu")
        w_m = ckpt_ae["predictor.weight"].squeeze(0)  # [50]
        b_m = float(ckpt_ae["predictor.bias"].item())
        ae_predictors[short] = (idx_a, w_m, b_m, col_name)

    print("\n" + "=" * 105)
    print("DIAGNOSTIC 1: STANDALONE PER-ASPECT AE-50 (50D -> MOS) ON FULL HPDv2 (7,725 PAIRS)")
    print("=" * 105)
    aspect_mos_maps = {short: {} for short, _ in ASPECTS}
    comb_ae50_map = {}
    aest_tech_map = {}
    for rec in unique_records:
        k = rec["key"]
        z4 = hpd_ae50_dict[rec["img_name"]].float()  # [4, 50]
        scores_4 = []
        for short, _ in ASPECTS:
            idx_a, w_m, b_m, _ = ae_predictors[short]
            sc = float((z4[idx_a] @ w_m + b_m).item())
            aspect_mos_maps[short][k] = sc
            scores_4.append(sc)
        comb_ae50_map[k] = float(np.mean(scores_4))
        aest_tech_map[k] = float(0.6 * aspect_mos_maps["aesthetics"][k] + 0.4 * aspect_mos_maps["technical"][k])

    for short, col_name in ASPECTS:
        ra = evaluate_pairs(df_pairs, aspect_mos_maps[short])
        print(
            f"  AE-50 [{col_name:17s}] (50D -> MOS) | Pair Acc={ra['pair_acc']:6.2f}% "
            f"(Hard={ra['hard_acc']:5.2f}%, Easy={ra['easy_acc']:5.2f}%) | "
            f"Global SRCC={ra['global_srcc']:.4f} | Prompt SRCC={ra['prompt_srcc']:.4f}"
        )
    rc4 = evaluate_pairs(df_pairs, comb_ae50_map)
    rat = evaluate_pairs(df_pairs, aest_tech_map)
    print(
        f"  AE-50 [All 4 Aspects Mean]               | Pair Acc={rc4['pair_acc']:6.2f}% | "
        f"Global SRCC={rc4['global_srcc']:.4f} | Prompt SRCC={rc4['prompt_srcc']:.4f}"
    )
    print(
        f"  AE-50 [0.6*Aesthetics + 0.4*Technical]   | Pair Acc={rat['pair_acc']:6.2f}% | "
        f"Global SRCC={rat['global_srcc']:.4f} | Prompt SRCC={rat['prompt_srcc']:.4f}"
    )

    # ─────────────────────────────────────────────────────────────
    # LOAD MODEL & PROTOTYPE GALLERIES
    # ─────────────────────────────────────────────────────────────
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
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

    df_proto = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_3000_prototypes_clean.csv")
    df_proto.columns = df_proto.columns.str.strip()
    ref_v2_tcls, _, _ = encode_text_batch(model, df_proto["gen_answer"].tolist(), DEVICE)
    ref_v2_mos = torch.tensor(df_proto["gt_score"].values, dtype=torch.float32, device=DEVICE)

    ae50_gallery_mat, ae50_gallery_scores = build_ae50_prototype_gallery(
        emb_dict, f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv", DEVICE
    )
    hpd_vit_cache = torch.load(VIT_CACHE_PT, map_location="cpu")

    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    max_steps = 25
    pure_ae50_maps = {s: {} for s in range(max_steps + 1)}
    full_v2_maps = {s: {} for s in range(max_steps + 1)}
    pt1_txt_map = {}
    desc4_txt_map = {}
    ae50_ret_map = {}
    visual_head_ae50_mos_map = {}

    defect_words = ("distorted", "deformed", "blurry", "missing", "disfigured", "extra", "unnatural", "abnormal", "compromised")

    bs = 64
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
        has_emb = torch.ones(B, dtype=torch.bool, device=DEVICE)

        with torch.no_grad():
            out_pt1 = model.forward_from_img_emb(img_emb, img_atts, prompts, descs_pt1)
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs_4)
            pred_zs = out_zs["pred_mm"]
            pred_txt4 = out_zs["pred_text"]
            pred_txt_pt1 = out_pt1["pred_text"]

            # Also check what Q-Former's own visual L10/L4 AE-50 heads predict when passed through AE-50 MOS predictor!
            vis_ae50 = (0.7 * out_zs["pred_embs_l10"] + 0.3 * out_zs["pred_embs_l4"]).cpu()
            for i_b, k in enumerate(keys):
                sc_v = 0.0
                for short, _ in ASPECTS:
                    idx_a, w_m, b_m, _ = ae_predictors[short]
                    sc_v += float((vis_ae50[i_b, idx_a] @ w_m + b_m).item()) / 4.0
                visual_head_ae50_mos_map[k] = sc_v

            tcls_pt1, tfeat_pt1, _ = encode_text_batch(model, descs_pt1, DEVICE)
            _, tfeat_4d, _ = encode_text_batch(model, descs_4, DEVICE)

            sim_c = torch.matmul(tcls_pt1, ref_v2_tcls.T)
            tv_c, ti_c = torch.topk(sim_c, k=10, dim=-1)
            rc_mos = torch.sum(F.softmax(tv_c / 0.10, dim=-1) * ref_v2_mos[ti_c], dim=-1)

            ret_ae_mos, _ = retrieve_prototype_mos(
                target_embs, ae50_gallery_mat, ae50_gallery_scores, top_k=15, temp=0.05
            )
            def_cnt = torch.tensor(
                [sum(1.0 for w in defect_words if w in d.lower()) for d in descs_pt1],
                dtype=torch.float32, device=DEVICE
            )
            txt_ens = 0.35 * pred_txt_pt1 + 0.25 * rc_mos + 0.20 * pred_txt4 + 0.20 * ret_ae_mos - 0.010 * def_cnt

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(target_embs, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)
            alpha_gate = torch.clamp((disc_0 - 0.05) / 0.20, min=0.0, max=1.0)
            y_inloop = (1.0 - 0.20 * alpha_gate) * pred_zs + (0.20 * alpha_gate) * txt_ens

            for i, k in enumerate(keys):
                pure_ae50_maps[0][k] = float(pred_zs[i].item())
                full_v2_maps[0][k] = float(pred_zs[i].item())
                pt1_txt_map[k] = float(pred_txt_pt1[i].item())
                desc4_txt_map[k] = float(pred_txt4[i].item())
                ae50_ret_map[k] = float(ret_ae_mos[i].item())

        optimizer = torch.optim.AdamW(tta_params, lr=5e-4)
        for s in range(1, max_steps + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], target_embs, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], target_embs, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            v_feat = F.normalize(out_s["mm_proj"], dim=-1)
            l_itc = (1.0 - (v_feat * tfeat_pt1.detach()).sum(dim=-1)).mean()
            l_reg = F.mse_loss(out_s["pred_mm"], y_inloop.detach())
            loss = l_desc + 0.35 * l_itc + 0.25 * l_reg
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                p_pure = out_eval["pred_mm"]
                ramp = float(1.0 - np.exp(-s / 2.5))
                beta_s = 0.15 * ramp * alpha_gate
                p_best = (1.0 - beta_s) * p_pure + beta_s * txt_ens
                for i, k in enumerate(keys):
                    pure_ae50_maps[s][k] = float(p_pure[i].item())
                    full_v2_maps[s][k] = float(p_best[i].item())

        restore_tta_state(model, q_snap, ln_snap)

    r_pt1 = evaluate_pairs(df_pairs, pt1_txt_map)
    r_d4 = evaluate_pairs(df_pairs, desc4_txt_map)
    r_ret = evaluate_pairs(df_pairs, ae50_ret_map)
    r_vis_ae50 = evaluate_pairs(df_pairs, visual_head_ae50_mos_map)
    r_zs = evaluate_pairs(df_pairs, pure_ae50_maps[0])

    print("\n" + "=" * 110)
    print(f"FULL HPDv2 4-ASPECT AE-50 TTA EVALUATION ({len(df_pairs)} Pairs / {df_pairs['Prompt'].nunique()} Prompts / {len(unique_records)} Images)")
    print("=" * 110)
    print(f"Legacy PT1 Text Branch (gen_response1/2)      : Acc={r_pt1['pair_acc']:6.2f}% | Global SRCC={r_pt1['global_srcc']:.4f} | Prompt SRCC={r_pt1['prompt_srcc']:.4f}")
    print(f"New Qwen3-VL-8B 4-Aspect Text Branch          : Acc={r_d4['pair_acc']:6.2f}% | Global SRCC={r_d4['global_srcc']:.4f} | Prompt SRCC={r_d4['prompt_srcc']:.4f}")
    print(f"New AE-50 Prototype Retrieval (Top-15)        : Acc={r_ret['pair_acc']:6.2f}% | Global SRCC={r_ret['global_srcc']:.4f} | Prompt SRCC={r_ret['global_srcc']:.4f}")
    print(f"Visual Q-Former L10+L4 AE-50 Heads -> MOS     : Acc={r_vis_ae50['pair_acc']:6.2f}% | Global SRCC={r_vis_ae50['global_srcc']:.4f} | Prompt SRCC={r_vis_ae50['prompt_srcc']:.4f}")
    print(f"Visual Branch Zero-Shot (pred_mm, Step 0)     : Acc={r_zs['pair_acc']:6.2f}% | Global SRCC={r_zs['global_srcc']:.4f} | Prompt SRCC={r_zs['prompt_srcc']:.4f}")
    print("-" * 110)

    rows_out = []
    for s in range(max_steps + 1):
        rp = evaluate_pairs(df_pairs, pure_ae50_maps[s])
        rb = evaluate_pairs(df_pairs, full_v2_maps[s])
        rows_out.append({
            "step": s,
            "pure_acc": round(rp["pair_acc"], 2),
            "delta_pure_acc": round(rp["pair_acc"] - r_zs["pair_acc"], 2),
            "pure_srcc": round(rp["global_srcc"], 4),
            "pure_prompt_srcc": round(rp["prompt_srcc"], 4),
            "best_acc": round(rb["pair_acc"], 2),
            "delta_best_acc": round(rb["pair_acc"] - r_zs["pair_acc"], 2),
            "best_srcc": round(rb["global_srcc"], 4),
            "delta_best_srcc": round(rb["global_srcc"] - r_zs["global_srcc"], 4),
            "best_prompt_srcc": round(rb["prompt_srcc"], 4),
        })
        if s in (0, 1, 2, 3, 5, 8, 10, 12, 15, 20, 25):
            print(
                f"Step {s:2d} | Pure AE-50 Grad: {rp['pair_acc']:6.2f}% ({rp['pair_acc']-r_zs['pair_acc']:+5.2f}%) / "
                f"SRCC {rp['global_srcc']:.4f} ({rp['global_srcc']-r_zs['global_srcc']:+.4f}) | "
                f"★ Full V2 TTA: {rb['pair_acc']:6.2f}% ({rb['pair_acc']-r_zs['pair_acc']:+5.2f}%) / "
                f"SRCC {rb['global_srcc']:.4f} ({rb['global_srcc']-r_zs['global_srcc']:+.4f}) / Prompt SRCC {rb['prompt_srcc']:.4f}"
            )

    out_csv_path = os.path.join(OUT_DIR, "hpd_full_4desc_ae50_tta_25steps.csv")
    pd.DataFrame(rows_out).to_csv(out_csv_path, index=False)
    print(f"\nSaved full HPDv2 4-desc AE-50 25-step table to {out_csv_path}")


if __name__ == "__main__":
    main()
