import os
import sys
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pandas as pd
import numpy as np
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
from eval_hpd_benchmark import (
    HPD_CSV,
    VIT_CACHE_PT,
    OUT_DIR,
    HPDUniqueEvalDataset,
    collate_hpd_unique,
    evaluate_pairs,
)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df_pairs = pd.read_csv(HPD_CSV)
    df_pairs.columns = df_pairs.columns.str.strip()

    unique_map = {}
    for _, r in df_pairs.iterrows():
        p = str(r["Prompt"])
        for im_c, ds_c, lb_c in [("Image1", "gen_response1", "Label1"), ("Image2", "gen_response2", "Label2")]:
            k = (str(r[im_c]), p)
            if k not in unique_map:
                unique_map[k] = {
                    "key": k,
                    "img_name": str(r[im_c]),
                    "prompt": p,
                    "desc": str(r[ds_c]),
                    "label": float(r[lb_c]),
                }
    unique_records = list(unique_map.values())
    img_emb_cache = torch.load(VIT_CACHE_PT, map_location="cpu")

    model = UnifiedMARQFormer(device=device).to(device)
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

    # Also load Layer-10 4-desc heads/gallery and EvalMI gallery
    emb_dict = torch.load(EMBEDDINGS_PT, map_location="cpu")
    df_tr = pd.read_csv(f"{EVALMI_SPLIT_DIR}/evalmi_train_full_gen_responses_PT1.csv")
    df_tr.columns = df_tr.columns.str.strip()
    df_tr = df_tr[df_tr["image_name"].astype(str).isin(emb_dict)].reset_index(drop=True)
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

    ref_v2_tcls = torch.cat(gal_tcls_list, dim=0)
    ref_v2_ae50 = torch.stack(gal_ae50_list, dim=0).to(device)
    ref_v2_mos = torch.tensor(gal_mos_list, dtype=torch.float32, device=device)

    # Group records by Prompt so each batch is a single prompt's candidate set (9-10 images sharing the same prompt!)
    prompt_to_recs = {}
    for rec in unique_records:
        prompt_to_recs.setdefault(rec["prompt"], []).append(rec)
    print(f"Total unique prompts in HPDv2 Test: {len(prompt_to_recs)}")

    tta_params = configure_tta_params(model)
    q_snap, ln_snap = snapshot_tta_state(model)
    cos_loss_fn = nn.CosineEmbeddingLoss(reduction="mean")

    max_steps = 10
    pure_maps = {s: {} for s in range(max_steps + 1)}
    best_maps = {s: {} for s in range(max_steps + 1)}

    defect_words = ("distorted", "deformed", "blurry", "missing", "disfigured", "extra", "unnatural", "abnormal", "compromised")

    for pr, recs in tqdm(prompt_to_recs.items(), desc="Prompt-Group Episodic TTA on HPDv2"):
        B = len(recs)
        img_emb = torch.stack([img_emb_cache[r["img_name"]] for r in recs], dim=0).to(device).float()
        img_atts = torch.ones(img_emb.size()[:-1], dtype=torch.long, device=device)
        prompts = [r["prompt"] for r in recs]
        descs = [r["desc"] for r in recs]
        keys = [r["key"] for r in recs]

        with torch.no_grad():
            out_zs = model.forward_from_img_emb(img_emb, img_atts, prompts, descs)
            pred_zs = out_zs["pred_mm"]
            pred_txt = out_zs["pred_text"]

            tok_d = model.model.tokenizer(descs, return_tensors="pt", padding=True, truncation=True, max_length=512).to(device)
            t_out = model.model.Qformer.bert(tok_d.input_ids, attention_mask=tok_d.attention_mask, return_dict=True)
            tcls_n = F.normalize(t_out.last_hidden_state[:, 0, :].float(), dim=-1)

            sim_c = torch.matmul(tcls_n, ref_v2_tcls.T)
            tv_c, ti_c = torch.topk(sim_c, k=15, dim=-1)
            w_c = F.softmax(tv_c / 0.08, dim=-1)
            ret_mos = torch.sum(w_c * ref_v2_mos[ti_c], dim=-1)
            tgt_ae50 = torch.sum(w_c.unsqueeze(-1).unsqueeze(-1) * ref_v2_ae50[ti_c], dim=1)
            has_emb = torch.ones(B, dtype=torch.bool, device=device)

            # Defect density signal from VLM description
            def_cnt = torch.tensor(
                [sum(1.0 for w in defect_words if w in d.lower()) for d in descs],
                dtype=torch.float32, device=device
            )
            txt_anchor = 0.60 * pred_txt + 0.40 * ret_mos - 0.015 * def_cnt

            # Z-normalize txt_anchor to match pred_zs mean/std within the prompt group!
            if B > 1 and txt_anchor.std() > 1e-5 and pred_zs.std() > 1e-5:
                txt_aligned = (txt_anchor - txt_anchor.mean()) / (txt_anchor.std() + 1e-6) * pred_zs.std() + pred_zs.mean()
            else:
                txt_aligned = txt_anchor

            p4_norm = F.normalize(out_zs["pred_embs_l4"], dim=-1)
            p10_norm = F.normalize(out_zs["pred_embs_l10"], dim=-1)
            t_norm = F.normalize(tgt_ae50, dim=-1)
            d4 = (1.0 - (p4_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            d10 = (1.0 - (p10_norm * t_norm).sum(dim=-1)).mean(dim=-1)
            disc_0 = 0.5 * (d4 + d10)

            alpha_g = torch.clamp((disc_0 - 0.08) / 0.15, min=0.0, max=1.0)
            y_target = (1.0 - 0.12 * alpha_g) * pred_zs + (0.12 * alpha_g) * txt_aligned

            for i, k in enumerate(keys):
                pure_maps[0][k] = float(pred_zs[i].item())
                best_maps[0][k] = float(pred_zs[i].item())

        # Gentle prompt-group TTA (lr=3e-4 so intra-prompt rank order refines smoothly without overshooting!)
        optimizer = torch.optim.AdamW(tta_params, lr=3e-4)
        for s in range(1, max_steps + 1):
            optimizer.zero_grad()
            out_s = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
            l_d4 = compute_aux_cosine_loss(out_s["pred_embs_l4"], tgt_ae50, has_emb, cos_loss_fn)
            l_d10 = compute_aux_cosine_loss(out_s["pred_embs_l10"], tgt_ae50, has_emb, cos_loss_fn)
            l_desc = 0.7 * l_d10 + 0.3 * l_d4
            l_reg = F.mse_loss(out_s["pred_mm"], y_target.detach())
            loss = 0.25 * l_desc + 1.0 * l_reg
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                out_eval = model.forward_from_img_emb(img_emb, img_atts, prompts, descs=None)
                p_pure = out_eval["pred_mm"]
                beta = 0.08 * alpha_g
                p_best = (1.0 - beta) * p_pure + beta * txt_aligned
                for i, k in enumerate(keys):
                    pure_maps[s][k] = float(p_pure[i].item())
                    best_maps[s][k] = float(p_best[i].item())

        restore_tta_state(model, q_snap, ln_snap)

    with open(os.path.join(OUT_DIR, "hpd_benchmark_results.json"), "r") as f:
        prev_summary = json.load(f)

    res_baseline = prev_summary["Plain_Baseline_ZS"]
    res_cos_zs = prev_summary["Cosine_DualBranch_ZS"]
    res_cos_tta = prev_summary["Cosine_Combined_TTA"]

    step_rows = []
    zs_acc = None
    zs_srcc = None
    for s in range(max_steps + 1):
        r_pure = evaluate_pairs(df_pairs, pure_maps[s])
        r_best = evaluate_pairs(df_pairs, best_maps[s])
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
            f"  Step {s:2d} | Pure Acc: {row['pure_acc']:.2f}% ({row['delta_pure_acc']:+.2f}%) SRCC: {row['pure_srcc']:.4f} | "
            f"Best-of-All V2 Acc: {row['best_acc']:.2f}% ({row['delta_best_acc']:+.2f}%) SRCC: {row['best_srcc']:.4f} ({row['delta_best_srcc']:+.4f}) "
            f"Prompt-SRCC: {row['best_prompt_srcc']:.4f} [Hard/Med/Easy: {row['best_hard_acc']:.2f}% / {row['best_med_acc']:.2f}% / {row['best_easy_acc']:.2f}%]"
        )

    df_steps = pd.DataFrame(step_rows)
    df_steps.to_csv(os.path.join(OUT_DIR, "hpd_tta_steps_ablation.csv"), index=False)
    prev_summary["BestOfAll_V2_Steps"] = step_rows
    with open(os.path.join(OUT_DIR, "hpd_benchmark_results.json"), "w") as f:
        json.dump(prev_summary, f, indent=2)

    # Update Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)
    steps_x = df_steps["step"].values

    ax = axes[0]
    ax.axhline(res_baseline["pair_acc"], color="#9ca3af", linestyle=":", linewidth=1.8, label=f"Plain Baseline ZS ({res_baseline['pair_acc']:.2f}%)")
    ax.axhline(res_cos_tta["pair_acc"], color="#f59e0b", linestyle="-.", linewidth=1.8, label=f"Layer-10 + Combined TTA ({res_cos_tta['pair_acc']:.2f}%)")
    ax.axhline(zs_acc, color="#6b7280", linestyle="--", linewidth=1.5, label=f"Best-of-All V2 Zero-Shot ({zs_acc:.2f}%)")
    ax.plot(steps_x, df_steps["pure_acc"], marker="o", color="#2563eb", linewidth=2.2, label="Best-of-All V2 — Pure Gradient TTA")
    ax.plot(steps_x, df_steps["best_acc"], marker="s", color="#16a34a", linewidth=2.5, label="★ Best-of-All V2 — Prompt-Group TTA")
    ax.set_title("HPDv2 (7,725 Pairs) — TTA Step vs. Pairwise Accuracy (%)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("TTA Gradient Steps (T)")
    ax.set_ylabel("Pairwise Preference Accuracy (%)")
    ax.set_xticks(steps_x)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)

    ax2 = axes[1]
    ax2.axhline(res_baseline["global_srcc"], color="#9ca3af", linestyle=":", linewidth=1.8, label=f"Plain Baseline ZS ({res_baseline['global_srcc']:.4f})")
    ax2.axhline(res_cos_tta["global_srcc"], color="#f59e0b", linestyle="-.", linewidth=1.8, label=f"Layer-10 + Combined TTA ({res_cos_tta['global_srcc']:.4f})")
    ax2.axhline(zs_srcc, color="#6b7280", linestyle="--", linewidth=1.5, label=f"Best-of-All V2 Zero-Shot ({zs_srcc:.4f})")
    ax2.plot(steps_x, df_steps["pure_srcc"], marker="o", color="#2563eb", linewidth=2.2, label="Best-of-All V2 — Pure Gradient TTA")
    ax2.plot(steps_x, df_steps["best_srcc"], marker="s", color="#16a34a", linewidth=2.5, label="★ Best-of-All V2 — Prompt-Group TTA")
    ax2.set_title("HPDv2 (3,539 Unique Images) — TTA Step vs. Global SRCC", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("TTA Gradient Steps (T)")
    ax2.set_ylabel("Spearman Rank Correlation (SRCC)")
    ax2.set_xticks(steps_x)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    plot_path = os.path.join(OUT_DIR, "hpd_tta_steps_curve.png")
    plt.savefig(plot_path, bbox_inches="tight")
    print(f"\n✓ Updated HPDv2 plot at {plot_path}")

if __name__ == "__main__":
    main()
