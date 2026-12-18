#!/usr/bin/env python3
"""
Updates scratch/benchmark_external_tta_baselines.py:
1. Pass model into load_all_evaluation_datasets(model, device)
2. Use tokenizer = model.model.tokenizer directly (max_length=128, num_queries=32)
3. Ensure all batches in EvalMI, A20K, AGHI, Q-Eval, and HPDv2 have input_ids and mm_mask
"""

BENCH_FILE = "/home/ovais/QFormer_IQA_TTA/scratch/benchmark_external_tta_baselines.py"

with open(BENCH_FILE, "r") as f:
    code = f.read()

# 1. Update load_all_evaluation_datasets signature
code = code.replace(
    "def load_all_evaluation_datasets(device: torch.device) -> Dict[str, Dict[str, Any]]:",
    "def load_all_evaluation_datasets(model: nn.Module, device: torch.device) -> Dict[str, Dict[str, Any]]:"
)

# 2. Add ensure_tokenized_batches helper right inside load_all_evaluation_datasets
helper_def = """    tokenizer = model.model.tokenizer

    def ensure_tokenized(batch_list):
        for b in batch_list:
            if "input_ids" not in b or "mm_mask" not in b:
                prompts = b["prompts"]
                tok = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128)
                B = len(prompts)
                q_atts = torch.ones((B, 32), dtype=torch.long)
                b["input_ids"] = tok.input_ids
                b["mm_mask"] = torch.cat([q_atts, tok.attention_mask], dim=1)
        return batch_list
"""

if "def ensure_tokenized(" not in code:
    code = code.replace(
        'print("\\n[Data-Loader] Loading evaluation datasets & caches...", flush=True)\n    datasets = {}',
        'print("\\n[Data-Loader] Loading evaluation datasets & caches...", flush=True)\n    datasets = {}\n' + helper_def
    )

# 3. Apply ensure_tokenized to cached_batches
code = code.replace(
    'datasets["EvalMI-Test (800)"] = {\n        "type": "scalar_mos",\n        "batches": d_evalmi["cached_batches"],',
    'datasets["EvalMI-Test (800)"] = {\n        "type": "scalar_mos",\n        "batches": ensure_tokenized(d_evalmi["cached_batches"]),'
)

code = code.replace(
    'datasets["AGIQA-20K (1,320)"] = {\n        "type": "scalar_mos",\n        "batches": d_a20k["cached_batches"],',
    'datasets["AGIQA-20K (1,320)"] = {\n        "type": "scalar_mos",\n        "batches": ensure_tokenized(d_a20k["cached_batches"]),'
)

code = code.replace(
    'datasets["AGHI-QA (800)"] = {\n        "type": "scalar_mos",\n        "batches": d_aghi["cached_batches"],',
    'datasets["AGHI-QA (800)"] = {\n        "type": "scalar_mos",\n        "batches": ensure_tokenized(d_aghi["cached_batches"]),'
)

code = code.replace(
    'datasets["Q-Eval Full (8,566)"] = {\n        "type": "scalar_mos",\n        "batches": d_qeval["cached_batches"],',
    'datasets["Q-Eval Full (8,566)"] = {\n        "type": "scalar_mos",\n        "batches": ensure_tokenized(d_qeval["cached_batches"]),'
)

code = code.replace(
    'datasets["HPDv2 (7,725 pairs)"] = {\n        "type": "pairwise_preference",\n        "batches": d_hpd2["cached_batches"],',
    'datasets["HPDv2 (7,725 pairs)"] = {\n        "type": "pairwise_preference",\n        "batches": ensure_tokenized(d_hpd2["cached_batches"]),'
)

# 4. In A3K and HPDv3, replace temp_model usage with tokenizer directly
old_a3k_block = """        from run_pipeline_a_sequential_l10only_meanpool import pretokenize_split_batches, L10OnlyMeanPoolQFormer
        from train_qformer_best_of_all_v2 import OUT_DIR
        qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
        temp_model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
        temp_model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))
        
        # Build batches
        N = len(df_a3k)
        bs = 64
        a3k_batches = []
        img_names = df_a3k["image_name"].astype(str).tolist()
        prompts = df_a3k["prompt"].fillna("").astype(str).tolist()
        gts = torch.tensor(df_a3k["gt_score"].values, dtype=torch.float32)

        for start in range(0, N, bs):
            end = min(start + bs, N)
            b_names = img_names[start:end]
            img_b = torch.stack([a3k_vit[n].float() for n in b_names], dim=0)
            p_b = prompts[start:end]
            tok = temp_model.model.tokenizer(
                p_b, padding="max_length", truncation=True, max_length=temp_model.max_txt_len, return_tensors="pt"
            )
            # mm mask
            mm_m = torch.cat([
                torch.ones(len(p_b), temp_model.num_query_token, dtype=torch.long),
                tok.attention_mask
            ], dim=1)
            tgt_b = torch.stack([a3k_ae50[n].float() if n in a3k_ae50 else torch.zeros(4, 50) for n in b_names], dim=0)
            s_i_b = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
            a3k_batches.append({
                "img_emb": img_b,
                "input_ids": tok.input_ids,
                "mm_mask": mm_m,
                "has_emb": torch.tensor([n in a3k_ae50 for n in b_names], dtype=torch.bool),
                "tgt_embs": tgt_b,
                "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                "s_i_llm": s_i_b,
            })
        del temp_model"""

new_a3k_block = """        # Build batches
        N = len(df_a3k)
        bs = 64
        a3k_batches = []
        img_names = df_a3k["image_name"].astype(str).tolist()
        prompts = df_a3k["prompt"].fillna("").astype(str).tolist()
        gts = torch.tensor(df_a3k["gt_score"].values, dtype=torch.float32)

        for start in range(0, N, bs):
            end = min(start + bs, N)
            b_names = img_names[start:end]
            img_b = torch.stack([a3k_vit[n].float() for n in b_names], dim=0)
            p_b = prompts[start:end]
            tok = tokenizer(
                p_b, padding="max_length", truncation=True, max_length=128, return_tensors="pt"
            )
            # mm mask
            mm_m = torch.cat([
                torch.ones(len(p_b), 32, dtype=torch.long),
                tok.attention_mask
            ], dim=1)
            tgt_b = torch.stack([a3k_ae50[n].float() if n in a3k_ae50 else torch.zeros(4, 50) for n in b_names], dim=0)
            s_i_b = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
            a3k_batches.append({
                "img_emb": img_b,
                "input_ids": tok.input_ids,
                "mm_mask": mm_m,
                "has_emb": torch.tensor([n in a3k_ae50 for n in b_names], dtype=torch.bool),
                "tgt_embs": tgt_b,
                "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                "s_i_llm": s_i_b,
            })"""

if old_a3k_block in code:
    code = code.replace(old_a3k_block, new_a3k_block)

old_hpd3_block = """            from run_pipeline_a_sequential_l10only_meanpool import L10OnlyMeanPoolQFormer
            from train_qformer_best_of_all_v2 import OUT_DIR
            qf_seq_ckpt = os.path.join(OUT_DIR, "qformer_l10only_meanpool_seq.pth")
            temp_model = L10OnlyMeanPoolQFormer(device=device, tap_deep=10).to(device)
            temp_model.load_state_dict(torch.load(qf_seq_ckpt, map_location=device, weights_only=False))

            N = len(df_hpd3_unique)
            bs = 64
            hpd3_batches = []
            img_names = df_hpd3_unique["image_name"].astype(str).tolist()
            prompts = df_hpd3_unique["prompt"].fillna("").astype(str).tolist()

            for start in range(0, N, bs):
                end = min(start + bs, N)
                b_names = img_names[start:end]
                img_b = torch.stack([hpd3_vit[n].float() for n in b_names], dim=0)
                p_b = prompts[start:end]
                tok = temp_model.model.tokenizer(
                    p_b, padding="max_length", truncation=True, max_length=temp_model.max_txt_len, return_tensors="pt"
                )
                mm_m = torch.cat([
                    torch.ones(len(p_b), temp_model.num_query_token, dtype=torch.long),
                    tok.attention_mask
                ], dim=1)
                s_i_b = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
                hpd3_batches.append({
                    "img_emb": img_b,
                    "input_ids": tok.input_ids,
                    "mm_mask": mm_m,
                    "has_emb": torch.zeros(len(p_b), dtype=torch.bool),
                    "tgt_embs": torch.zeros((len(p_b), 4, 50), dtype=torch.float32),
                    "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                    "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                    "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                    "s_i_llm": s_i_b,
                })
            del temp_model"""

new_hpd3_block = """            N = len(df_hpd3_unique)
            bs = 64
            hpd3_batches = []
            img_names = df_hpd3_unique["image_name"].astype(str).tolist()
            prompts = df_hpd3_unique["prompt"].fillna("").astype(str).tolist()

            for start in range(0, N, bs):
                end = min(start + bs, N)
                b_names = img_names[start:end]
                img_b = torch.stack([hpd3_vit[n].float() for n in b_names], dim=0)
                p_b = prompts[start:end]
                tok = tokenizer(
                    p_b, padding="max_length", truncation=True, max_length=128, return_tensors="pt"
                )
                mm_m = torch.cat([
                    torch.ones(len(p_b), 32, dtype=torch.long),
                    tok.attention_mask
                ], dim=1)
                s_i_b = torch.tensor([qwen_scores.get(nm, 0.5) for nm in b_names], dtype=torch.float32)
                hpd3_batches.append({
                    "img_emb": img_b,
                    "input_ids": tok.input_ids,
                    "mm_mask": mm_m,
                    "has_emb": torch.zeros(len(p_b), dtype=torch.bool),
                    "tgt_embs": torch.zeros((len(p_b), 4, 50), dtype=torch.float32),
                    "w_aspect": torch.ones((len(p_b), 4), dtype=torch.float32) * 0.25,
                    "t_prompt": torch.zeros((len(p_b), 768), dtype=torch.float32),
                    "pred_zs": torch.zeros(len(p_b), dtype=torch.float32),
                    "s_i_llm": s_i_b,
                })"""

if old_hpd3_block in code:
    code = code.replace(old_hpd3_block, new_hpd3_block)

# 5. In main(), update call: datasets = load_all_evaluation_datasets(device) -> (model, device)
code = code.replace(
    "datasets = load_all_evaluation_datasets(device)",
    "datasets = load_all_evaluation_datasets(model, device)"
)

with open(BENCH_FILE, "w") as f:
    f.write(code)

print("Successfully updated benchmark_external_tta_baselines.py with tokenizer pass-through and tokenized batches!")
